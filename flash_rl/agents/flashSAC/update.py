from typing import Any, Optional

import torch
from torch.amp.grad_scaler import GradScaler

from flash_rl.agents.utils.network import Network
from flash_rl.buffers import Batch


def add_prefix_to_keys(d: dict[str, Any], prefix: str) -> dict[str, Any]:
    return {f"{prefix}/{k}": v for k, v in d.items()}


@torch.compile
def _select_min_q_log_probs(
    next_qs: torch.Tensor,  # (2, B)
    next_q_log_probs: torch.Tensor,  # (2, B, num_bins)
) -> torch.Tensor:
    """Select log-probs from the min-Q critic and return the next-obs half (batch, num_bins)."""
    num_bins = next_q_log_probs.shape[-1]
    min_indices = next_qs.argmin(dim=0)  # (B,)
    selected = torch.gather(
        next_q_log_probs,
        dim=0,
        index=min_indices[None, :, None].expand(1, -1, num_bins),
    )[
        0
    ]  # (B, num_bins)
    return selected


@torch.compile
def _compute_categorical_td_target(
    target_log_probs: torch.Tensor,  # (B, num_bins)
    reward: torch.Tensor,  # (B,)
    done: torch.Tensor,  # (B,)
    actor_entropy: torch.Tensor,  # (B,)
    gamma: float,
    num_bins: int,
    min_v: float,
    max_v: float,
    index_from_upper: bool = False,
) -> torch.Tensor:
    batch_size = reward.shape[0]

    reward = reward.reshape(-1, 1)
    done = done.reshape(-1, 1)
    actor_entropy = actor_entropy.reshape(-1, 1)

    # Compute target value buckets
    bin_width = (max_v - min_v) / (num_bins - 1)
    bin_values = torch.linspace(
        min_v, max_v, num_bins, device=target_log_probs.device, dtype=target_log_probs.dtype
    ).view(1, -1)

    # target_bin_values
    target_bin_values = reward + gamma * (bin_values - actor_entropy) * (1.0 - done)
    target_bin_values = torch.clamp(target_bin_values, min_v, max_v)

    # update indices
    # On a wide nonpositive cost grid the first nonzero return can be much
    # smaller than float32 spacing near |min_v|. Index from zero to retain it.
    b = ((max_v - target_bin_values) if index_from_upper else (target_bin_values - min_v)) / bin_width
    base = torch.floor(b).long().clamp(0, num_bins - 1)
    neighbor = torch.clamp(base + 1, 0, num_bins - 1)
    frac = (b - base.float()).clamp(0., 1.)
    if index_from_upper:
        base = (num_bins - 1) - base
        neighbor = (num_bins - 1) - neighbor

    # Compute target probabilities using exp
    target_probs_exp = target_log_probs.exp()
    m_l = target_probs_exp * (1.0 - frac)
    m_u = target_probs_exp * frac

    # Allocate output tensor
    target_probs = torch.zeros(batch_size, num_bins, dtype=target_probs_exp.dtype, device=target_probs_exp.device)

    # Scatter operations
    target_probs.scatter_add_(1, base, m_l)
    target_probs.scatter_add_(1, neighbor, m_u)

    return target_probs


def update_actor(
    actor: Network,
    critic: Network,
    temperature: Network,
    batch: Batch,
    bc_alpha: float,
    device: torch.device,
    use_amp: bool,
    grad_scaler: Optional[GradScaler],
    pxp: Any = None,
    cost_gate: Optional[float] = None,
) -> dict[str, torch.Tensor]:
    """Update actor network.

    pxp: a pxp.critic CriticSpec (physical-exploration patch 2) or None. With a spec the critic holds 2 twins per head,
    each head's value is the min over its twins and the actor maximises sum_h w_h Q_h with the batch's head weights.
    cost_gate: if set, the cost heads' weights are multiplied by it (task-progress gate, agent key cost_weight_gate_lo/hi).

    Args:
        actor: Actor network.
        critic: Critic network.
        temperature: Temperature network.
        batch: Batch of transitions.
        bc_alpha: BC regularization coefficient.
        device: Device to use.
        use_amp: Whether to use automatic mixed precision.
        grad_scaler: GradScaler for FP16 AMP.
    """

    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        actor_obs_all = torch.cat([batch["actor_observation"], batch["actor_next_observation"]], dim=0)  # type: ignore
        actions_all, info = actor(
            observations=actor_obs_all,
            training=True,
        )
        log_probs_all = info["log_prob"]

        actions = torch.chunk(actions_all, 2, dim=0)[0]
        log_probs = torch.chunk(log_probs_all, 2, dim=0)[0]

        # Disable critic gradients to prevent CUDA graph overwriting
        critic.network.requires_grad_(False)
        qs, q_infos = critic(
            observations=batch["observation"],
            actions=actions,
            training=False,
        )
        head_q_metrics = {}
        if pxp is None:
            q = torch.minimum(qs[0], qs[1])
            head_q_metrics = {"task/q": q.mean().detach(), "task/weighted_q": q.mean().detach(), "cost_penalty_q": q.new_zeros(())}
        else:
            from pxp.critic import torch_face as C
            q_h = qs.view(pxp.G, 2, -1).min(dim=1).values                       # (G, B)
            w_h = C.weights(pxp, batch["heads"][:, list(pxp.columns)])
            if cost_gate is not None:
                is_cost = torch.tensor([k == "cost" for k in pxp.kinds], device=w_h.device)[:, None]
                w_h = torch.where(is_cost, w_h * cost_gate, w_h)
                gate_info = {"cost_weight": w_h[is_cost.expand_as(w_h)].mean().detach()}
            q = C.aggregate(q_h, w_h)
            # Exact existing actor forward, min twins and live weights; no new samples.
            for g, name in enumerate(pxp.names):
                head_q_metrics[f"{name}/q"] = q_h[g].mean().detach()
                head_q_metrics[f"{name}/weighted_q"] = (w_h[g] * q_h[g]).mean().detach()
            cost_rows = torch.tensor([k == "cost" for k in pxp.kinds], device=q_h.device)
            head_q_metrics["cost_penalty_q"] = -(w_h[cost_rows] * q_h[cost_rows]).sum(dim=0).mean().detach()
        critic.network.requires_grad_(True)

        temp_value = temperature().detach()
        actor_loss = (log_probs * temp_value - q).mean()

        if bc_alpha > 0:
            # https://arxiv.org/abs/2306.02451
            q_abs = torch.abs(q).mean().detach()
            bc_loss = ((actions - batch["action"]) ** 2).mean()
            actor_loss = actor_loss + bc_alpha * q_abs * bc_loss

        entropy = -log_probs.mean()
        mean_action = actions.mean()

    # Gradient step
    assert actor.optimizer is not None
    actor.optimizer.zero_grad(set_to_none=True)
    if use_amp:
        assert grad_scaler is not None
        grad_scaler.scale(actor_loss).backward()
        grad_scaler.step(actor.optimizer)
        grad_scaler.update()
    else:
        actor_loss.backward()
        actor.optimizer.step()

    # LR scheduler
    if actor.scheduler is not None:
        actor.scheduler.step()

    # Weight Normalization
    # NOTE: Make sure you finish all computation before this (e.g., computing info values)
    actor.normalize_parameters()

    update_info = {
        "loss": actor_loss,
        "entropy": entropy,
        "mean_action": mean_action,
        **head_q_metrics,
    }
    if cost_gate is not None:
        update_info.update(gate_info)
    update_info = add_prefix_to_keys(update_info, "actor")

    return update_info


def update_critic(
    actor: Network,
    critic: Network,
    target_critic: Network,
    temperature: Network,
    batch: Batch,
    min_v: float,
    max_v: float,
    num_bins: int,
    gamma: float,
    n_step: int,
    device: torch.device,
    use_amp: bool,
    grad_scaler: Optional[GradScaler],
    pxp: Any = None,
    cost_gamma: Optional[float] = None,
    cost_mask: Optional[torch.Tensor] = None,
    cost_entropy_backup: bool = True,
    diagnose_support: bool = False,
    head_supports=None,
    scalar_cost_name: Optional[str] = None,
    cost_index_from_upper: bool = False,
) -> dict[str, torch.Tensor]:
    """Update critic network.

    pxp: a pxp.critic CriticSpec or None (see update_actor). With a spec, one categorical target per head from that
    head's (normalised) reward and done in batch["head_reward"] / batch["head_done"], each against the min-twin of that
    head. Historical defaults include entropy in every target; cost_entropy_backup=False excludes it only from costs.
    cost_gamma: if set, the per-step discount of the cost heads' targets (the task head keeps gamma).
    cost_mask: (B,) 1/0 per row; when given, the cost heads' loss counts only rows with 1 (init_replay_from).

    Args:
        actor: Actor network.
        critic: Critic network.
        target_critic: Target critic network.
        temperature: Temperature network.
        batch: Batch of transitions.
        min_v: Minimum value for categorical distribution.
        max_v: Maximum value for categorical distribution.
        num_bins: Number of bins for categorical distribution.
        gamma: Discount factor.
        n_step: N-step return.
        device: Device to use.
        use_amp: Whether to use automatic mixed precision.
        grad_scaler: GradScaler for FP16 AMP.
    """

    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        # Compute target values
        with torch.no_grad():
            next_actions, info = actor(
                observations=batch["actor_next_observation"],
                training=False,
            )
            # Clone variables to prevent overwriting
            next_actions = next_actions.clone()
            next_actor_log_probs = info["log_prob"].clone()

            # A scalar cost-only update uses the signed cost reward/mask passed by
            # the caller and the unchanged sampled next action, without entropy.
            next_actor_entropy = (torch.zeros_like(next_actor_log_probs) if scalar_cost_name is not None
                                  else temperature() * next_actor_log_probs)
            obs_all = torch.cat([batch["observation"], batch["next_observation"]], dim=0)  # type: ignore
            act_all = torch.cat([batch["action"], next_actions], dim=0)  # type: ignore

            # qs_all: (2, 2*B)
            # q_infos_all['log_probs']: (2, 2*B, num_bins)
            qs_all, q_infos_all = target_critic(
                observations=obs_all,
                actions=act_all,
                training=True,
            )
            next_qs = qs_all.chunk(2, dim=1)[1]
            if head_supports is None:
                next_q_log_probs = q_infos_all["log_prob"].chunk(2, dim=1)[1]
            else:
                next_head_log_probs = tuple(lp.chunk(2, dim=1)[1] for lp in q_infos_all["head_log_prob"])
            if pxp is None:
                next_q_log_probs = _select_min_q_log_probs(next_qs, next_q_log_probs)

                # Compute target probs
                target_probs = _compute_categorical_td_target(
                    target_log_probs=next_q_log_probs,
                    reward=batch["reward"],  # type: ignore
                    done=batch["terminated"],  # type: ignore
                    actor_entropy=next_actor_entropy,
                    gamma=gamma**n_step,
                    num_bins=num_bins,
                    min_v=min_v,
                    max_v=max_v,
                    index_from_upper=scalar_cost_name is not None,
                )
            else:
                G = pxp.G
                nq = next_qs.view(G, 2, -1)
                nlp = (next_q_log_probs.view(G, 2, -1, num_bins) if head_supports is None
                       else next_head_log_probs)
                grids = ((num_bins, min_v, max_v),) * G if head_supports is None else head_supports
                # Targets stay separate: no padded or fake categories.
                target_probs = tuple(
                    _compute_categorical_td_target(
                        target_log_probs=_select_min_q_log_probs(nq[g], nlp[g]),
                        reward=batch["head_reward"][g], done=batch["head_done"][g],
                        actor_entropy=next_actor_entropy if cost_entropy_backup or pxp.kinds[g] != "cost" else torch.zeros_like(next_actor_entropy),
                        gamma=(cost_gamma if cost_gamma is not None and pxp.kinds[g] == "cost" else gamma) ** n_step,
                        num_bins=grids[g][0], min_v=grids[g][1], max_v=grids[g][2],
                        index_from_upper=cost_index_from_upper and pxp.kinds[g] == "cost",
                    ) for g in range(G)
                )
            max_entropy_bonus = next_actor_entropy.max()
            # Unclipped target mass outside categorical support, plus endpoint occupancy.
            support_metrics = {}
            groups = range(1 if pxp is None else pxp.G)
            for g in groups if diagnose_support else ():
                kind = (scalar_cost_name or "task") if pxp is None else pxp.names[g]
                logp = next_q_log_probs if pxp is None else _select_min_q_log_probs(nq[g], nlp[g])
                r = batch["reward"] if pxp is None else batch["head_reward"][g]
                done = batch["terminated"] if pxp is None else batch["head_done"][g]
                is_cost = pxp is not None and pxp.kinds[g] == "cost"
                discount = cost_gamma if is_cost and cost_gamma is not None else gamma
                entropy = next_actor_entropy if not is_cost or cost_entropy_backup else torch.zeros_like(next_actor_entropy)
                n, lo, hi = (num_bins, min_v, max_v) if pxp is None else grids[g]
                bins = torch.linspace(lo, hi, n, device=logp.device)
                values = r[:, None] + discount**n_step * (1-done[:, None].to(r.dtype)) * (bins[None] - entropy[:, None])
                support_metrics[f"{kind}/target_below_support"] = (logp.exp() * (values < lo)).sum(-1).mean()
                support_metrics[f"{kind}/target_above_support"] = (logp.exp() * (values > hi)).sum(-1).mean()
                tp = target_probs if pxp is None else target_probs[g]
                support_metrics[f"{kind}/target_lower_endpoint_mass"] = tp[:, 0].mean()
                support_metrics[f"{kind}/target_upper_endpoint_mass"] = tp[:, -1].mean()
                # Retained for old dashboards; endpoint occupancy is not clipping probability.
                support_metrics[f"{kind}/target_endpoint_mass"] = (tp[:,0] + tp[:,-1]).mean()

        # Compute predicted q-value
        pred_qs_all, pred_q_infos = critic(
            observations=obs_all,
            actions=act_all,
            training=True,
        )
        if pxp is None:
            pred_log_probs = torch.chunk(pred_q_infos["log_prob"], 2, dim=1)[0]
            ce_loss = -(target_probs.unsqueeze(0) * pred_log_probs).sum(dim=-1)  # (2, B)
        else:
            pred = (pred_q_infos["log_prob"].chunk(2, dim=1)[0].view(pxp.G, 2, -1, num_bins)
                    if head_supports is None else tuple(lp.chunk(2, dim=1)[0] for lp in pred_q_infos["head_log_prob"]))
            # SUM over actual atoms, then the unchanged head/twin/sample reduction.
            ce_loss = torch.stack([-(target_probs[g].unsqueeze(0) * pred[g]).sum(dim=-1)
                                   for g in range(pxp.G)])  # (G, 2, B)
        if pxp is not None and cost_mask is not None:
            is_cost = torch.tensor([k == "cost" for k in pxp.kinds], device=ce_loss.device).view(-1, 1, 1)
            wmask = torch.where(is_cost, cost_mask.view(1, 1, -1).to(ce_loss.dtype).expand_as(ce_loss), torch.ones_like(ce_loss))
            critic_loss = (ce_loss * wmask).sum() / wmask.sum().clamp_min(1.0)
        else:
            critic_loss = ce_loss.mean()

    # Gradient step
    assert critic.optimizer is not None
    critic.optimizer.zero_grad(set_to_none=True)
    if use_amp:
        assert grad_scaler is not None
        grad_scaler.scale(critic_loss).backward()  # type: ignore
        grad_scaler.step(critic.optimizer)
        grad_scaler.update()
    else:
        critic_loss.backward()  # type: ignore
        critic.optimizer.step()

    # LR scheduler
    if critic.scheduler is not None:
        critic.scheduler.step()

    # Weight Normalization
    critic.normalize_parameters()

    update_info = {
        "loss": critic_loss,
        "max_entropy_bonus": max_entropy_bonus,
        **support_metrics,
    }
    update_info = add_prefix_to_keys(update_info, "critic")

    return update_info


@torch.no_grad()
def update_target_network(
    target_network: Network,
) -> dict[str, torch.Tensor]:
    # Use prepared/compiled EMA function for update
    target_network.ema_update_parameters()
    info: dict[str, torch.Tensor] = {}
    return info


def update_temperature(
    temperature: Network,
    entropy: torch.Tensor,
    target_entropy: float,
) -> dict[str, torch.Tensor]:
    """Update temperature network.

    Args:
        temperature: Temperature network.
        entropy: Current entropy value.
        target_entropy: Target entropy value.
    """

    temperature_value = temperature().clone()
    temperature_loss = temperature_value * (entropy.detach() - target_entropy).mean()

    assert temperature.optimizer is not None
    temperature.optimizer.zero_grad(set_to_none=True)
    temperature_loss.backward()
    temperature.optimizer.step()
    if temperature.scheduler is not None:
        temperature.scheduler.step()

    update_info = {
        "value": temperature_value,
        "loss": temperature_loss,
    }
    update_info = add_prefix_to_keys(update_info, "temperature")

    return update_info

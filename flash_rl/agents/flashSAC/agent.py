import math
import os
from dataclasses import dataclass, replace
from typing import Any, MutableMapping, Optional, cast

import gymnasium as gym
import numpy as np
import torch
import torch.optim as optim
from torch.amp.grad_scaler import GradScaler

from flash_rl.agents.base_agent import BaseAgent
from flash_rl.agents.flashSAC.network import (
    FlashSACActor,
    FlashSACDoubleCritic,
    FlashSACPrefitCritic,
    FlashSACTemperature,
)
from flash_rl.agents.flashSAC.success_schedule import SuccessCostSchedule
from flash_rl.agents.flashSAC.update import (
    update_actor,
    update_critic,
    update_target_network,
    update_temperature,
)
from flash_rl.agents.utils.network import Network
from flash_rl.agents.utils.reward_normalization import RewardNormalizer
from flash_rl.agents.utils.scheduler import warmup_cosine_decay_scheduler
from flash_rl.buffers.torch_buffer import TorchUniformBuffer
from flash_rl.types import NDArray, Tensor


@dataclass
class FlashSACConfig:
    seed: int
    normalize_reward: bool
    normalized_G_max: float

    asymmetric_observation: bool
    device_type: str

    buffer_max_length: int
    buffer_min_length: int
    buffer_device_type: str
    sample_batch_size: int

    learning_rate_init: float
    learning_rate_peak: float
    learning_rate_end: float
    learning_rate_warmup_rate: float
    learning_rate_warmup_step: int
    learning_rate_decay_rate: float
    learning_rate_decay_step: int

    actor_num_blocks: int
    actor_hidden_dim: int
    actor_bc_alpha: float
    actor_noise_zeta_mu: float
    actor_noise_zeta_max: int
    actor_update_period: int

    critic_num_blocks: int
    critic_hidden_dim: int
    critic_num_bins: int
    critic_min_v: float
    critic_max_v: float
    critic_target_update_tau: float

    temp_initial_value: float
    temp_target_sigma: float
    temp_target_entropy: float

    gamma: float
    n_step: int

    use_compile: bool
    compile_mode: str
    use_amp: bool

    load_optimizer: bool
    load_reward_normalizer: bool

    # physical-exploration patch 2: path of a pxp run's pxp_config.json whose `critic` block (pxp.critic) composes the
    # critic over the env's head signals; null = this repository's own double critic, unchanged.
    pxp_critic_config: Optional[str] = None
    # Two independent trunks, each shared across composed task/cost predictors.
    critic_shared_backbone: bool = False

    # physical-exploration patch 4: demonstrations, RLPD-style symmetric sampling. demo_path is an .npz of demo
    # transitions (tools/export_demos_flashsac.py) held in a separate buffer that is never overwritten; each update's
    # batch is demo_ratio demo rows and the rest online rows. null = no demos, unchanged.
    demo_path: Optional[str] = None
    demo_ratio: float = 0.5

    # physical-exploration: task-progress gate on the cost heads' actor weight. With lo/hi set, every cost head's weight
    # in the actor's Q is multiplied by g = clip((m - lo) / (hi - lo), 0, 1), m = running mean of the online per-step
    # reward (raw units; EMA with rate cost_weight_gate_rate per env step). The cost heads are trained as before.
    # null = constant weights, unchanged.
    cost_weight_gate_lo: Optional[float] = None
    cost_weight_gate_hi: Optional[float] = None
    cost_weight_gate_rate: float = 1e-4
    # physical-exploration: with cost_weight_gate_latch the gate never decreases (the running maximum of g is used), so
    # the cost term cannot close itself by slowing the task once it is on (c6: the weight fell from 0.24 to 0.10).
    cost_weight_gate_latch: bool = False
    # physical-exploration: warm-start aids. actor_freeze_updates: the first N agent updates skip the actor and
    # temperature updates (all critic heads train). cost_weight_ramp_steps: the cost heads' actor weight is multiplied by
    # a ramp from 0 to 1 over this many env steps after the freeze ends (0 while frozen); composes with the gate. 0 = off.
    actor_freeze_updates: int = 0
    # Inclusive post-insert physical clock; zero keeps the original fused architecture.
    cost_only_through_env_steps: int = 0
    cost_weight_ramp_steps: int = 0
    # Opt-in run-start physical-transition schedule, replacing the reward gate and freeze-relative ramp.
    # None preserves historical behavior. Counts include every training world and survive native recovery.
    # Initial actor/temperature freeze is independent: the physical clock advances during that freeze.
    cost_weight_ramp_start_steps: Optional[int] = None
    cost_weight_success_window_episodes: int = 0
    # init_replay_from: a replay_buffer.pt of the init_from run (narrower observation, task head only) loaded at a fresh
    # start with the new observation dims zero-padded; a trailing "valid" column in the stored heads marks those rows (0)
    # so the cost heads' TD loss ignores them (new rows: 1). null = fresh buffer, unchanged.
    init_replay_from: Optional[str] = None
    # physical-exploration: per-step discount of the cost heads' TD targets (the task head keeps gamma). null = gamma.
    cost_head_gamma: Optional[float] = None
    # Explicit cost-only grid; all null retains the historical common predictor.
    cost_critic_num_bins: Optional[int] = None
    cost_critic_min_v: Optional[float] = None
    cost_critic_max_v: Optional[float] = None
    cost_entropy_backup: bool = True  # historical soft cost target; suite explicitly disables it
    diagnose_support: bool = False
    # physical-exploration: warm start from another run's snapshot dir (actor.pt, critic.pt, target_critic.pt,
    # temperature.pt, reward_normalizer.pt). The actor and the task head's twin critics (members 0, 1) are loaded with
    # their input layers padded for extra observation dims (zero linear columns, neutral input-norm entries); extra
    # critic members (cost heads) keep their fresh init; optimizers and the replay buffer start fresh. Applied when the
    # agent is built; a resume snapshot of this run, if any, overrides it. null = off.
    init_from: Optional[str] = None


def categorical_supports(cfg, kinds):
    """Resolve explicit cost grids without changing task or task-only models."""
    cost = (cfg.cost_critic_num_bins, cfg.cost_critic_min_v, cfg.cost_critic_max_v)
    if all(v is None for v in cost):
        return None
    if any(v is None for v in cost):
        raise ValueError("set all three cost_critic grid fields together")
    if cost[0] < 2 or not math.isfinite(cost[1]) or not math.isfinite(cost[2]) or cost[1] >= cost[2]:
        raise ValueError("cost categorical grid needs >=2 atoms and finite increasing bounds")
    if "cost" not in kinds:
        return None  # plain remains the native two-critic task path
    task = (cfg.critic_num_bins, cfg.critic_min_v, cfg.critic_max_v)
    return tuple(cost if k == "cost" else task for k in kinds)


def _init_flashsac_networks(
    actor_observation_dim: int,
    critic_observation_dim: int,
    action_dim: int,
    cfg: FlashSACConfig,
    device: torch.device,
    num_qs: int = 2,
    head_supports=None,
) -> tuple[Network, Network, Network, Network]:
    # Create learning rate schedule
    warmup_cosine_decay_lr = warmup_cosine_decay_scheduler(
        init_value=cfg.learning_rate_init,
        peak_value=cfg.learning_rate_peak,
        end_value=cfg.learning_rate_end,
        warmup_steps=cfg.learning_rate_warmup_step,
        decay_steps=cfg.learning_rate_decay_step,
    )

    # Initialize actor
    actor_net = FlashSACActor(
        num_blocks=cfg.actor_num_blocks,
        input_dim=actor_observation_dim,
        hidden_dim=cfg.actor_hidden_dim,
        action_dim=action_dim,
    ).to(device)

    use_fused = device.type == "cuda" and torch.cuda.is_available()
    actor_optimizer = optim.Adam(actor_net.parameters(), lr=cfg.learning_rate_peak, fused=use_fused)
    actor_scheduler = torch.optim.lr_scheduler.LambdaLR(
        actor_optimizer,
        lr_lambda=lambda step: warmup_cosine_decay_lr(step) / cfg.learning_rate_peak,
    )
    actor = Network(
        network=actor_net,
        optimizer=actor_optimizer,
        scheduler=actor_scheduler,
        compile_network=cfg.use_compile,
        compile_mode=cfg.compile_mode,
        use_weight_normalization=True,
    )
    # Manually compile `get_mean_and_std` function
    if cfg.use_compile:
        actor.network.get_mean_and_std = torch.compile(actor.network.get_mean_and_std, mode=cfg.compile_mode)  # type: ignore

    # Initialize critic
    def make_critic():
        input_dim = critic_observation_dim + action_dim
        if cfg.cost_only_through_env_steps:
            return FlashSACPrefitCritic(cfg.critic_num_blocks, input_dim,
                                       cfg.critic_hidden_dim, head_supports).to(device)
        return FlashSACDoubleCritic(
            num_blocks=cfg.critic_num_blocks, input_dim=input_dim, hidden_dim=cfg.critic_hidden_dim,
            num_bins=cfg.critic_num_bins, min_v=cfg.critic_min_v, max_v=cfg.critic_max_v,
            num_qs=num_qs, head_supports=head_supports, shared_backbone=cfg.critic_shared_backbone,
        ).to(device)

    critic_net = make_critic()

    critic_optimizer = optim.Adam(
        critic_net.parameters(),
        lr=cfg.learning_rate_peak,
        fused=use_fused,
    )
    critic_scheduler = torch.optim.lr_scheduler.LambdaLR(
        critic_optimizer,
        lr_lambda=lambda step: warmup_cosine_decay_lr(step) / cfg.learning_rate_peak,
    )
    critic = Network(
        network=critic_net,
        optimizer=critic_optimizer,
        scheduler=critic_scheduler,
        compile_network=cfg.use_compile,
        compile_mode=cfg.compile_mode,
        use_weight_normalization=True,
    )

    # Initialize target critic (same as critic but no optimizer)
    target_critic_net = make_critic()
    target_critic_net.load_state_dict(critic_net.state_dict())
    target_critic = Network(
        network=target_critic_net,
        optimizer=None,
        scheduler=None,
        compile_network=cfg.use_compile,
        compile_mode=cfg.compile_mode,
        use_weight_normalization=True,
        ema_source=critic,  # wire EMA update source
        ema_tau=cfg.critic_target_update_tau,
    )

    # Initialize temperature
    temp_net = FlashSACTemperature(cfg.temp_initial_value).to(device)
    temp_optimizer = optim.Adam(
        temp_net.parameters(),
        lr=cfg.learning_rate_peak,
        fused=use_fused,
    )
    temp_scheduler = torch.optim.lr_scheduler.LambdaLR(
        temp_optimizer,
        lr_lambda=lambda step: warmup_cosine_decay_lr(step) / cfg.learning_rate_peak,
    )
    temperature = Network(
        network=temp_net,
        optimizer=temp_optimizer,
        scheduler=temp_scheduler,
        compile_network=cfg.use_compile,
        compile_mode=cfg.compile_mode,
        use_weight_normalization=False,
    )

    # normalize network parameters after initialization
    actor.normalize_parameters()
    critic.normalize_parameters()
    target_critic.normalize_parameters()

    return actor, critic, target_critic, temperature


@torch.compile
def _build_truncated_zeta_cdf(mu: float, max_n: int) -> torch.Tensor:
    """
    Build the truncated zeta CDF for the given mu and max_n.
    """
    ns = torch.arange(1, max_n + 1, dtype=torch.float32)
    pmf = ns ** (-mu)
    pmf = pmf / torch.sum(pmf)
    cdf = torch.cumsum(pmf, dim=0)
    return cdf


@torch.compile
def _sample_integer_from_cdf(cdf: torch.Tensor) -> torch.Tensor:
    """
    Sample an integer from the given CDF.
    Returns a 0-d int32 tensor.
    """
    u = torch.rand((), device=cdf.device)
    idx = torch.argmax((u < cdf).to(torch.int32))
    return (idx + 1).to(torch.int32)


def _sample_flashsac_actions(
    actor: Network,
    noise: torch.Tensor,
    observations: torch.Tensor,
    temperature: float,
    cur_count: torch.Tensor,
    cur_n: torch.Tensor,
    zeta_cdf: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample actions with noise repeat logic fully in torch."""
    # forward actor → distribution mean and std
    mean, std = actor.apply(
        "get_mean_and_std",
        observations=observations,
        training=False,
    )
    # return deterministic actions without changing noise sampling params
    if temperature == 0.0:
        actions = torch.tanh(mean)
        return noise, actions, cur_count, cur_n

    # reinit noise after a certain number of steps (only during training)
    reinit = (cur_count == 0) | (cur_count >= cur_n)

    new_noise = torch.randn_like(mean)
    new_n = _sample_integer_from_cdf(zeta_cdf)

    noise = torch.where(reinit, new_noise, noise)
    cur_n = torch.where(reinit, new_n, cur_n)
    cur_count = torch.where(reinit, torch.zeros_like(cur_count), cur_count)

    # sample action
    actions = torch.tanh(mean + std * noise * temperature)

    return noise, actions, cur_count + 1, cur_n


def _update_networks(
    batch: dict[str, torch.Tensor],
    actor: Network,
    critic: Network,
    target_critic: Network,
    temperature: Network,
    cfg: FlashSACConfig,
    do_actor_update: bool,
    device: torch.device,
    grad_scaler: Optional[GradScaler],
    pxp: Any = None,
    cost_gate: Optional[float] = None,
    cost_mask: Optional[torch.Tensor] = None,
) -> dict[str, torch.Tensor]:
    if do_actor_update:
        # Update actor
        actor_info = update_actor(
            actor=actor,
            critic=critic,
            temperature=temperature,
            batch=batch,  # type: ignore
            bc_alpha=cfg.actor_bc_alpha,
            device=device,
            use_amp=cfg.use_amp,
            grad_scaler=grad_scaler,
            pxp=pxp,
            cost_gate=cost_gate,
        )

        # Update temperature
        temperature_info = update_temperature(
            temperature=temperature,
            entropy=actor_info["actor/entropy"],
            target_entropy=cfg.temp_target_entropy,
        )
    else:
        actor_info = {}
        temperature_info = {}

    # Update critic
    critic_info = update_critic(
        actor=actor,  # updated
        critic=critic,
        target_critic=target_critic,
        temperature=temperature,  # updated
        batch=batch,  # type: ignore
        min_v=cfg.critic_min_v,
        max_v=cfg.critic_max_v,
        num_bins=cfg.critic_num_bins,
        gamma=cfg.gamma,
        n_step=cfg.n_step,
        device=device,
        use_amp=cfg.use_amp,
        grad_scaler=grad_scaler,
        pxp=pxp,
        cost_gamma=cfg.cost_head_gamma,
        cost_entropy_backup=cfg.cost_entropy_backup,
        diagnose_support=cfg.diagnose_support,
        head_supports=categorical_supports(cfg, ("task",) if pxp is None else pxp.kinds),
        cost_mask=cost_mask,
        cost_index_from_upper=cfg.cost_only_through_env_steps > 0,
    )

    target_critic_info = update_target_network(
        target_network=target_critic,
    )

    # Merge all info dicts
    update_info = {
        **actor_info,
        **critic_info,
        **target_critic_info,
        **temperature_info,
    }

    return update_info


def _load_demo_buffer(cfg: FlashSACConfig, observation_space, action_space, n_demo: int) -> TorchUniformBuffer:
    """Patch 4: the demo transitions of cfg.demo_path in a buffer of exactly their size, sampled n_demo rows at a time."""
    import numpy as np

    assert 0 < n_demo < cfg.sample_batch_size, "demo_ratio must leave both demo and online rows in a batch"
    assert cfg.n_step == 1, "demo transitions are one-step"
    d = np.load(cfg.demo_path)
    n, obs_dim = d["obs"].shape
    assert obs_dim == observation_space.shape[-1], f"demo obs width {obs_dim} != env {observation_space.shape[-1]}"
    assert d["action"].shape[1] == action_space.shape[-1], "demo action width differs from the env's"
    buf = TorchUniformBuffer(observation_space=observation_space, action_space=action_space, n_step=1, gamma=cfg.gamma,
                             max_length=n, min_length=n, sample_batch_size=n_demo, device_type=cfg.buffer_device_type)
    tr = {"observation": d["obs"], "action": d["action"], "reward": d["reward"], "terminated": d["terminated"],
          "truncated": d["truncated"], "next_observation": d["next_obs"]}
    if "heads" in d.files:
        tr["heads"] = d["heads"]
    buf.add(tr)
    assert len(buf) == n
    print(f"\033[32m[FlashSAC]\033[0m demo buffer: {n} transitions from {cfg.demo_path}, {n_demo} of "
          f"{cfg.sample_batch_size} rows per batch, {int(d['terminated'].sum())} terminal, "
          f"reward mean {float(d['reward'].mean()):.3f}", flush=True)
    return buf


def _resolve_compile_mode(mode: str) -> str:
    """Resolve 'auto' compile mode based on the installed torch version."""
    if mode != "auto":
        return mode
    major, minor = (int(x) for x in torch.__version__.split(".")[:2])
    if (major, minor) >= (2, 9):
        return "max-autotune"
    return "reduce-overhead"


class FlashSACAgent(BaseAgent[FlashSACConfig]):
    def __init__(
        self,
        observation_space: gym.spaces.Space[NDArray],
        action_space: gym.spaces.Space[NDArray],
        env_info: dict[str, Any],
        cfg: FlashSACConfig,
    ):
        """
        FlashSAC agent implementation in PyTorch.
        """

        self._critic_observation_dim: int = observation_space.shape[-1]  # type: ignore
        self._action_dim: int = action_space.shape[-1]  # type: ignore
        if cfg.asymmetric_observation:
            self._actor_observation_dim = env_info["actor_observation_size"][-1]
        else:
            self._actor_observation_dim = self._critic_observation_dim

        temp_target_entropy = 0.5 * self._action_dim * math.log(2 * math.pi * math.e * cfg.temp_target_sigma**2)
        compile_mode = _resolve_compile_mode(cfg.compile_mode)
        cfg = replace(cfg, temp_target_entropy=temp_target_entropy, compile_mode=compile_mode)

        super().__init__(
            observation_space,
            action_space,
            env_info,
            cfg,
        )
        self._cfg = cfg

        device_type = cfg.device_type
        device_type = (
            device_type
            if device_type.startswith("cuda") and ":" in device_type
            else ("cuda:0" if device_type.startswith("cuda") else "cpu")
        )
        self._device = torch.device(device_type)

        # pxp.critic composition (patch 2): 2 twins per head as one fused ensemble ("separate" layout)
        self._pxp = None
        if cfg.pxp_critic_config:
            import json

            from pxp.critic import from_config

            with open(cfg.pxp_critic_config) as f:
                critic_cfg = json.load(f)["critic"]
            self._pxp = from_config(critic_cfg, [tuple(h) for h in env_info["head_spec"]])
            assert self._pxp.layout == "separate", "FlashSAC composes heads as separate twin critics (layout: separate)"
            assert cfg.n_step == 1, "head signals are one-step"
        assert cfg.cost_head_gamma is None or (self._pxp is not None and 0.0 <= cfg.cost_head_gamma < 1.0), \
            "cost_head_gamma needs a composed critic with cost heads and a value in [0, 1)"
        self._gate_on = cfg.cost_weight_gate_lo is not None or cfg.cost_weight_gate_hi is not None
        self.success_cost_schedule = None
        if cfg.cost_weight_success_window_episodes:
            if self._gate_on or cfg.cost_weight_ramp_steps or cfg.cost_weight_ramp_start_steps is not None:
                raise ValueError("the success schedule replaces the reward gate and transition ramp")
            if self._pxp is None or self._pxp.kinds.count("cost") != 1:
                raise ValueError("the success schedule requires one composed cost head")
            cost_index = self._pxp.kinds.index("cost")
            self.success_cost_schedule = SuccessCostSchedule(
                cfg.cost_weight_success_window_episodes, self._pxp.weight_vector[cost_index]
            )
        if cfg.cost_weight_ramp_start_steps is not None:
            assert cfg.cost_weight_ramp_start_steps >= 0 and cfg.cost_weight_ramp_steps > 0, \
                "physical-transition ramp needs a nonnegative start and positive duration"
            assert not self._gate_on, \
                "physical-transition ramp replaces the reward gate; actor freezing is independent"
        self._reward_mean: Optional[float] = None
        self._gate_max: float = 0.0
        if self._gate_on:
            assert cfg.cost_weight_gate_lo is not None and cfg.cost_weight_gate_hi is not None, "set both gate bounds"
            assert cfg.cost_weight_gate_hi > cfg.cost_weight_gate_lo, "cost_weight_gate_hi must exceed lo"
            assert self._pxp is not None and "cost" in self._pxp.kinds, "the cost-weight gate needs a pxp critic with a cost head"

        if cfg.critic_shared_backbone and (self._pxp is None or "cost" not in self._pxp.kinds):
            raise ValueError("shared critic requires composed task and cost heads")
        if cfg.critic_shared_backbone and cfg.init_from:
            raise ValueError("shared critic starts from scratch; independent-critic warm starts are unsupported")

        if cfg.cost_only_through_env_steps:
            if (cfg.cost_only_through_env_steps < 0 or self._pxp is None
                    or self._pxp.kinds != ("task", "cost") or cfg.critic_shared_backbone):
                raise ValueError("cost-only prefit needs independent task and cost twins")
            if (cfg.cost_critic_max_v is None or cfg.cost_critic_max_v > 0 or cfg.cost_entropy_backup
                    or cfg.normalize_reward or self._pxp.cost_scale != 1 or cfg.init_replay_from):
                raise ValueError("cost-only prefit needs raw negative cost, a nonpositive grid and fresh replay")

        # Initialize networks
        (
            self._actor,
            self._critic,
            self._target_critic,
            self._temperature,
        ) = _init_flashsac_networks(
            actor_observation_dim=self._actor_observation_dim,
            critic_observation_dim=self._critic_observation_dim,
            action_dim=self._action_dim,
            cfg=self._cfg,
            device=self._device,
            num_qs=2 if self._pxp is None else 2 * self._pxp.G,
            head_supports=categorical_supports(self._cfg, ("task",) if self._pxp is None else self._pxp.kinds),
        )
        if cfg.cost_only_through_env_steps:
            # The joint optimizer owns both heads. Adam creates moments and advances
            # its per-parameter step only for tensors with gradients. During prefit,
            # only the cost tensors participate in forward, normalization and EMA.
            view = dict(compile_network=cfg.use_compile, compile_mode=cfg.compile_mode,
                        use_weight_normalization=True)
            self._cost_twins = Network(self._critic.network.twins_by_head[1],
                                       optimizer=self._critic.optimizer,
                                       scheduler=self._critic.scheduler, **view)
            self._target_cost_twins = Network(self._target_critic.network.twins_by_head[1],
                                              ema_source=self._cost_twins,
                                              ema_tau=cfg.critic_target_update_tau, **view)
        self._update_step = 0
        self._env_steps = 0                    # env transitions seen (for cost_weight_ramp_steps)
        self._heads_valid_col = False          # init_replay_from: stored heads carry a trailing valid column
        self._ramp_start: Optional[int] = None  # env step at which the actor freeze ended

        # Grad scaler for FP16 AMP
        self._grad_scaler = GradScaler(device=self._device.type, enabled=self._cfg.use_amp)

        # Noise repetition (zeta distribution)
        self._zeta_cdf = _build_truncated_zeta_cdf(
            mu=self._cfg.actor_noise_zeta_mu, max_n=self._cfg.actor_noise_zeta_max
        ).to(self._device)
        self._cur_noise_repeat_n = torch.tensor(1, dtype=torch.int32, device=self._device)
        self._cur_noise_repeat_count = torch.tensor(0, dtype=torch.int32, device=self._device)
        action_shape = tuple(action_space.shape) if action_space.shape is not None else ()
        self._cached_noise = torch.randn(action_shape, device=self._device)

        # Reward normalizer
        self.reward_normalizer = None
        if self._cfg.normalize_reward:
            self.reward_normalizer = RewardNormalizer(
                gamma=self._cfg.gamma,
                G_max=self._cfg.normalized_G_max,
                load_rms=self._cfg.load_reward_normalizer,
                device=self._device,
            )

        # Demo buffer (patch 4): rebuilt from the .npz on every start, so resume snapshots need not carry it
        n_demo = int(round(self._cfg.demo_ratio * self._cfg.sample_batch_size)) if self._cfg.demo_path else 0
        self._demo_buffer = None
        if n_demo:
            self._demo_buffer = _load_demo_buffer(self._cfg, observation_space, action_space, n_demo)

        if self._cfg.init_from:
            self._apply_init_from(self._cfg.init_from)

        # Replay buffer
        self._replay_buffer = TorchUniformBuffer(
            observation_space=observation_space,
            action_space=action_space,
            n_step=self._cfg.n_step,
            gamma=self._cfg.gamma,
            max_length=self._cfg.buffer_max_length,
            min_length=self._cfg.buffer_min_length,
            sample_batch_size=self._cfg.sample_batch_size - n_demo,
            device_type=self._cfg.buffer_device_type,
        )
        if self._cfg.init_replay_from:
            self._apply_init_replay_from(self._cfg.init_replay_from)

    def sample_actions(
        self,
        interaction_step: int,
        prev_transition: MutableMapping[str, Tensor],
        training: bool,
    ) -> Tensor:
        if training:
            temperature = 1.0
        else:
            temperature = 0.0

        observations = prev_transition["next_observation"]
        if self._cfg.asymmetric_observation:
            observations = observations[:, : self._actor_observation_dim]

        observations = torch.as_tensor(observations, dtype=torch.float32).to(self._device)

        with torch.no_grad():
            (
                self._cached_noise,
                actions,
                self._cur_noise_repeat_count,
                self._cur_noise_repeat_n,
            ) = _sample_flashsac_actions(
                actor=self._actor,
                noise=self._cached_noise,
                observations=observations,
                temperature=temperature,
                cur_count=self._cur_noise_repeat_count,
                cur_n=self._cur_noise_repeat_n,
                zeta_cdf=self._zeta_cdf,
            )

        return actions.cpu().numpy()

    def sample_evaluation_actions(
        self, observations: Tensor, *, generator: torch.Generator
    ) -> Tensor:
        """Sample the deployed SAC policy without touching training exploration state."""
        observations = torch.as_tensor(observations, dtype=torch.float32, device=self._device)
        if self._cfg.asymmetric_observation:
            observations = observations[:, : self._actor_observation_dim]
        with torch.no_grad():
            mean, std = self._actor.apply(
                "get_mean_and_std", observations=observations, training=False
            )
            noise = torch.randn(mean.shape, dtype=mean.dtype, device=mean.device, generator=generator)
            return torch.tanh(mean + std * noise).cpu().numpy()

    def process_transition(self, transition: MutableMapping[str, Tensor]) -> None:
        if self._heads_valid_col:   # init_replay_from: new rows carry valid = 1
            h = np.asarray(transition["heads"], dtype=np.float32).reshape(len(np.asarray(transition["reward"])), -1)
            transition["heads"] = np.concatenate([h, np.ones((h.shape[0], 1), np.float32)], 1)
        # add to replay buffer
        self._replay_buffer.add(transition)
        self._env_steps += int(np.size(np.asarray(transition["reward"])))

        if self._gate_on:   # running mean of the raw online reward for the cost-weight gate
            r = float(np.mean(np.asarray(transition["reward"], dtype=np.float64)))
            m = self._reward_mean
            self._reward_mean = r if m is None else m + self._cfg.cost_weight_gate_rate * (r - m)

        # update reward normalizer
        if self._cfg.normalize_reward:
            assert "reward" in transition and self.reward_normalizer is not None
            self.reward_normalizer.update_reward_stats(
                reward=torch.as_tensor(transition["reward"], device=self._device),
                terminated=torch.as_tensor(transition["terminated"], device=self._device),
                truncated=torch.as_tensor(transition["truncated"], device=self._device),
            )

    def can_start_training(self) -> bool:
        return self._replay_buffer.can_sample()

    def cost_prefit_active(self) -> bool:
        limit = self._cfg.cost_only_through_env_steps
        return limit > 0 and self._env_steps <= limit

    def _update_cost_twins(self, batch):
        cfg = self._cfg
        cost_batch = dict(batch, reward=batch["head_reward"][1], terminated=batch["head_done"][1])
        info = update_critic(
            actor=self._actor, critic=self._cost_twins, target_critic=self._target_cost_twins,
            temperature=self._temperature, batch=cost_batch,
            min_v=cfg.cost_critic_min_v, max_v=cfg.cost_critic_max_v, num_bins=cfg.cost_critic_num_bins,
            gamma=cfg.gamma if cfg.cost_head_gamma is None else cfg.cost_head_gamma,
            n_step=cfg.n_step, device=self._device, use_amp=cfg.use_amp, grad_scaler=self._grad_scaler,
            scalar_cost_name=self._pxp.names[1], diagnose_support=cfg.diagnose_support,
        )
        update_target_network(self._target_cost_twins)
        return info

    def update(self) -> dict[str, Any]:
        batch = cast(dict[str, torch.Tensor], self._replay_buffer.sample())
        if self._demo_buffer is not None:   # patch 4: online rows first, then demo rows
            demo = cast(dict[str, torch.Tensor], self._demo_buffer.sample())
            assert demo.keys() == batch.keys(), f"demo fields {sorted(demo)} != online fields {sorted(batch)}"
            n_online = len(batch["reward"])
            batch = {k: torch.cat([batch[k], demo[k]], dim=0) for k in batch}

        for k, v in batch.items():
            batch[k] = v.to(self._device, non_blocking=True)

        if self._cfg.asymmetric_observation:
            batch["actor_observation"] = batch["observation"][:, : self._actor_observation_dim]
            batch["actor_next_observation"] = batch["next_observation"][:, : self._actor_observation_dim]
        else:
            batch["actor_observation"] = batch["observation"]
            batch["actor_next_observation"] = batch["next_observation"]

        if self._pxp is not None:   # per-head rewards / dones in raw units, normalised below with the same scale
            from pxp.critic import torch_face as C

            batch["head_reward"], batch["head_done"] = C.head_rewards_and_dones(
                self._pxp, batch["heads"][:, list(self._pxp.columns)], batch["reward"], batch["terminated"])

        if self._cfg.normalize_reward:
            assert self.reward_normalizer is not None
            # batch["unnormalized_reward"] = batch["reward"].clone()
            batch["reward"] = self.reward_normalizer.normalize_rewards(batch["reward"])
            if self._pxp is not None:
                batch["head_reward"] = self.reward_normalizer.normalize_rewards(batch["head_reward"])

        # Update step
        prefit = self.cost_prefit_active()
        frozen = prefit or self._update_step < self._cfg.actor_freeze_updates
        if (self._cfg.cost_weight_ramp_start_steps is None and not frozen
                and self._cfg.cost_weight_ramp_steps > 0 and self._ramp_start is None):
            self._ramp_start = self._env_steps
        ramp = self._cost_ramp(frozen)
        cost_mult = (self._cost_gate() if self._gate_on else 1.0) * ramp
        success_schedule = self.success_cost_schedule
        if success_schedule is not None:
            cost_mult = success_schedule.success_fraction
        do_actor_update = not frozen and self._update_step % self._cfg.actor_update_period == 0
        if prefit:
            _update_info = self._update_cost_twins(batch)
        else:
            _update_info = _update_networks(
                batch=batch,
                actor=self._actor,
                critic=self._critic,
                target_critic=self._target_critic,
                temperature=self._temperature,
                cfg=self._cfg,
                do_actor_update=do_actor_update,
                device=self._device,
                grad_scaler=self._grad_scaler,
                pxp=self._pxp,
                cost_gate=cost_mult if (success_schedule is not None or self._gate_on
                                        or self._cfg.cost_weight_ramp_steps > 0) else None,
                cost_mask=batch["heads"][:, -1] if self._heads_valid_col else None,
            )
        self._update_step += 1
        if success_schedule is not None and do_actor_update:
            success_schedule.record_actor_update(self._env_steps, self._update_step)

        # Convert tensors to floats
        update_info: dict[str, float] = {}
        for key, value in _update_info.items():
            if isinstance(value, torch.Tensor):
                update_info[key] = value.item()
            elif not isinstance(value, dict):
                update_info[key] = float(value)
        if self._demo_buffer is not None:
            update_info["demo/batch_demo_rows"] = float(len(batch["reward"]) - n_online)
            update_info["demo/batch_online_rows"] = float(n_online)
            update_info["demo/batch_demo_reward_mean"] = batch["reward"][n_online:].mean().item()   # normalised
            update_info["demo/batch_online_reward_mean"] = batch["reward"][:n_online].mean().item()
        if self.reward_normalizer is not None:
            inverse_d = self.reward_normalizer.normalize_rewards(torch.ones(1, device=self._device)).item()
            update_info["normalization/D_task"] = 1.0 / inverse_d
            if self._pxp is not None:
                for g, kind in enumerate(self._pxp.kinds):
                    if kind == "cost":
                        update_info[f"cost/{self._pxp.names[g]}/learner_scaled_mean"] = -batch["head_reward"][g].mean().item()
        if self._gate_on:
            update_info["cost_gate/gate"] = self._cost_gate()
            update_info["cost_gate/exposed"] = float(self._cost_gate() > 0)
            update_info["cost_gate/fully_open"] = float(self._cost_gate() == 1)
            update_info["cost_gate/reward_mean"] = float("nan") if self._reward_mean is None else self._reward_mean
        if self._cfg.actor_freeze_updates > 0 or self._cfg.cost_only_through_env_steps:
            update_info["actor/frozen"] = float(frozen)
        if self._cfg.cost_weight_ramp_steps > 0:
            update_info["actor/cost_ramp"] = ramp

        return update_info

    def _cost_ramp(self, frozen: bool) -> float:
        if self._cfg.cost_weight_ramp_start_steps is not None:
            return float(min(max((self._env_steps - self._cfg.cost_weight_ramp_start_steps)
                                 / self._cfg.cost_weight_ramp_steps, 0.0), 1.0))
        if self._cfg.cost_weight_ramp_steps <= 0:
            return 1.0
        if frozen or self._ramp_start is None:
            return 0.0
        return float(min(max((self._env_steps - self._ramp_start) / self._cfg.cost_weight_ramp_steps, 0.0), 1.0))

    def _cost_gate(self) -> float:
        if self._reward_mean is None:
            return 0.0
        lo, hi = self._cfg.cost_weight_gate_lo, self._cfg.cost_weight_gate_hi
        g = float(min(max((self._reward_mean - lo) / (hi - lo), 0.0), 1.0))
        if self._cfg.cost_weight_gate_latch:
            self._gate_max = max(self._gate_max, g)
            return self._gate_max
        return g

    def _apply_init_replay_from(self, path: str) -> None:
        """Load an older run's replay buffer (narrower observation, task head only) for the task head: observation dims
        zero-padded to this run's width, cost-head signals 0, and a trailing valid column = 0 in the stored heads; new
        transitions get valid = 1 and the cost heads' TD loss only counts valid rows."""
        import tempfile
        d = torch.load(path, map_location="cpu", weights_only=False)
        n = int(d["num_in_buffer"]); width = int(self._replay_buffer._observations.shape[-1]); old = int(d["observation"].shape[-1])
        assert old <= width, f"init_replay_from observation width {old} > this run's {width}"
        G = self._pxp.G if self._pxp is not None else 1
        pad = lambda x: torch.cat([x, torch.zeros(x.shape[0], width - old, dtype=x.dtype)], 1)
        heads_old = d["heads"] if "heads" in d else torch.zeros(n, 1)
        heads = torch.zeros(n, G + 1, dtype=torch.float32); heads[:, : heads_old.shape[1]] = heads_old[:, :G]   # task col; cost cols 0; valid 0
        out = dict(d); out["observation"] = pad(d["observation"]); out["next_observation"] = pad(d["next_observation"]); out["heads"] = heads
        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            torch.save(out, f.name)
        self._replay_buffer.load(f.name); os.unlink(f.name)
        self._heads_valid_col = True
        print(f"\033[32m[FlashSAC]\033[0m init_replay_from {path}: {n} transitions, obs {old}->{width} (padded), heads {heads_old.shape[1]}->{G}+valid (old rows valid=0: cost heads skip them)")

    def _apply_init_from(self, path: str) -> None:
        """Load actor + task-head critics from `path` (a snapshot of a run with the same architecture, possibly fewer
        observation dims and fewer critic members), see FlashSACConfig.init_from."""
        import torch.nn.functional as F  # noqa: F401

        def net_module(net):
            return getattr(net.network, "_orig_mod", net.network)

        def insert(t, dim, at, n, fill):
            if n == 0:
                return t
            shape = list(t.shape); shape[dim] = n
            pad = torch.full(shape, fill, dtype=t.dtype, device=t.device)
            return torch.cat([t.narrow(dim, 0, at), pad, t.narrow(dim, at, t.shape[dim] - at)], dim=dim)

        def padded(src, cur, obs_old, obs_new, ensemble):
            """src: loaded state dict; cur: the live module's state dict. Members i < N_old of each tensor are taken from
            src (input-layer tensors padded), the rest stay as in cur."""
            out = {}
            n = obs_new - obs_old
            for k, v in cur.items():
                if k not in src:
                    out[k] = v; continue
                t = src[k].to(v.device)
                if k.startswith("embedder.norm."):
                    fill = 1.0 if k.endswith(("weight", "running_var")) else 0.0
                    t = insert(t, t.ndim - 1, obs_old, n, fill)
                elif k == "embedder.w.w.weight" or k == "embedder.w.weight":
                    t = insert(t, t.ndim - 1, obs_old, n, 0.0)
                if ensemble and t.shape[0] < v.shape[0]:      # fewer members in src: fill the first ones
                    merged = v.clone(); merged[: t.shape[0]] = t; t = merged
                assert t.shape == v.shape, f"{k}: {tuple(t.shape)} vs {tuple(v.shape)}"
                out[k] = t
            return out

        def load_sd(fname):
            sd = torch.load(os.path.join(path, fname), map_location=self._device, weights_only=False)["network_state_dict"]
            return {k.replace("_orig_mod.", ""): v for k, v in sd.items()}

        actor_sd = load_sd("actor.pt"); critic_sd = load_sd("critic.pt"); target_sd = load_sd("target_critic.pt")
        for net, sd in ((self._critic, critic_sd), (self._target_critic, target_sd)):
            module = net_module(net)
            if isinstance(module, FlashSACPrefitCritic):
                # Import the parent's task twins only. Warm-starting and resuming
                # have different semantics: load() restores both fitted heads.
                if "twins_by_head.0.predictor.bin_values" in sd:
                    prefix = "twins_by_head.0."
                    task = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
                else:
                    task = {}
                    for key, value in sd.items():
                        if key.startswith("head_predictors.") and not key.startswith("head_predictors.0."):
                            continue
                        key = key.replace("head_predictors.0.", "predictor.")
                        task[key] = value if key.endswith("bin_values") else value[:2]
                sd.clear()
                sd.update(task)
                module = module.twins_by_head[0]
                if sd.keys() != module.state_dict().keys() or sd["embedder.norm.weight"].shape[0] != 2:
                    raise ValueError("init_from does not contain a complete native task twin")
            if module.head_supports is not None:
                # init_from is actor + task warm start, with all cost twins freshly initialized.
                for key in list(sd):
                    if key.startswith("predictor."):
                        value = sd.pop(key)
                        sd["head_predictors.0." + key[len("predictor."):]] = value if key.endswith("bin_values") else value[:2]
                    elif key.startswith("head_predictors.") and not key.startswith("head_predictors.0."):
                        del sd[key]
                    elif not key.startswith("head_predictors."):
                        sd[key] = sd[key][:2]
                grid = sd.get("head_predictors.0.bin_values")
                if grid is None or not torch.equal(grid.to(module.head_predictors[0].bin_values), module.head_predictors[0].bin_values):
                    raise ValueError("init_from task categorical grid mismatch")
            else:
                grid = sd.get("predictor.bin_values")
                if grid is None or not torch.equal(grid.to(module.predictor.bin_values), module.predictor.bin_values):
                    raise ValueError("init_from categorical grid/layout mismatch")
        obs_old_actor = actor_sd["embedder.norm.weight"].numel()
        obs_old_critic = critic_sd["embedder.norm.weight"].shape[-1] - self._action_dim
        with torch.no_grad():
            a = net_module(self._actor); a.load_state_dict(padded(actor_sd, a.state_dict(), obs_old_actor, self._actor_observation_dim, False))
            c = net_module(self._critic)
            tc = net_module(self._target_critic)
            if isinstance(c, FlashSACPrefitCritic):
                c, tc = c.twins_by_head[0], tc.twins_by_head[0]
                if actor_sd.keys() != a.state_dict().keys():
                    raise ValueError("init_from does not contain the complete native actor")
            c.load_state_dict(padded(critic_sd, c.state_dict(), obs_old_critic, self._critic_observation_dim, True))
            tc.load_state_dict(padded(target_sd, tc.state_dict(), obs_old_critic, self._critic_observation_dim, True))
        self._temperature.load(os.path.join(path, "temperature.pt"), load_optimizer=False)
        rn = os.path.join(path, "reward_normalizer.pt")
        if self.reward_normalizer is not None and os.path.isfile(rn):
            self.reward_normalizer.load(rn)                     # return statistics (G_rms, G_r_max) from the source run;
            self.reward_normalizer.G_r = torch.zeros(1, dtype=torch.float32, device=self._device)   # per-world accumulators restart (re-sized to this run's worlds)
        n_src = critic_sd["embedder.norm.weight"].shape[0]
        print(f"\033[32m[FlashSAC]\033[0m init_from {path}: actor obs {obs_old_actor}->{self._actor_observation_dim} (padded), "
              f"critic members 0..{n_src - 1} of {net_module(self._critic).num_qs} obs {obs_old_critic}->{self._critic_observation_dim} (padded), "
              f"temperature + reward normalizer loaded; optimizers and replay fresh. A resume snapshot of this run overrides this.")

    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        import json
        from dataclasses import asdict
        module = getattr(self._critic.network, "_orig_mod", self._critic.network)
        with open(os.path.join(path, "categorical.json"), "w") as f:
            metadata = module.categorical_metadata()
            metadata["kinds"] = ["task"] if self._pxp is None else list(self._pxp.kinds)
            metadata["names"] = ["task"] if self._pxp is None else list(self._pxp.names)
            json.dump(metadata, f, indent=2)
        with open(os.path.join(path, "agent_config.json"), "w") as f:
            json.dump(asdict(self._cfg), f, indent=2)
        self._actor.save(os.path.join(path, "actor.pt"))
        self._critic.save(os.path.join(path, "critic.pt"))
        self._target_critic.save(os.path.join(path, "target_critic.pt"))
        self._temperature.save(os.path.join(path, "temperature.pt"))
        if self.reward_normalizer is not None:
            self.reward_normalizer.save(os.path.join(path, "reward_normalizer.pt"))

        agent_state: dict[str, Any] = {
            "update_step": self._update_step,
            "grad_scaler_state_dict": self._grad_scaler.state_dict(),
        }
        if self._gate_on:
            agent_state["reward_mean"] = self._reward_mean
            agent_state["gate_max"] = self._gate_max
        agent_state["env_steps"] = self._env_steps
        agent_state["ramp_start"] = self._ramp_start
        if self.success_cost_schedule is not None:
            agent_state["success_cost_schedule"] = self.success_cost_schedule.state_dict()
        torch.save(agent_state, os.path.join(path, "agent_state.pt"))
        print(f"\033[32m[FlashSAC]\033[0m Successfully saved checkpoint {self._update_step} at {path}.")

    def save_replay_buffer(self, path: str) -> None:
        self._replay_buffer.save(os.path.join(path, "replay_buffer.pt"))
        print(f"\033[32m[FlashSAC]\033[0m Successfully saved replay buffer at {path}.")

    def load(self, path: str) -> None:
        # Validate both scientific grids before mutating any live actor or critic.
        for net, filename in ((self._critic, "critic.pt"), (self._target_critic, "target_critic.pt")):
            state = torch.load(os.path.join(path, filename), map_location=self._device, weights_only=False)["network_state_dict"]
            state = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
            getattr(net.network, "_orig_mod", net.network).validate_grid_state(state)
        load_optimizer = self._cfg.load_optimizer
        self._actor.load(os.path.join(path, "actor.pt"), load_optimizer=load_optimizer)
        self._critic.load(os.path.join(path, "critic.pt"), load_optimizer=load_optimizer)
        self._target_critic.load(os.path.join(path, "target_critic.pt"), load_optimizer=False)
        self._temperature.load(os.path.join(path, "temperature.pt"), load_optimizer=load_optimizer)

        # The run-start transition counter belongs to the scientific schedule, even when optimizer loading is off.
        physical_schedule = self._cfg.cost_weight_ramp_start_steps is not None or self._cfg.cost_only_through_env_steps > 0
        if load_optimizer or physical_schedule or self.success_cost_schedule is not None:
            agent_state_path = os.path.join(path, "agent_state.pt")
            assert os.path.exists(agent_state_path)
            agent_state = torch.load(agent_state_path, map_location=self._device)
            if load_optimizer:
                self._update_step = agent_state["update_step"]
                self._grad_scaler.load_state_dict(agent_state["grad_scaler_state_dict"])
            if self._gate_on:
                self._reward_mean = agent_state.get("reward_mean")
                self._gate_max = float(agent_state.get("gate_max", 0.0))
            # A declared physical schedule must never silently restart from zero on a checkpoint lacking its count.
            self._env_steps = int(agent_state["env_steps"] if physical_schedule
                                  else agent_state.get("env_steps", 0))
            self._ramp_start = agent_state.get("ramp_start")
            if self.success_cost_schedule is not None:
                self.success_cost_schedule.load_state_dict(agent_state["success_cost_schedule"])

        if self._cfg.load_reward_normalizer:
            assert self.reward_normalizer is not None
            self.reward_normalizer.load(os.path.join(path, "reward_normalizer.pt"))

        print(f"\033[32m[FlashSAC]\033[0m Successfully loaded checkpoint from {path}.")

    def load_replay_buffer(self, path: str) -> None:
        self._replay_buffer.load(os.path.join(path, "replay_buffer.pt"))
        print(f"\033[32m[FlashSAC]\033[0m Successfully loaded replay buffer from {path}.")

    def get_metrics(self) -> dict[str, Any]:
        return {}

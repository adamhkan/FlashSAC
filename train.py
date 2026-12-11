import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"
os.environ["JAX_DEFAULT_MATMUL_PRECISION"] = "highest"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"

import argparse
import random
import sys
from datetime import datetime
from typing import Optional

import hydra
import numpy as np
import torch
import tqdm
from omegaconf import OmegaConf

from flash_rl.agents import create_agent
from flash_rl.common import create_logger
from flash_rl.envs import create_envs
from flash_rl.evaluation import evaluate, record_video
from flash_rl.types import Tensor


def _eval_metrics(eval_info: dict, step: int, cfg) -> dict:
    """Keep the native fields and label the actual evaluation clock and policy."""
    data = {f"eval/{key}": value for key, value in eval_info.items()}
    complete = eval_info.get("attempts", 0) > 0 and eval_info.get("errors") == 0
    data.update({"eval/checkpoint_update": step, "eval/checkpoint_unit": "physical_control",
                 "eval/physical_controls": step, "eval/completed": int(complete),
                 "eval/pipeline": "flashsac", "eval/protocol": "native_development", "eval/best_of_n": 1,
                 "eval/sampler": "deterministic" if cfg.agent.agent_type == "flashSAC" else "native_eval_action"})
    if complete:
        data["eval/success_rate"] = eval_info["avg_success_once"]
    return data


def _report_evaluation(logger, eval_info, step, cfg):
    data = _eval_metrics(eval_info, step, cfg)
    if hasattr(logger, "log_evaluation"):
        logger.log_evaluation(data, step)
    else:
        logger.update_metric(**{key: value for key, value in data.items() if isinstance(value, (int, float))})


def _rng_state() -> dict:
    state = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _save_resume(resume_dir: str, agent, train_env, interaction_step: int, extra_state=None) -> None:
    """Atomic resume snapshot: agent (networks, optimizers, schedulers, reward normaliser, update step), replay buffer,
    interaction step, RNG states and the env's cross-episode state (body fatigue). Written to <dir>.tmp, then swapped."""
    import shutil

    tmp, old = resume_dir + ".tmp", resume_dir + ".old"
    shutil.rmtree(tmp, ignore_errors=True)
    agent.save(tmp)
    agent.save_replay_buffer(tmp)
    env_state = train_env.get_state() if hasattr(train_env, "get_state") else None
    torch.save({"interaction_step": interaction_step, "rng": _rng_state(), "env_state": env_state, "extra_state": extra_state}, os.path.join(tmp, "meta.pt"))
    if os.path.isdir(resume_dir):
        shutil.rmtree(old, ignore_errors=True)
        os.replace(resume_dir, old)
    os.replace(tmp, resume_dir)
    shutil.rmtree(old, ignore_errors=True)


def _load_resume(resume_dir: str, agent, train_env, extra_state: Optional[dict] = None) -> int:
    meta = torch.load(os.path.join(resume_dir, "meta.pt"), weights_only=False)
    agent.load(resume_dir)
    agent.load_replay_buffer(resume_dir)
    # Network.load restores Adam and its scheduler together when load_optimizer is true.
    # Leave both fresh when that setting is false.
    if extra_state is not None:
        extra_state.update(meta.get("extra_state") or {})
    rng = meta["rng"]
    random.setstate(rng["python"]); np.random.set_state(rng["numpy"]); torch.set_rng_state(rng["torch"])
    if "cuda" in rng and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng["cuda"])
    if meta.get("env_state") is not None and hasattr(train_env, "set_state"):
        train_env.set_state(meta["env_state"])
    return int(meta["interaction_step"])


def _save_selected(path, agent, env, cfg, interaction_step, elapsed):
    """Immutable evaluation export, without the replay buffer; full recovery stays in resume/."""
    import json
    from dataclasses import asdict
    from pathlib import Path
    dest = Path(path)
    if dest.exists():
        raise FileExistsError(f"retained checkpoint already exists: {dest}")
    dest.mkdir(parents=True)
    agent.save(str(dest))
    pxp = json.loads(Path(cfg.env.pxp_config).read_text())
    (dest / "pxp_config.json").write_text(json.dumps(pxp, indent=2))
    (dest / "agent_config.json").write_text(json.dumps(asdict(agent._cfg), indent=2))
    (dest / "trainer_config.yaml").write_text(OmegaConf.to_yaml(cfg))
    meta = dict(physical_transitions=interaction_step * cfg.num_train_envs,
                vector_interactions=interaction_step, learner_updates=agent._update_step,
                elapsed_seconds=elapsed, phase=("staged_online" if pxp.get("suite", {}).get("recipe") == "learn_task_then_fatigue_v1" else "scratch_online"), source=pxp.get("code"),
                environment_recovery="cross_episode_only; fresh physical reset on resume",
                monitor=((pxp.get("suite") or {}).get("monitor") or {}).get("namespace"),
                categorical=json.loads((dest / "categorical.json").read_text()))
    schedule = getattr(agent, "success_cost_schedule", None)
    if schedule is not None:
        meta["success_cost_schedule"] = schedule.state_dict()
    (dest / "checkpoint.json").write_text(json.dumps(meta, indent=2))
    torch.save(dict(rng=_rng_state(), env_state=env.get_state()), dest / "history_state.pt")
    (dest / "COMPLETE").write_text("selected export complete\n")


def run(args: argparse.Namespace) -> None:
    ###############################
    # configs
    ###############################

    config_path = args.config_path
    config_name = args.config_name
    overrides = args.overrides

    # eval resolver
    OmegaConf.register_new_resolver("eval", lambda s: eval(s))

    # initialize config
    hydra.initialize(version_base=None, config_path=config_path)
    cfg = hydra.compose(config_name=config_name, overrides=overrides)
    OmegaConf.resolve(cfg)

    ###############################
    # seeding / configuration
    ###############################

    # Set random seed
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    #############################
    # envs
    #############################
    train_env, eval_env, record_env = create_envs(**cfg.env)

    observation_space = train_env.observation_space
    action_space = train_env.action_space

    #############################
    # agent
    #############################

    # Since the network architecture is typically tied to the learning algorithm,
    #   we opted not to fully modularize the network for the sake of readability.
    # Therefore, for each algorithm, the network is implemented within its respective directory.

    initial_observations, env_info = train_env.reset()
    agent = create_agent(
        observation_space=observation_space,
        action_space=action_space,
        env_info=env_info,
        cfg=cfg.agent,
    )

    #############################
    # train
    #############################

    logger = create_logger(cfg)
    success_schedule = getattr(agent, "success_cost_schedule", None)
    import time
    training_started = time.monotonic()

    # load model if given
    script_dir = os.path.dirname(os.path.abspath(sys.argv[0]))
    save_path_resolved = cfg.save_path.replace("TIMESTAMP", datetime.now().strftime("%m%d-%H%M%S"))
    save_path_base = save_path_resolved if os.path.isabs(save_path_resolved) else script_dir + "/" + save_path_resolved
    if hasattr(logger, "record_run"):
        logger.record_run(save_path_base)
    if cfg.agent_load_path is not None:
        load_path = os.path.join(script_dir, cfg.agent_load_path)
        agent.load(load_path)
    if cfg.buffer_load_path is not None:
        load_path = os.path.join(script_dir, cfg.buffer_load_path)
        agent.load_replay_buffer(load_path)

    # resume (physical-exploration patch 3): continue from the last snapshot in cfg.resume_dir, if any
    start_step = 1
    resume_state = {}
    resume_dir = cfg.get("resume_dir")
    if success_schedule is not None and resume_dir is not None and not os.path.exists(resume_dir):
        # The previous complete state can survive a stop between the two atomic directory renames.
        previous = resume_dir + ".old"
        if os.path.isfile(os.path.join(previous, "meta.pt")):
            os.replace(previous, resume_dir)
    resumed = resume_dir is not None and os.path.isfile(os.path.join(resume_dir, "meta.pt"))
    if resumed:
        start_step = _load_resume(resume_dir, agent, train_env, extra_state=resume_state) + 1
        print(f"Resumed from interaction step {start_step - 1}", flush=True)
    else:
        # initial evaluation
        eval_info = evaluate(agent, eval_env, cfg.num_eval_episodes, cfg.env.env_type)
        video_info = record_video(agent, record_env, cfg.num_record_episodes, cfg.env.env_type)
        _report_evaluation(logger, eval_info, 0, cfg)
        logger.update_metric(**video_info)
        logger.log_metric(step=0)
        logger.reset()

    # start training
    if cfg.get("pxp_suite") and not resumed:
        observations, env_infos = initial_observations, env_info
    else:
        observations, env_infos = train_env.reset()
    actions: Optional[Tensor] = None
    transition: Optional[dict[str, Tensor]] = {"next_observation": observations} if resumed else None
    update_counter = float(resume_state.get("update_credit", 0.0))
    update_info = {}
    env_step = (start_step - 1) * cfg.num_train_envs  # a leg resumed at the last step only runs the final evaluation

    for interaction_step in tqdm.tqdm(range(start_step, int(cfg.num_interaction_steps + 1)), smoothing=0.1, mininterval=0.5):
        # using env steps simplifies the comparison with the performance reported in the paper.
        env_step = interaction_step * cfg.num_train_envs

        # collect data. use random actions until agent.can_start_training()
        if agent.can_start_training() and transition is not None:
            actions = agent.sample_actions(interaction_step, prev_transition=transition, training=True)
        else:
            actions = train_env.action_space.sample()

        assert actions is not None
        actions = np.array(actions)
        next_observations, rewards, terminateds, truncateds, env_infos = train_env.step(actions)
        next_buffer_observations = next_observations.copy()
        for env_idx in range(cfg.num_train_envs):
            if terminateds[env_idx] or truncateds[env_idx]:
                next_buffer_observations[env_idx] = env_infos["final_obs"][env_idx]

        if cfg.get("pxp_suite"):
            for key in ("suite_raw_costs", "suite_normalized_costs"):
                if key in env_infos:
                    labels = ("ema", "mf", "torque", "jerk") if key == "suite_raw_costs" else ("ema", "mf", "torque_jerk")
                    for column, label in enumerate(labels):
                        values = np.asarray(env_infos[key])[:, column]
                        logger.update_metric(**{f"cost/{key}/{label}_mean": float(values.mean()),
                                                f"cost/{key}/{label}_max": float(values.max())})
        if "fixture_subgoals_ever" in env_infos:
            finished = terminateds | truncateds
            for column, label in enumerate(("placement", "fixture")):
                for reached in env_infos["fixture_subgoals_ever"][finished, column]:
                    logger.update_metric(**{f"training/episode_{label}_ever": float(reached)})
        if "episode_info" in env_infos:
            logger.update_metric(**env_infos["episode_info"])

        transition = {
            "observation": observations,
            "action": actions,
            "reward": rewards,
            "terminated": terminateds,
            "truncated": truncateds,
            "next_observation": next_buffer_observations,
        }
        if "heads" in env_infos:   # pxp.critic head signals (env type pxp)
            transition["heads"] = env_infos["heads"]
        agent.process_transition(transition)
        if success_schedule is not None:
            success_schedule.record_completions(terminateds, truncateds, env_infos, env_step)
        transition["next_observation"] = next_observations
        observations = next_observations

        if agent.can_start_training():
            # update network
            # updates_per_interaction_step can be below 1.0
            update_counter += cfg.updates_per_interaction_step
            while update_counter >= 1:
                update_info = agent.update()
                logger.update_metric(**update_info)
                update_counter -= 1

            # evaluation
            if cfg.evaluation_per_interaction_step and interaction_step % cfg.evaluation_per_interaction_step == 0:
                eval_info = evaluate(agent, eval_env, cfg.num_eval_episodes, cfg.env.env_type)
                _report_evaluation(logger, eval_info, env_step, cfg)

            # metrics
            if cfg.metrics_per_interaction_step and interaction_step % cfg.metrics_per_interaction_step == 0:
                metrics_info = agent.get_metrics()
                logger.update_metric(**metrics_info)

            # video recording
            if cfg.recording_per_interaction_step and interaction_step % cfg.recording_per_interaction_step == 0:
                video_info = record_video(agent, record_env, cfg.num_record_episodes, cfg.env.env_type)
                logger.update_metric(**video_info)

            # logging
            if cfg.logging_per_interaction_step and interaction_step % cfg.logging_per_interaction_step == 0:
                if cfg.get("pxp_suite"):
                    logger.update_metric(**{"training/physical_transitions": int(env_step),
                         "training/vector_interactions": int(interaction_step), "training/learner_updates": int(agent._update_step),
                         "training/wall_seconds": time.monotonic()-training_started})
                if success_schedule is not None:
                    logger.update_metric(**success_schedule.metrics())
                logger.log_metric(step=env_step)
                logger.reset()

            # checkpointing
            if (
                cfg.save_checkpoint_per_interaction_step
                and interaction_step % cfg.save_checkpoint_per_interaction_step == 0
            ):
                save_path = os.path.join(save_path_base, f"step{interaction_step}")
                agent.save(save_path)

            # save buffer
            if cfg.save_buffer_per_interaction_step and interaction_step % cfg.save_buffer_per_interaction_step == 0:
                save_path = os.path.join(save_path_base, f"step{interaction_step}")
                agent.save_replay_buffer(save_path)

        if cfg.get("pxp_suite") and env_step in cfg.get("retained_transitions", []):
            selected_path = os.path.join(save_path_base, f"transitions_{env_step}")
            if resumed and os.path.isfile(os.path.join(selected_path, "COMPLETE")):
                print(f"Preserving immutable selected checkpoint from preceding leg: {selected_path}",flush=True)
            else:
                _save_selected(selected_path, agent, train_env, cfg,
                               interaction_step, time.monotonic()-training_started)
        # resume snapshot (patch 3), also before training starts so a preempted warm-up is not repeated
        if resume_dir is not None and cfg.get("resume_every") and interaction_step % cfg.resume_every == 0:
            _save_resume(resume_dir, agent, train_env, interaction_step,
                         extra_state={"update_credit": update_counter})

    # final evaluation
    eval_info = evaluate(agent, eval_env, cfg.num_eval_episodes, cfg.env.env_type)
    video_info = record_video(agent, record_env, cfg.num_record_episodes, cfg.env.env_type)
    _report_evaluation(logger, eval_info, env_step, cfg)
    logger.update_metric(**video_info)
    if cfg.get("pxp_suite"):
        logger.update_metric(**{"training/physical_transitions": int(env_step),
            "training/vector_interactions": int(env_step//cfg.num_train_envs), "training/learner_updates": int(agent._update_step),
            "training/wall_seconds": time.monotonic()-training_started})
    if success_schedule is not None:
        logger.update_metric(**success_schedule.metrics())
    logger.log_metric(step=env_step)
    logger.reset()

    train_env.close()
    eval_env.close()
    if record_env is not eval_env:
        record_env.close()
    if hasattr(logger, "finish"):
        logger.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--config_path", type=str, default="./configs")
    parser.add_argument("--config_name", type=str, default="flashSAC_base")
    parser.add_argument("--overrides", action="append", default=[])
    args = parser.parse_args()
    run(args)

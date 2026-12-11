from pathlib import Path

import gymnasium as gym
import hydra
import numpy as np
import torch

from flash_rl.agents import create_agent


def test_seeded_evaluation_uses_the_training_agents_wrapped_actor():
    configs = Path(__file__).resolve().parents[1] / "configs"
    with hydra.initialize_config_dir(config_dir=str(configs), version_base=None):
        cfg = hydra.compose(config_name="flashSAC_base", overrides=[
            "agent.device_type=cpu",
            "agent.buffer_device_type=cpu",
            "agent.use_compile=false",
            "agent.use_amp=false",
            "agent.buffer_max_length=32",
            "agent.buffer_min_length=8",
            "agent.sample_batch_size=8",
            "agent.asymmetric_observation=true",
            "agent.learning_rate_warmup_step=0",
            "agent.learning_rate_decay_step=10",
            "agent.critic_min_v=-5.0",
            "agent.critic_max_v=5.0",
        ])
    obs = gym.spaces.Box(-1, 1, (2, 6), np.float32)
    actions = gym.spaces.Box(-1, 1, (2, 3), np.float32)
    agent = create_agent(obs, actions, {"actor_observation_size": (4,)}, cfg.agent)
    state = torch.linspace(-1, 1, 12).reshape(2, 6)

    def generator():
        return torch.Generator(device="cpu").manual_seed(8123)

    with torch.no_grad():
        mean, std = agent._actor.network.get_mean_and_std(state[:, :4], training=False)
        expected = torch.tanh(mean + std * torch.randn(mean.shape, generator=generator()))
    rng = torch.get_rng_state()
    sampled = agent.sample_evaluation_actions(state, generator=generator())
    np.testing.assert_array_equal(sampled, expected.numpy())
    np.testing.assert_array_equal(sampled, agent.sample_evaluation_actions(state, generator=generator()))
    assert torch.equal(torch.get_rng_state(), rng)

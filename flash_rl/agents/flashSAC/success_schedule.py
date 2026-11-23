"""Actor cost weight from recent completed training episodes."""

from collections import deque
from math import isfinite

import numpy as np


class SuccessCostSchedule:
    def __init__(self, window_episodes: int, maximum_weight: float):
        if window_episodes <= 0 or not isfinite(maximum_weight) or maximum_weight <= 0:
            raise ValueError("success schedule requires a positive episode window and cost weight")
        self.window_episodes = window_episodes
        self.maximum_weight = maximum_weight
        self.outcomes: deque[bool] = deque(maxlen=window_episodes)
        self.completed_episodes = 0
        self.first_success = None
        self.first_actor_coefficients = {"0.05": None, "0.25": None}

    @property
    def success_fraction(self) -> float:
        return sum(self.outcomes) / self.window_episodes

    @property
    def coefficient(self) -> float:
        return self.maximum_weight * self.success_fraction

    def record_completions(self, terminated, truncated, info, physical_transitions: int) -> None:
        finished = np.flatnonzero(np.logical_or(terminated, truncated))
        if not finished.size:
            return
        native_success = np.asarray(info["final_info"]["success"])[finished]
        if not np.isin(native_success, [0, 1]).all():
            raise ValueError("native completed training outcomes must be binary")
        for world, outcome in zip(finished, native_success):
            success = bool(outcome)
            self.outcomes.append(success)
            self.completed_episodes += 1
            if success and self.first_success is None:
                self.first_success = {
                    "physical_transitions": physical_transitions,
                    "world_index": int(world),
                    "completed_episode": self.completed_episodes,
                }

    def record_actor_update(self, physical_transitions: int, learner_update: int) -> None:
        for threshold, first in self.first_actor_coefficients.items():
            if first is None and self.coefficient >= float(threshold):
                self.first_actor_coefficients[threshold] = {
                    "physical_transitions": physical_transitions,
                    "learner_update": learner_update,
                    "coefficient": self.coefficient,
                }

    def metrics(self) -> dict:
        metrics = {
            "cost_curriculum/completed_training_episodes": self.completed_episodes,
            "cost_curriculum/success_fraction": self.success_fraction,
            "cost_curriculum/current_coefficient": self.coefficient,
        }
        if self.first_success is not None:
            metrics["cost_curriculum/first_success_transitions"] = self.first_success["physical_transitions"]
        for threshold, first in self.first_actor_coefficients.items():
            if first is not None:
                metrics[f"cost_curriculum/first_coefficient_{threshold}_transitions"] = first["physical_transitions"]
        return metrics

    def state_dict(self) -> dict:
        return {
            "window_episodes": self.window_episodes,
            "maximum_weight": self.maximum_weight,
            "outcomes": list(self.outcomes),
            "completed_episodes": self.completed_episodes,
            "first_success": self.first_success,
            "first_actor_coefficients": dict(self.first_actor_coefficients),
        }

    def load_state_dict(self, state: dict) -> None:
        if (state["window_episodes"], state["maximum_weight"]) != (self.window_episodes, self.maximum_weight):
            raise ValueError("checkpoint success schedule differs from configured window or weight")
        self.completed_episodes = state["completed_episodes"]
        self.outcomes = deque(state["outcomes"], maxlen=self.window_episodes)
        self.first_success = state["first_success"]
        self.first_actor_coefficients = dict(state["first_actor_coefficients"])

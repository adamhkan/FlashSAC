"""Framework-free regression checks for native recovery control flow."""
import ast
import copy
import os
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Optional
import unittest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ast.parse((ROOT / "train.py").read_text())


def source_function(name, namespace):
    node = next(n for n in SOURCE.body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(ROOT / "train.py"), "exec"), namespace)
    return namespace[name]


class Scheduler:
    def __init__(self):
        self.epoch = 0
        self.loads = 0

    def load_state_dict(self, state):
        self.epoch = state["last_epoch"]
        self.loads += 1


class ResumeControls(unittest.TestCase):
    def recover(self, load_optimizer=True, saved_extra=None):
        meta = {"interaction_step": 17, "rng": {"python": 1, "numpy": 2, "torch": 3}}
        if saved_extra is not None:
            meta["extra_state"] = saved_extra
        ckpt = {"network_state_dict": {}, "optimizer_state_dict": {"moment": 11},
                "scheduler_state_dict": {"last_epoch": 41}, "update_step": 42}
        torch = NS(load=lambda path, **kw: copy.deepcopy(meta if str(path).endswith("meta.pt") else ckpt),
                   set_rng_state=lambda state: None, cuda=NS(is_available=lambda: False))
        # Execute the real Network.load method too: optimizer/scheduler selection belongs there.
        network_path = ROOT / "flash_rl/agents/utils/network.py"
        network_tree = ast.parse(network_path.read_text())
        cls = next(n for n in network_tree.body if isinstance(n, ast.ClassDef) and n.name == "Network")
        load_node = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "load")
        net_ns = {"torch": torch, "Optional": Optional}
        exec(compile(ast.Module(body=[load_node], type_ignores=[]), str(network_path), "exec"), net_ns)
        nets = []
        for _ in range(3):
            net = NS(network=NS(parameters=lambda: iter([NS(device="cpu")]), load_state_dict=lambda state: None),
                     scheduler=Scheduler(), optimizer=NS(load_state_dict=lambda state: None), update_step=0)
            nets.append(net)
        def load(path):
            for index, net in enumerate(nets):
                net_ns["load"](net, os.path.join(path, str(index) + ".pt"), load_optimizer=load_optimizer)
        agent = NS(load=load, load_replay_buffer=lambda path: None,
                   _actor=nets[0], _critic=nets[1], _temperature=nets[2])
        namespace = {"os": os, "Optional": Optional, "torch": torch,
                     "random": NS(setstate=lambda state: None),
                     "np": NS(random=NS(set_state=lambda state: None))}
        extra = {}
        step = source_function("_load_resume", namespace)("unused", agent, NS(), extra_state=extra)
        return step, extra, nets, namespace, agent

    def test_fresh_optimizers_keep_fresh_schedulers(self):
        step, _, nets, _, _ = self.recover(load_optimizer=False)
        self.assertEqual(step, 17)
        self.assertEqual([(n.update_step, n.scheduler.epoch, n.scheduler.loads) for n in nets], [(0, 0, 0)] * 3)

    def test_full_recovery_restores_each_scheduler_once(self):
        _, _, nets, namespace, agent = self.recover()
        self.assertEqual([(n.update_step, n.scheduler.epoch, n.scheduler.loads) for n in nets], [(42, 41, 1)] * 3)
        # Existing callers still receive an int without requesting extra state.
        self.assertEqual(namespace["_load_resume"]("unused", agent, NS()), 17)

    def test_legacy_resume_has_zero_fractional_credit(self):
        for saved_extra in (None, {}, {"actor_updates": 5}):
            with self.subTest(saved_extra=saved_extra):
                _, state, _, _, _ = self.recover(saved_extra=saved_extra)
                self.assertEqual(state.get("update_credit", 0.0), 0.0)

    def test_fractional_credit_continues_across_native_save_and_resume(self):
        run = next(n for n in SOURCE.body if isinstance(n, ast.FunctionDef) and n.name == "run")
        reset = next(n for n in ast.walk(run) if isinstance(n, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "update_counter" for t in n.targets))
        credit = next(n for n in ast.walk(run) if isinstance(n, ast.AugAssign)
                      and isinstance(n.target, ast.Name) and n.target.id == "update_counter")
        loop = next(n for n in ast.walk(run) if isinstance(n, ast.While) and any(
            isinstance(k, ast.Name) and k.id == "update_counter" for k in ast.walk(n.test)))
        save = next(n for n in ast.walk(run) if isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Name) and n.func.id == "_save_resume")
        block = compile(ast.Module(body=[credit, loop], type_ignores=[]), "native-credit", "exec")
        reset_code = compile(ast.Module(body=[reset], type_ignores=[]), "native-credit-reset", "exec")
        for ratio in (.5, 1., 1.5):
            with self.subTest(ratio=ratio):
                calls = []
                saved = {}
                def update():
                    calls.append(1)
                    return {}
                def save_resume(*args, **kwargs):
                    saved.update(kwargs.get("extra_state") or {})
                namespace = {"resume_state": {}, "cfg": NS(updates_per_interaction_step=ratio),
                             "agent": NS(update=update), "logger": NS(update_metric=lambda **kw: None),
                             "_save_resume": save_resume, "resume_dir": "unused", "train_env": NS(), "interaction_step": 17}
                exec(reset_code, namespace)
                exec(block, namespace)
                exec(compile(ast.Expression(body=save), "native-save-call", "eval"), namespace)
                # Compare the NEXT interaction after save, including native initialization on recovery.
                calls.clear()
                exec(block, namespace)
                expected = len(calls)
                _, state, _, _, _ = self.recover(saved_extra=saved)
                namespace["resume_state"] = state
                exec(reset_code, namespace)
                calls.clear()
                exec(block, namespace)
                self.assertEqual(len(calls), expected)
                self.assertEqual(namespace["update_counter"], 0.)


if __name__ == "__main__":
    unittest.main()

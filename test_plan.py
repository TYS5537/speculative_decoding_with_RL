"""Offline validation. No Ray imports or accelerator runtime needed."""
import json
import os
import runpy
import subprocess
import sys
import unittest
from types import SimpleNamespace

import pyarrow.parquet as pq
import yaml

from prepare import DATA, ROOT, sha256
from run import SPECO, VERL, check_inputs, inputs, recipe


class PlanTest(unittest.TestCase):
    def test_official_hydra_entrypoint(self):
        for profile, backend, devices, steps in [
            ("smoke", "cuda", 2, 3), ("smoke", "npu", 8, 3), ("paper8b", "npu", 16, 200)
        ]:
            paper = profile == "paper8b"
            args = SimpleNamespace(profile=profile, backend=backend, devices=devices, steps=steps, save_freq=-1)
            paths = inputs(paper)
            if not paper or paths["TRAIN_FILE"].is_file():
                check_inputs(paths, paper, True, False)
            for mode in ["ar", "frozen", "online"] + (["adaptive"] if paper else []):
                with self.subTest(profile=profile, backend=backend, mode=mode):
                    out = ROOT / "example output" / mode
                    cmd = [sys.executable, "-m", "verl_speco.main", "--cfg", "job",
                           f'hydra.searchpath=["file://{(VERL / "verl/trainer/config").as_posix()}"]',
                           *recipe(args, mode, paths, out)]
                    env = dict(os.environ, PYTHONPATH=str(SPECO), PYTHONIOENCODING="utf-8")
                    cfg = yaml.safe_load(subprocess.check_output(cmd, env=env, cwd=ROOT, encoding="utf-8"))
                    rollout = cfg["actor_rollout_ref"]["rollout"]
                    draft = rollout["drafter"]
                    self.assertEqual(cfg["algorithm"]["adv_estimator"], "grpo")
                    self.assertEqual(cfg["trainer"]["device"], backend)
                    self.assertEqual(cfg["trainer"]["total_training_steps"], steps)
                    self.assertEqual(cfg["trainer"]["n_gpus_per_node"], devices)
                    self.assertEqual(cfg["trainer"]["logger"], ["console", "file"])
                    self.assertEqual(rollout["n"], 5 if paper else 2)
                    self.assertEqual(draft["enable"], mode != "ar")
                    self.assertEqual(draft["enable_drafter_training"], mode in ("online", "adaptive"))
                    self.assertEqual(draft["training"]["drafter_convergence_freeze"]["enabled"], mode == "adaptive")
                    self.assertEqual(draft["training"]["dspark_confidence_loss_alpha"], 0)
                    self.assertEqual(draft["rollout"]["spec_verify_tokens"], 7)
                    self.assertNotIn("/path/to/", str(cfg["data"]))
                    self.assertEqual(cfg["data"]["train_files"], paths["TRAIN_FILE"].as_posix())
                    self.assertEqual(cfg["trainer"]["default_local_dir"], (out / "checkpoints").as_posix())

    def test_rewards(self):
        score = runpy.run_path(str(VERL / "verl/utils/reward_score/math_dapo.py"))["compute_score"]
        report = json.loads((DATA / "smoke.json").read_text(encoding="utf-8"))
        for name, count in [("dapo-math-17k", 64), ("aime-2024", 30)]:
            path = DATA / (name + ".smoke.parquet")
            self.assertEqual(sha256(path), report[name]["sha256"])
            rows = pq.read_table(path).to_pylist()
            self.assertEqual(len(rows), count)
            self.assertEqual(len({str(row["prompt"]) for row in rows}), count)
            for row in rows:
                self.assertEqual(row["data_source"], "math_dapo")
                truth = row["reward_model"]["ground_truth"]
                self.assertEqual(score(f"Answer: {truth}", truth)["score"], 1.0)
                self.assertEqual(score("Answer: incorrect", truth)["score"], -1.0)


if __name__ == "__main__":
    unittest.main()

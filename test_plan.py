"""Offline validation. No Ray cluster or accelerator runtime needed."""
from contextlib import redirect_stdout
from io import StringIO
import json
import os
import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pyarrow.parquet as pq
import yaml

import run
from check_binding import check_binding, validate_bindings
from dspark_checkpoint import check_draft_shapes, resolve_draft, write_runtime_view
from prepare import ASSETS, DATA, EPOCH_FILE, ROOT, TRAIN_BATCH_4B, sha256
from run import SPECO, VERL, check_inputs, compose, inputs, recipe


class DraftTest(unittest.TestCase):
    def setUp(self):
        self.target = json.loads((ASSETS / "Qwen3-4B/config.json").read_text())
        self.native = json.loads((ASSETS / "dspark_qwen3_4b_block7/config.json").read_text())
        layer = self.native.copy()
        self.source = {k: layer.pop(k) for k in ("block_size", "mask_token_id", "markov_rank",
                       "markov_head_type", "enable_confidence_head", "confidence_head_with_markov")}
        for key in ("architectures", "target_layer_ids", "num_target_layers"):
            del layer[key]
        self.source.update(architectures=["DSparkDraftModel"], speculators_model_type="dspark",
                           speculators_config={"algorithm": "dspark"}, transformer_layer_config=layer,
                           sample_from_anchor=True, draft_vocab_size=self.target["vocab_size"],
                           aux_hidden_state_layer_ids=[1, 9, 17, 25, 33])

    def test_native_layer_ids_unchanged(self):
        draft = resolve_draft(self.native, self.target)
        self.assertFalse(draft.from_speculators)
        self.assertEqual(draft.config["target_layer_ids"], [1, 9, 17, 25, 33])
        self.assertEqual((draft.block_size, draft.verify_tokens), (7, 7))

    def test_speculators_mrv2(self):
        from omegaconf import OmegaConf
        from verl_speco.integration.vllm_runtime import build_vllm_speculative_config_from_drafter
        args = SimpleNamespace(profile="smoke", backend="npu", devices=8, steps=3, save_freq=-1)
        for size, requested, expected in [(5, None, 5), (7, None, 7), (15, None, 15), (15, 7, 7)]:
            with self.subTest(size=size, verify=requested), tempfile.TemporaryDirectory() as tmp:
                source = Path(tmp)
                config = source / "config.json"
                config.write_text(json.dumps(dict(self.source, block_size=size)))
                weights = source / "model.safetensors"
                weights.write_bytes(b"fixture for file linking only")
                before = sha256(config), sha256(weights)
                paths = dict(inputs(False), MODEL_PATH=ASSETS / "Qwen3-4B", DRAFTER_PATH=source)
                draft = check_inputs(paths, False, True, False, requested)
                self.assertEqual((draft.block_size, draft.verify_tokens), (size, expected))
                view = source / "view"
                write_runtime_view(source, view, draft)
                self.assertTrue(weights.samefile(view / weights.name))
                cfg = json.loads((view / "config.json").read_text())
                self.assertNotIn("speculators_config", cfg)
                self.assertEqual(cfg["architectures"], ["Qwen3DSparkModel"])
                self.assertEqual(cfg["target_layer_ids"], [0, 8, 16, 24, 32])
                self.assertEqual(cfg["eagle_aux_hidden_state_layer_ids"], [1, 9, 17, 25, 33])
                self.assertEqual(cfg["rope_parameters"], self.native["rope_parameters"])
                self.assertEqual((sha256(config), sha256(weights)), before)
                paths["DRAFTER_PATH"] = view
                for mode in ("frozen", "online"):
                    cfg = compose(recipe(args, mode, paths, source / mode, draft), mode)
                    drafter = cfg.actor_rollout_ref.rollout.drafter
                    self.assertEqual(drafter.training.dspark_block_size, size)
                    self.assertEqual(drafter.rollout.spec_verify_tokens, expected)
                    with patch.dict(os.environ, VLLM_USE_V2_MODEL_RUNNER="1", VLLM_USE_V1="1"):
                        spec = build_vllm_speculative_config_from_drafter(OmegaConf.to_container(drafter))
                    self.assertEqual((spec["method"], spec["num_speculative_tokens"]), ("dspark", expected))

    def test_native_rollout_follows_block_size(self):
        config = dict(self.native, block_size=15)
        self.assertEqual(resolve_draft(config, self.target).verify_tokens, 15)
        self.assertEqual(resolve_draft(config, self.target, 7).verify_tokens, 7)
        self.assertEqual(config["block_size"], 15)

    def test_incompatible_draft(self):
        for field, value in [("markov_rank", 32), ("draft_vocab_size", 32000), ("sample_from_anchor", False),
                             ("aux_hidden_state_layer_ids", [0, 8, 16, 24, 32]), ("block_size", 0)]:
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                resolve_draft(dict(self.source, **{field: value}), self.target)
        with self.assertRaisesRegex(ValueError, "block_size=5"):
            resolve_draft(dict(self.source, block_size=5), self.target, 7)
        with self.assertRaisesRegex(ValueError, "fc.weight"):
            check_draft_shapes(self.native, {"fc.weight": (2560, 4096)})


class PlanTest(unittest.TestCase):
    def test_npu_rollout_without_legacy_fused_moe(self):
        relative = "verl/utils/vllm/npu_vllm_patch.py"
        original = sha256(VERL / relative)
        pythonpath = os.getenv("PYTHONPATH")
        moe = SimpleNamespace(FusedMoEFactory=object())
        rotary = type("ApplyRotaryEmb", (), {})
        modules = {
            "verl.utils.device": SimpleNamespace(is_torch_npu_available=lambda check_device: True),
            "vllm.model_executor.layers.fused_moe": moe,
            "vllm.model_executor.layers.rotary_embedding.common": SimpleNamespace(ApplyRotaryEmb=rotary),
        }
        with run.npu_ar_runtime(True), patch.dict(sys.modules, modules):
            temp = Path(sys.path[0])
            self.assertEqual(str(temp), os.environ["PYTHONPATH"].split(os.pathsep)[0])
            with self.assertRaisesRegex(ImportError, "FusedMoE"):
                runpy.run_path(str(VERL / relative))["apply_npu_vllm_patches"]()
            apply = runpy.run_path(str(temp / relative))["apply_npu_vllm_patches"]
            apply()
            self.assertFalse(hasattr(moe, "FusedMoE"))
            self.assertIsNone(rotary().apply_rotary_emb_flash_attn)
            moe.FusedMoE = type("Legacy", (), {"weight_loader": lambda self: None})
            apply()
            self.assertTrue(moe.FusedMoE.weight_loader._verl_npu_weight_loader_patched)
        self.assertEqual(sha256(VERL / relative), original)
        self.assertFalse(temp.exists())
        self.assertEqual(os.getenv("PYTHONPATH"), pythonpath)

    def test_npu_binding_probe(self):
        rows = [dict(ids=[str(i)], visible=str(i), preimport=False, count=1, logic=i, acl_ret=0)
                for i in range(8)]
        with redirect_stdout(StringIO()):
            validate_bindings(rows, 8)
            with self.assertRaisesRegex(RuntimeError, "logical ID"):
                validate_bindings([dict(row, preimport=True, logic=0) for row in rows], 8)
            with self.assertRaisesRegex(RuntimeError, "Multiple Ray actors"):
                validate_bindings([rows[0]] * 8, 8)
            with self.assertRaisesRegex(RuntimeError, "Cannot verify ACL"):
                validate_bindings([dict(rows[0], logic=None, acl_ret=None)], 1)

    def test_bad_acl_mapping_stops_before_tensor_allocation(self):
        ray = Mock()
        ray.is_initialized.return_value = False
        ray.cluster_resources.return_value = {"NPU": 8}
        ray.get.return_value = [dict(ids=[str(i)], visible=str(i), preimport=True,
                                     count=1, logic=0, acl_ret=0) for i in range(8)]
        with (
            patch.dict(sys.modules, ray=ray), patch.dict(os.environ, PYTHONPATH=str(ROOT)),
            redirect_stdout(StringIO()), self.assertRaisesRegex(RuntimeError, "logical ID"),
        ):
            check_binding(8)
        self.assertNotIn("worker_process_setup_hook", ray.init.call_args.kwargs["runtime_env"])
        actor = ray.remote.return_value.return_value.remote.return_value
        actor.test_tensor.remote.assert_not_called()
        ray.shutdown.assert_called_once_with()

    def test_check_binding_without_weights_or_data(self):
        with (
            patch.object(sys, "argv", ["run.py", "--action", "check-binding"]),
            patch.object(sys, "platform", "linux"), patch.dict(os.environ),
            patch("check_binding.check_binding") as probe, patch.object(run, "inputs") as inputs,
            patch.object(run, "runtime") as runtime, patch.object(run, "subprocess") as process,
        ):
            run.main()
            probe.assert_called_once_with(8)
            inputs.assert_not_called()
            runtime.assert_not_called()
            process.run.assert_not_called()

    def test_default_training_comparison(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(temp.name)
        output = Path.cwd() / "runs/compare_4b"
        draft = SimpleNamespace(block_size=7, verify_tokens=7, from_speculators=False)
        with (
            patch.object(sys, "argv", ["run.py"]), patch.dict(os.environ),
            patch.object(run, "ROOT", Path.cwd()), patch.object(run, "runtime", return_value={}),
            patch.object(run, "check_inputs", return_value=draft),
            patch.object(run, "summarize", return_value=""), patch.object(run, "subprocess") as process,
        ):
            os.environ.pop("TRAIN_FILE", None)
            run.main()
            self.assertEqual(process.run.call_count, 3)
            for mode, call in zip(("ar", "frozen", "online"), process.run.call_args_list):
                folder = output / mode
                first_path = Path(call.kwargs["env"]["PYTHONPATH"].split(os.pathsep)[0])
                self.assertEqual(first_path.name.startswith("speco-ar-"), mode == "ar")
                self.assertEqual(Path(call.kwargs["env"]["VERL_FILE_LOGGER_PATH"]), folder / "metrics.jsonl")
                meta = json.loads((folder / "run.json").read_text(encoding="utf-8"))
                self.assertEqual((meta["profile"], meta["backend"], meta["devices"], meta["steps"]),
                                 ("full4b", "npu", 8, 2175))
                self.assertIn("trainer.total_training_steps=2175", call.args[0])
                self.assertIn("trainer.total_epochs=1", call.args[0])
                self.assertIn("data.filter_overlong_prompts=False", call.args[0])
                self.assertIn("data.max_prompt_length=2048", call.args[0])
                self.assertIn("actor_rollout_ref.rollout.max_model_len=3072", call.args[0])
                self.assertEqual(Path(meta["paths"]["TRAIN_FILE"]), EPOCH_FILE)
            with self.assertRaisesRegex(SystemExit, "Refusing to overwrite"):
                run.main()
            self.assertEqual(process.run.call_count, 3)

    def test_full_epoch(self):
        table = pq.read_table(EPOCH_FILE)
        info = json.loads(table.schema.metadata[b"dapo_epoch"])
        prompts = [row[0]["content"] for row in table["prompt"].to_pylist()]
        self.assertEqual(info["source_rows"], 1791700)
        self.assertEqual(info["conflicting_answers"], 7)
        self.assertEqual(len(set(prompts)), 17398)
        self.assertEqual(len(prompts), run.epoch_steps(EPOCH_FILE) * TRAIN_BATCH_4B)
        self.assertEqual(prompts[17398:], prompts[:2])

    def test_shortened_comparison_preview(self):
        with (
            patch.object(sys, "argv", ["run.py", "--action", "plan", "--steps", "24"]),
            patch.dict(os.environ, TRAIN_FILE=str(EPOCH_FILE)), patch.object(run, "runtime") as runtime,
            patch.object(run, "compose", wraps=compose) as planning, patch.object(run, "subprocess") as process,
        ):
            run.main()
            self.assertEqual(planning.call_count, 3)
            for call in planning.call_args_list:
                self.assertIn("trainer.total_training_steps=24", call.args[0])
            runtime.assert_not_called()
            process.run.assert_not_called()

    def test_official_hydra_entrypoint(self):
        for profile, backend, devices, steps in [
            ("smoke", "cuda", 2, 3), ("smoke", "npu", 8, 3), ("full4b", "npu", 8, 2175),
            ("paper8b", "npu", 16, 200)
        ]:
            paper = profile == "paper8b"
            args = SimpleNamespace(profile=profile, backend=backend, devices=devices, steps=steps, save_freq=-1)
            paths = inputs(paper, full4b=profile == "full4b")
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
                    env = cfg["ray_kwargs"]["ray_init"]["runtime_env"]
                    self.assertNotIn("worker_process_setup_hook", env)
                    self.assertNotIn("__RAY_WORKER_PROCESS_SETUP_HOOK_ENV_VAR", env["env_vars"])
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

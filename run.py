"""Run the 8-NPU GRPO and DSpark comparison. Use --action plan to preview without training."""
import argparse
from contextlib import contextmanager
from datetime import datetime
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import shlex
import shutil
from string import Template
import subprocess
import sys
import tempfile

from dspark_checkpoint import check_draft_shapes, resolve_draft, write_runtime_view
from prepare import ROOT, ASSETS, DATA, EPOCH_FILE, REPOS, TRAIN_BATCH_4B, sha256
from report import summarize

SPECO = ROOT / "verl-SpeCo"
VERL = ROOT / "verl"
EXAMPLES = SPECO / "examples/dspark_mrv2"
DRAFT = "actor_rollout_ref.rollout.drafter."
TRAIN = DRAFT + "training."
sys.path[:0] = [str(SPECO), str(VERL)]


@contextmanager
def npu_ar_runtime(enabled):
    """Make the legacy MoE export optional without touching Ray worker startup."""
    if not enabled:
        yield
        return
    # Ray sets ASCEND_RT_VISIBLE_DEVICES at actor creation, after worker setup
    # hooks. Even importing torch_npu in a setup hook can pin every actor to 0.
    # Change just the optional lookup in a job-local copy of pinned verl.
    with tempfile.TemporaryDirectory(prefix="speco-ar-") as tmp:
        package = Path(tmp) / "verl"
        shutil.copytree(VERL / "verl", package, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        patch = package / "utils/vllm/npu_vllm_patch.py"
        source = patch.read_text(encoding="utf-8")
        old = "    from vllm.model_executor.layers.fused_moe import FusedMoE\n"
        new = ('    from importlib import import_module\n'
               '    FusedMoE = getattr(import_module("vllm.model_executor.layers.fused_moe"), "FusedMoE", None)\n')
        if source.count(old) != 1 or "_patch_legacy_fused_moe_weight_loader(FusedMoE)" not in source:
            raise RuntimeError("Unexpected verl NPU patch. Check the pinned verl submodule revision.")
        patch.write_text(source.replace(old, new), encoding="utf-8")
        previous = os.environ.get("PYTHONPATH")
        os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [tmp, previous]))
        sys.path.insert(0, tmp)
        try:
            yield
        finally:
            sys.path.remove(tmp)
            if previous is None:
                os.environ.pop("PYTHONPATH", None)
            else:
                os.environ["PYTHONPATH"] = previous


def path_env(name, default):
    return Path(os.getenv(name, default)).expanduser().resolve()


def inputs(paper, *, full4b=False):
    size = "8" if paper else "4"
    suffix = ".parquet" if paper else ".smoke.parquet"
    return {
        "MODEL_PATH": path_env("MODEL_PATH", ASSETS / f"Qwen3-{size}B"),
        "DRAFTER_PATH": path_env("DRAFTER_PATH", ASSETS / f"dspark_qwen3_{size}b_block7"),
        "TRAIN_FILE": path_env("TRAIN_FILE", EPOCH_FILE if full4b else DATA / ("dapo-math-17k" + suffix)),
        "TEST_FILE": path_env("TEST_FILE", DATA / ("aime-2024" + suffix)),
    }


def epoch_steps(path):
    import pyarrow.parquet as pq
    parquet = pq.ParquetFile(path)
    rows = parquet.metadata.num_rows
    steps, remainder = divmod(rows, TRAIN_BATCH_4B)
    if not steps or remainder:
        raise ValueError(f"full4b needs a positive multiple of {TRAIN_BATCH_4B} rows because verl drops "
                         f"partial batches. Got {rows} rows in {path}. Use the prepared epoch file.")
    info = json.loads((parquet.schema_arrow.metadata or {}).get(b"dapo_epoch", b"{}"))
    print(f"full4b: rows={rows} batch={TRAIN_BATCH_4B} steps_per_epoch={steps} "
          f"unique={info.get('distinct_prompts', 'unknown')} padding={info.get('padding', 'unknown')}")
    return steps


def check_inputs(paths, paper, need_draft, execute, verify_tokens=None):
    import pyarrow.parquet as pq
    for name in ("TRAIN_FILE", "TEST_FILE"):
        parquet = pq.ParquetFile(paths[name])
        needed = {"prompt", "data_source", "reward_model"}
        minimum = (64 if paper else 8) if name == "TRAIN_FILE" else 1
        if parquet.metadata.num_rows < minimum or not needed.issubset(parquet.schema_arrow.names):
            raise ValueError(f"Invalid {name}: {paths[name]}")
    configs = []
    draft_shapes = {}
    for name in (["MODEL_PATH", "DRAFTER_PATH"] if need_draft else ["MODEL_PATH"]):
        path = paths[name]
        if not execute and not (path / "config.json").exists():
            print(f"Config only: {name} metadata unavailable, skipping checkpoint checks")
            return
        cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
        configs.append(cfg)
        if execute:
            from safetensors import safe_open
            index = path / "model.safetensors.index.json"
            shards = (set(json.loads(index.read_text())["weight_map"].values())
                      if index.is_file() else {"model.safetensors"})
            if not shards:
                raise ValueError(f"Empty checkpoint index: {index}")
            for shard in shards:
                with safe_open(str(path / shard), framework="pt", device="cpu") as handle:
                    if not handle.keys():
                        raise ValueError(f"Empty checkpoint: {shard}")
                    if name == "DRAFTER_PATH":
                        for key in handle.keys():
                            draft_shapes[key] = tuple(handle.get_slice(key).get_shape())
    target = configs[0]
    if ("Qwen3ForCausalLM" not in target["architectures"]
            or target["hidden_size"] != (4096 if paper else 2560)):
        raise ValueError("Expected Qwen3-8B for paper8b or Qwen3-4B for full4b/smoke")
    if need_draft:
        try:
            draft = resolve_draft(configs[1], target, verify_tokens)
            if execute:
                check_draft_shapes(draft.config, draft_shapes)
        except ValueError as error:
            raise ValueError(f"DRAFTER_PATH={paths['DRAFTER_PATH']}: {error}") from error
        print(f"DSpark format={'speculators' if draft.from_speculators else 'native'} "
              f"block_size={draft.block_size} spec_verify_tokens={draft.verify_tokens} "
              f"target_layer_ids={draft.config['target_layer_ids']}")
        return draft


def recipe(args, mode, paths, folder, draft=None):
    paper = args.profile == "paper8b"
    script = ("run_qwen3-8b_drafter_dspark_vllm_npu.sh" if paper
              else "run_qwen3-4b_drafter_dspark_vllm.sh")
    # Reuse the pinned upstream arguments. Never execute the scripts' placeholder
    # assignments, hard-coded device masks or shell setup.
    raw = (EXAMPLES / script).read_text(encoding="utf-8").split("python3 -m verl_speco.main ", 1)[1]
    words = shlex.split(raw.replace("\\\n", " "))
    if words.pop() != "$@":
        raise ValueError("Unexpected upstream command format")
    values = dict(project_name="speco_repro", exp_name=f"{args.profile}_{mode}",
                  ppo_gpus_per_node=args.devices, gen_tp=2, train_sp=4 if paper else 1,
                  ray_num_cpus=int(os.getenv("SPECO_RAY_NUM_CPUS", "64")),
                  ray_worker_soft_limit=16 if paper else 8,
                  spec_verify_tokens=draft.verify_tokens if draft else getattr(args, "verify_tokens", None),
                  gpu_memory_utilization=0.4, rollout_max_model_len=2048)
    for key, path in {**paths, "CKPTS_DIR": folder / "checkpoints"}.items():
        values[key] = json.dumps(path.as_posix(), ensure_ascii=False)
    cfg = dict(Template(w).substitute(values).split("=", 1) for w in words)
    if draft:
        cfg[TRAIN + "dspark_block_size"] = draft.block_size
    elif values["spec_verify_tokens"] is None:
        # AR and metadata-free previews have no checkpoint to read.
        cfg[DRAFT + "rollout.spec_verify_tokens"] = cfg[TRAIN + "dspark_block_size"]
    training = mode in ("online", "adaptive")
    cfg.update({
        "trainer.device": args.backend,
        "trainer.resume_mode": "disable",
        "trainer.total_training_steps": args.steps,
        "trainer.logger": '["console","file"]',
        "data.seed": 42,
        "data.dataloader_num_workers": 0 if not paper else 8,
        "hydra.run.dir": json.dumps((folder / "hydra").as_posix(), ensure_ascii=False),
        DRAFT + "enable": mode != "ar",
        DRAFT + "enable_drafter_training": training,
        TRAIN + "collect_hidden_states_from_old_logprob": training,
        TRAIN + "dspark_confidence_head_alpha": 0.0,
        TRAIN + "dspark_confidence_loss_alpha": 0.0,
    })
    # The documented Ascend MRV2 runtime supports fixed verification.
    cfg.pop("+" + DRAFT + "vllm.speculative_config_overrides.enable_adaptive_verification", None)
    if not paper:
        cfg[TRAIN + "hidden_state_window_min_rows"] = 32
        cfg["data.filter_overlong_prompts"] = args.profile != "full4b"
        cfg["data.filter_overlong_prompts_workers"] = 1
        if args.profile == "full4b":
            # Full DAPO reaches 1548 tokens with the Qwen3-4B chat template.
            # Keep truncation=error so a different tokenizer cannot silently drop rows.
            cfg["trainer.total_epochs"] = 1
            cfg["data.train_batch_size"] = TRAIN_BATCH_4B
            cfg["data.max_prompt_length"] = 2048
            cfg["actor_rollout_ref.rollout.max_model_len"] = 3072
            cfg["actor_rollout_ref.rollout.max_num_batched_tokens"] = 3072
        if args.backend == "npu":
            cfg["+actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.weight_nz_mode"] = 0
    else:
        cfg[TRAIN + "publish_interval_steps"] = 5
        cfg["data.filter_overlong_prompts"] = True
        cfg["data.filter_overlong_prompts_workers"] = 8
    if mode == "adaptive":
        cfg.update({
            TRAIN + "dspark_hard_candidate_ratio": 0.1,
            TRAIN + "dspark_hard_sample_ratio": 0.4,
            TRAIN + "dspark_collect_samples_per_step": 80,
            TRAIN + "drafter_convergence_freeze.enabled": True,
            TRAIN + "drafter_convergence_freeze.mode": "active",
        })
    cfg["trainer.save_freq"] = args.save_freq
    for key, file in (("VERL_FILE_LOGGER_PATH", "metrics.jsonl"), ("SPECO_CI_RESULT_PATH", "result.json")):
        cfg["++ray_kwargs.ray_init.runtime_env.env_vars." + key] = json.dumps(
            (folder / file).as_posix(), ensure_ascii=False)
    return [f"{k}={v}" for k, v in cfg.items()]


def compose(overrides, mode):
    from hydra import compose as hydra_compose, initialize_config_dir
    from verl_speco.main import should_bypass_speco
    # Resolve both real config trees via files, without importing Ray or vLLM.
    search = (VERL / "verl/trainer/config").as_posix()
    with initialize_config_dir(config_dir=str(SPECO / "verl_speco/config"), version_base=None):
        cfg = hydra_compose(config_name="speco_trainer",
                            overrides=[f'hydra.searchpath=["file://{search}"]', *overrides])
    draft = cfg.actor_rollout_ref.rollout.drafter
    if (should_bypass_speco(cfg) != (mode == "ar") or cfg.trainer.use_v1
            or draft.enable_drafter_training != (mode in ("online", "adaptive"))):
        raise ValueError("Unexpected trainer or drafter mode")
    print(f"{mode}: GRPO steps={cfg.trainer.total_training_steps} "
          f"batch={cfg.data.train_batch_size} n={cfg.actor_rollout_ref.rollout.n} "
          f"draft={draft.enable} train_draft={draft.enable_drafter_training} "
          f"freeze={draft.training.drafter_convergence_freeze.enabled}", flush=True)
    return cfg


def check_npu_rollout_import():
    """Check the replica lookup using the same verl copy as the AR job."""
    from verl.workers.rollout.replica import get_rollout_replica_class
    replica = get_rollout_replica_class("vllm")
    print(f"NPU rollout import OK: {replica.__module__}.{replica.__name__}")


def runtime(args):
    if not sys.platform.startswith("linux"):
        raise SystemExit("Training requires a Linux CUDA or Ascend host. Use --action plan on this machine.")
    import torch
    if args.backend == "npu":
        import torch_npu  # noqa: F401
    device = getattr(torch, args.backend)
    if not device.is_available() or device.device_count() < args.devices:
        raise SystemExit(f"Need {args.devices} visible {args.backend} devices")
    import verl
    import ray
    import vllm
    from verl_speco.integration.compat import check_compatible_verl
    if verl.__version__ != "0.9.0":
        raise SystemExit(f"Expected verl 0.9.0, found {verl.__version__}")
    check_compatible_verl(strict=True)
    versions = {"torch": torch.__version__, "verl": verl.__version__, "ray": ray.__version__,
                "vllm": vllm.__version__, "device": device.get_device_name(0)}
    if args.backend == "npu":
        versions.update(torch_npu=torch_npu.__version__, vllm_ascend=metadata.version("vllm-ascend"))
    print(versions)
    if args.backend == "npu" and args.action == "check":
        check_npu_rollout_import()
    return versions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action", choices=["plan", "check", "check-binding", "train"], default="train",
                        help="Default: train. Use check-binding to probe Ray NPU placement without model weights.")
    parser.add_argument("--backend", choices=["npu", "cuda"], default="npu", help="Default: npu")
    parser.add_argument("--profile", choices=["full4b", "smoke", "paper8b"], default="full4b",
                        help="Default: full4b (one epoch over distinct DAPO prompts)")
    parser.add_argument("--mode", choices=["ar", "frozen", "online", "adaptive", "all"], default="all",
                        help="Default: all modes in sequence")
    parser.add_argument("--devices", type=int, help="Default: 8 NPUs or 2 GPUs for 4B, 16 NPUs for paper8b")
    parser.add_argument("--steps", type=int, help="RL steps per mode. Default: one epoch for full4b, "
                        "24 for smoke, 200 for paper8b")
    parser.add_argument("--model-path", type=Path, help="Target checkpoint directory")
    parser.add_argument("--drafter-path", type=Path, help="Native or Speculators Qwen3 DSpark checkpoint directory")
    parser.add_argument("--verify-tokens", type=int, help="Override rollout verification length (default: draft config.json block_size)")
    parser.add_argument("--save-freq", type=int, default=-1, help="Checkpoint interval, disabled by default")
    parser.add_argument("--out", type=Path, help="4B output directory (default: runs/compare_4b)")
    args = parser.parse_args()
    paper = args.profile == "paper8b"
    if args.devices is None:
        args.devices = 16 if paper else (8 if args.backend == "npu" else 2)
    if args.save_freq != -1 and args.save_freq < 1:
        parser.error("--save-freq must be -1 or a positive number")
    if args.verify_tokens is not None and args.verify_tokens < 1:
        parser.error("--verify-tokens must be positive")
    if paper and (args.backend != "npu" or args.devices != 16):
        parser.error("paper8b uses the 16-NPU reference setup")
    if not paper and (args.devices not in (2, 4, 8) or args.mode == "adaptive"):
        parser.error("4B supports 2/4/8 devices and ar/frozen/online")
    os.environ.update(VLLM_USE_V1="1", VLLM_USE_V2_MODEL_RUNNER="1",
                      VERL_SPECO_STRICT_VERL="1", PYTHONUNBUFFERED="1")
    paths = [str(SPECO), str(VERL), str(ROOT), os.getenv("PYTHONPATH")]
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, paths))
    if args.action == "check-binding":
        if args.backend != "npu" or not sys.platform.startswith("linux"):
            parser.error("check-binding requires a Linux Ascend host")
        from check_binding import check_binding
        with npu_ar_runtime(True):
            check_binding(args.devices)
        return
    with npu_ar_runtime(args.backend == "npu" and args.action == "check"):
        execute(args, parser, paper)


def execute(args, parser, paper):
    full4b = args.profile == "full4b"
    paths = inputs(paper, full4b=full4b)
    if full4b:
        maximum = epoch_steps(paths["TRAIN_FILE"])
        if args.steps is None:
            args.steps = maximum
    else:
        maximum = 200 if paper else 48
        if args.steps is None:
            args.steps = 200 if paper else 24
    if not 1 <= args.steps <= maximum:
        parser.error(f"Supported step range for {args.profile} is 1-{maximum}")
    if args.mode not in ("ar", "frozen") and args.steps < (6 if paper else 3):
        parser.error("Allow at least one draft publication and the following rollout")
    modes = (["ar", "frozen", "online"] + (["adaptive"] if paper else [])) if args.mode == "all" else [args.mode]
    if args.out is None:
        args.out = ROOT / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S") if paper else Path("runs/compare_4b")
    root = args.out.resolve()
    if args.action == "train":
        for mode in modes:
            if (root / mode).exists():
                raise SystemExit(f"Refusing to overwrite {root / mode}. Choose another --out.")
    if args.model_path:
        paths["MODEL_PATH"] = args.model_path.expanduser().resolve()
    if args.drafter_path:
        paths["DRAFTER_PATH"] = args.drafter_path.expanduser().resolve()
    draft = check_inputs(paths, paper, args.mode != "ar", args.action != "plan", args.verify_tokens)
    versions = runtime(args) if args.action != "plan" else {}
    plans = {}
    for mode in modes:
        folder = root / mode
        mode_paths = paths.copy()
        if mode != "ar" and draft and draft.from_speculators and args.action == "train":
            mode_paths["DRAFTER_PATH"] = folder / "drafter_mrv2"
        overrides = recipe(args, mode, mode_paths, folder, draft)
        cfg = compose(overrides, mode)
        plans[mode] = (overrides, cfg)
    from omegaconf import OmegaConf
    if args.action != "train":
        if args.action == "check" and draft:
            from verl_speco.integration.vllm_runtime import build_vllm_speculative_config_from_drafter
            with tempfile.TemporaryDirectory() as tmp:
                model = paths["DRAFTER_PATH"]
                if draft.from_speculators:
                    model = Path(tmp) / "drafter_mrv2"
                    write_runtime_view(paths["DRAFTER_PATH"], model, draft)
                for mode, (_, cfg) in plans.items():
                    if mode != "ar":
                        drafter = OmegaConf.to_container(cfg.actor_rollout_ref.rollout.drafter)
                        drafter["model_path"] = str(model)
                        build_vllm_speculative_config_from_drafter(drafter)
        print("Configuration checks passed. No training started.")
        return
    fingerprint = {"repos": REPOS, "paths": {k: str(v) for k, v in paths.items()}, "versions": versions,
                   "save_freq": args.save_freq,
                   "files": {k: sha256(v / "config.json" if v.is_dir() else v) for k,v in paths.items()
                             if v.exists()}}
    key = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()
    for mode, (overrides, cfg) in plans.items():
        folder = root / mode
        folder.mkdir(parents=True)
        if mode != "ar" and draft.from_speculators:
            write_runtime_view(paths["DRAFTER_PATH"], folder / "drafter_mrv2", draft)
        meta = dict(mode=mode, steps=args.steps, devices=args.devices, backend=args.backend,
                    profile=args.profile, comparison_key=key, **fingerprint)
        if mode != "ar":
            meta.update(dspark_block_size=draft.block_size, spec_verify_tokens=draft.verify_tokens)
        (folder / "run.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        OmegaConf.save(cfg, folder / "config.yaml")
        with npu_ar_runtime(args.backend == "npu" and mode == "ar"):
            env = dict(os.environ, VERL_FILE_LOGGER_PATH=str(folder / "metrics.jsonl"),
                       SPECO_CI_RESULT_PATH=str(folder / "result.json"))
            print("Starting", folder, flush=True)
            subprocess.run([sys.executable, "-m", "verl_speco.main", *overrides], cwd=ROOT, env=env, check=True)
        print(summarize(folder))
    if len(modes) > 1:
        print(summarize(root))


if __name__ == "__main__":
    main()

"""Synchronous GRPO + DSpark. Default action composes configs without starting Ray."""
import argparse
from datetime import datetime
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import shlex
from string import Template
import subprocess
import sys

from prepare import ROOT, ASSETS, DATA, REPOS, sha256
from report import summarize

SPECO = ROOT / "verl-SpeCo"
VERL = ROOT / "verl"
EXAMPLES = SPECO / "examples/dspark_mrv2"
DRAFT = "actor_rollout_ref.rollout.drafter."
TRAIN = DRAFT + "training."
sys.path[:0] = [str(SPECO), str(VERL)]


def path_env(name, default):
    return Path(os.getenv(name, default)).expanduser().resolve()


def inputs(paper):
    size = "8" if paper else "4"
    suffix = ".parquet" if paper else ".smoke.parquet"
    return {
        "MODEL_PATH": path_env("MODEL_PATH", ASSETS / f"Qwen3-{size}B"),
        "DRAFTER_PATH": path_env("DRAFTER_PATH", ASSETS / f"dspark_qwen3_{size}b_block7"),
        "TRAIN_FILE": path_env("TRAIN_FILE", DATA / ("dapo-math-17k" + suffix)),
        "TEST_FILE": path_env("TEST_FILE", DATA / ("aime-2024" + suffix)),
    }


def check_inputs(paths, paper, need_draft, execute):
    import pyarrow.parquet as pq
    for name in ("TRAIN_FILE", "TEST_FILE"):
        parquet = pq.ParquetFile(paths[name])
        needed = {"prompt", "data_source", "reward_model"}
        minimum = (64 if paper else 8) if name == "TRAIN_FILE" else 1
        if parquet.metadata.num_rows < minimum or not needed.issubset(parquet.schema_arrow.names):
            raise ValueError(f"Invalid {name}: {paths[name]}")
    configs = []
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
    target = configs[0]
    if ("Qwen3ForCausalLM" not in target["architectures"]
            or target["hidden_size"] != (4096 if paper else 2560)):
        raise ValueError("Expected Qwen3-8B for paper8b or Qwen3-4B for smoke")
    if need_draft:
        draft = configs[1]
        if ("Qwen3DSparkModel" not in draft["architectures"] or not draft.get("sample_from_anchor", True)
                or draft["block_size"] != 7 or draft["num_hidden_layers"] != 5
                or draft.get("markov_rank") != 256 or len(draft["target_layer_ids"]) != 5
                or not all(0 <= i < target["num_hidden_layers"] for i in draft["target_layer_ids"])
                or any(draft[k] != target[k] for k in ("hidden_size", "vocab_size"))):
            raise ValueError("Expected matching native MRV2 Qwen3DSparkModel block7 checkpoint")


def recipe(args, mode, paths, folder):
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
                  ray_worker_soft_limit=16 if paper else 8, spec_verify_tokens=7,
                  gpu_memory_utilization=0.4, rollout_max_model_len=2048)
    for key, path in {**paths, "CKPTS_DIR": folder / "checkpoints"}.items():
        values[key] = json.dumps(path.as_posix(), ensure_ascii=False)
    cfg = dict(Template(w).substitute(values).split("=", 1) for w in words)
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
        cfg["data.filter_overlong_prompts"] = True
        cfg["data.filter_overlong_prompts_workers"] = 1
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
    return versions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action", choices=["plan", "check", "train"], default="plan")
    parser.add_argument("--backend", choices=["npu", "cuda"], default="npu")
    parser.add_argument("--profile", choices=["smoke", "paper8b"], default="smoke")
    parser.add_argument("--mode", choices=["ar", "frozen", "online", "adaptive", "all"], default="online")
    parser.add_argument("--devices", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--save-freq", type=int, default=-1, help="Checkpoint interval, disabled by default")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    paper = args.profile == "paper8b"
    if args.devices is None:
        args.devices = 16 if paper else (8 if args.backend == "npu" else 2)
    if args.steps is None:
        args.steps = 200 if paper else 3
    if args.save_freq != -1 and args.save_freq < 1:
        parser.error("--save-freq must be -1 or a positive number")
    if paper and (args.backend != "npu" or args.devices != 16):
        parser.error("paper8b uses the 16-NPU reference setup")
    if not paper and (args.devices not in (2, 4, 8) or args.mode == "adaptive"):
        parser.error("smoke supports 2/4/8 devices and ar/frozen/online")
    if not 1 <= args.steps <= (200 if paper else 48):
        parser.error("Supported step range is 1-48 (smoke) or 1-200 (paper8b)")
    if args.mode not in ("ar", "frozen") and args.steps < (6 if paper else 3):
        parser.error("Allow at least one draft publication and the following rollout")
    modes = (["ar", "frozen", "online"] + (["adaptive"] if paper else [])) if args.mode == "all" else [args.mode]
    root = (args.out or ROOT / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S")).resolve()
    paths = inputs(paper)
    os.environ.update(VLLM_USE_V1="1", VLLM_USE_V2_MODEL_RUNNER="1",
                      VERL_SPECO_STRICT_VERL="1", PYTHONUNBUFFERED="1")
    os.environ["PYTHONPATH"] = os.pathsep.join([str(SPECO), str(VERL), os.getenv("PYTHONPATH", "")])
    versions = runtime(args) if args.action != "plan" else {}
    check_inputs(paths, paper, args.mode != "ar", args.action != "plan")
    plans = {}
    for mode in modes:
        folder = root / mode
        overrides = recipe(args, mode, paths, folder)
        cfg = compose(overrides, mode)
        plans[mode] = (overrides, cfg)
        if args.action == "train" and folder.exists():
            raise SystemExit(f"Refusing to overwrite {folder}. Choose another --out.")
    if args.action != "train":
        print("Configuration checks passed. No training started.")
        return
    from omegaconf import OmegaConf
    fingerprint = {"repos": REPOS, "paths": {k: str(v) for k, v in paths.items()}, "versions": versions,
                   "save_freq": args.save_freq,
                   "files": {k: sha256(v / "config.json" if v.is_dir() else v) for k,v in paths.items()
                             if v.exists()}}
    key = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()
    for mode, (overrides, cfg) in plans.items():
        folder = root / mode
        folder.mkdir(parents=True)
        meta = dict(mode=mode, steps=args.steps, devices=args.devices, backend=args.backend,
                    profile=args.profile, comparison_key=key, **fingerprint)
        (folder / "run.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        OmegaConf.save(cfg, folder / "config.yaml")
        env = dict(os.environ, VERL_FILE_LOGGER_PATH=str(folder / "metrics.jsonl"),
                   SPECO_CI_RESULT_PATH=str(folder / "result.json"))
        print("Starting", folder, flush=True)
        subprocess.run([sys.executable, "-m", "verl_speco.main", *overrides], cwd=ROOT, env=env, check=True)
        print(summarize(folder))
    if len(modes) > 1:
        print(summarize(root))


if __name__ == "__main__":
    main()

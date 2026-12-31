"""Validate synchronous verl-SpeCo runs and compare training steps."""

import argparse
import json
import math
import runpy
import sys
from pathlib import Path
from statistics import fmean


MODES = ("ar", "frozen", "online", "adaptive")
VALIDATOR = Path(__file__).resolve().parent / "verl-SpeCo/verl_speco/integration/ci_result.py"
ACCEPTANCE = "drafter/spec_decode/mean_acceptance_length"
RESPONSE = "response_length/mean"


def read_object(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path.name} 需要 JSON 对象")
    return data


def read_steps(path, expected):
    rows = []
    with path.open(encoding="utf-8") as log:
        for line_no, line in enumerate(log, 1):
            record = json.loads(line)
            if not isinstance(record, dict) or not isinstance(record.get("data"), dict):
                raise ValueError(f"metrics.jsonl 第 {line_no} 行不符合 verl FileLogger 格式")
            step, data = record.get("step"), record["data"]
            if step == 0 and "training/global_step" not in data and "timing_s/step" not in data:
                continue  # Initial validation is logged separately at step zero.
            if (type(step) is not int or step != len(rows) + 1
                    or data.get("training/global_step", step) != step):
                raise ValueError(f"metrics.jsonl 第 {line_no} 行步号不一致，期望第 {len(rows) + 1} 步")
            for key in ("timing_s/gen", "timing_s/step", ACCEPTANCE, RESPONSE):
                if key in (ACCEPTANCE, RESPONSE) and key not in data:
                    continue
                value = data.get(key)
                if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                    raise ValueError(f"第 {step} 步缺少有效的正数 {key}")
            if data["timing_s/gen"] > data["timing_s/step"]:
                raise ValueError(f"第 {step} 步生成时间超过整步时间")
            rows.append(data)
    if len(rows) != expected:
        raise ValueError(f"需要 {expected} 个完整训练步，实际得到 {len(rows)} 步")
    return rows


def read_run(folder, warmup):
    meta = read_object(folder / "run.json")
    mode = folder.name
    if meta.get("mode") != mode:
        raise ValueError("run.json 的 mode 与目录名不一致")
    for key in ("steps", "devices"):
        if type(meta.get(key)) is not int or meta[key] < 1:
            raise ValueError(f"run.json 的 {key} 需要正整数")
    for key in ("backend", "profile", "comparison_key"):
        if not isinstance(meta.get(key), str) or not meta[key].strip():
            raise ValueError(f"run.json 缺少有效的 {key}")
    if not 0 <= warmup < meta["steps"]:
        raise ValueError("--warmup 应非负且小于总步数")
    rows = read_steps(folder / "metrics.jsonl", meta["steps"])[warmup:]
    if mode != "ar":
        # Load only the upstream dependency-free validator, without importing Ray or torch.
        validate_result = runpy.run_path(str(VALIDATOR))["validate_result"]
        result = read_object(folder / "result.json")
        validate_result(result, training=mode != "frozen")
        if result.get("generation_steps") != meta["steps"]:
            raise ValueError("result.json 的 generation_steps 与训练步数不符")
    means = {
        key: fmean(row[key] for row in rows) if all(key in row for row in rows) else None
        for key in ("timing_s/gen", "timing_s/step", ACCEPTANCE, RESPONSE)
    }
    return meta, means


def summarize(root, warmup=0):
    folders = [root / mode for mode in MODES if (root / mode).is_dir()]
    if not folders and root.name in MODES and root.is_dir():
        folders = [root]
    if not folders:
        raise ValueError(f"{root} 中未找到 ar、frozen、online 或 adaptive 目录")
    reference = None
    spec_reference = None
    results = {}
    for folder in folders:
        try:
            meta, means = read_run(folder, warmup)
        except (OSError, ValueError, OverflowError) as error:
            raise ValueError(f"{folder.name} 校验失败，{error}") from error
        if reference is None:
            reference = meta
        for field in ("steps", "devices", "backend", "profile", "comparison_key"):
            if meta[field] != reference[field]:
                raise ValueError(f"{folder.name} 与 {reference['mode']} 的 {field} 不一致，无法配对")
        if folder.name != "ar":
            if spec_reference is None:
                spec_reference = meta
            for field in ("dspark_block_size", "spec_verify_tokens"):
                if meta.get(field) != spec_reference.get(field):
                    raise ValueError(f"{folder.name} 与 {spec_reference['mode']} 的 {field} 不一致，无法配对")
        results[folder.name] = means

    count = reference["steps"] - warmup
    lines = [f"每组统计 {count} 步，跳过前 {warmup} 步。缺失的可选指标以 - 表示。"]
    if reference["profile"] == "smoke" or count <= 3:
        lines.append("短流程仅用于检查训练是否跑通，不能据此判断正式加速效果。")
    if "ar" not in results:
        lines.append("缺少 AR 基线，无法计算相对加速。")
    lines.append("模式\t生成(s)\t整步(s)\t生成占比\t接受长度\t回答长度\t生成加速(对比AR)\t整步加速(对比AR)")
    for mode, means in results.items():
        gen, step = means["timing_s/gen"], means["timing_s/step"]
        lengths = [f"{means[k]:.2f}" if means[k] is not None else "-" for k in (ACCEPTANCE, RESPONSE)]
        speeds = [f"{results['ar'][k] / means[k]:.3f}x" if "ar" in results else "-"
                  for k in ("timing_s/gen", "timing_s/step")]
        lines.append("\t".join([mode, f"{gen:.3f}", f"{step:.3f}", f"{gen / step:.1%}", *lengths, *speeds]))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="实验目录或其中一个模式目录")
    parser.add_argument("--warmup", type=int, default=0, help="不纳入均值的开头步数")
    args = parser.parse_args()
    try:
        print(summarize(args.run_dir, args.warmup))
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    main()

"""Pin upstream sources and Hugging Face inputs for the synchronous SpeCo run."""
import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
ASSETS = ROOT / "assets"
EPOCH_FILE = DATA / "dapo-math-17k.epoch.parquet"
TRAIN_BATCH_4B = 8
REPOS = {
    "verl": "91c297dc8d9991b79c90cad5b50683a5d6d8c02b",
    "verl-SpeCo": "bec84a55550b9842cd588bdce54104e7694a4c4b",
}
MODELS = {
    "Qwen/Qwen3-4B": "1cfa9a7208912126459214e8b04321603b3df60c",
    "deepseek-ai/dspark_qwen3_4b_block7": "3457dff1417cb84927f6098a5fcb7cee85c934b7",
}
MODELS_8B = {
    "Qwen/Qwen3-8B": "b968826d9c46dd6066d109eabc6255188de91218",
    "deepseek-ai/dspark_qwen3_8b_block7": "03326e5043815da1f81b109078b2889737c26017",
}
DATASETS = {
    "DAPO-Math-17k": ("65877096c24ffa7abc4e4fa5edb95cf3413a5674",
                      "534375d6bb8630d22ab46a56e11f2ffec1d288d8f7d04099bc82d68948705941"),
    "AIME-2024": ("aa49075e24ad594b79fdf0bdcefa735c2181be67",
                  "12154e38a716d12db5731f9a022ae69a610c4f7d0e0dcc04e902887a686877e7"),
}


def sources():
    for repo, rev in REPOS.items():
        path = ROOT / repo
        marker = path / "SOURCE_REVISION"
        if marker.is_file() and marker.read_text(encoding="ascii").strip() == rev:
            print(repo, rev, "bundled source")
            continue
        if (ROOT / ".gitmodules").is_file() and (ROOT / ".git").exists() and not (path / ".git").exists():
            subprocess.run(["git", "submodule", "update", "--init", "--depth", "1", "--", repo],
                           cwd=ROOT, check=True)
        if not path.exists():
            subprocess.run(["git", "init", str(path)], check=True)
        if not (path / ".git").exists():
            raise SystemExit(f"{path} exists but is not an upstream git checkout")
        git = ["git", "-C", str(path)]
        head = subprocess.run(git + ["rev-parse", "--verify", "HEAD"], capture_output=True, text=True)
        if head.returncode:
            subprocess.run(git + ["fetch", "--depth=1", f"https://github.com/verl-project/{repo}.git", rev], check=True)
            subprocess.run(git + ["-c", "core.autocrlf=false", "checkout", "--detach", rev], check=True)
        elif head.stdout.strip() != rev:
            raise SystemExit(f"{repo} HEAD differs from {rev}. Keep existing work and use a clean directory.")
        print(repo, rev)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as fp:
        for block in iter(lambda: fp.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify():
    for name, (_, expected) in DATASETS.items():
        path = DATA / (name.lower() + ".parquet")
        if not path.is_file() or sha256(path) != expected:
            raise SystemExit(f"Missing or incomplete {path.name}. Run git lfs pull or check the source file.")
        print(f"PASS {path.name}  {path.stat().st_size} bytes  SHA-256 {expected}")


def download(url, path, checksum=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        if not path.stat().st_size or (checksum and sha256(path) != checksum):
            raise SystemExit(f"Invalid existing file {path}. Move it aside and retry.")
        return
    tmp = path.with_suffix(path.suffix + ".part")
    print("Downloading", path.name, flush=True)
    with urlopen(url, timeout=180) as response, tmp.open("wb") as out:
        shutil.copyfileobj(response, out, 2**20)
    if checksum and sha256(tmp) != checksum:
        raise SystemExit(f"Checksum mismatch for {tmp}")
    tmp.replace(path)


def models(weights, repos=MODELS):
    for repo, rev in repos.items():
        dest = ASSETS / repo.split("/")[1]
        if weights:
            from huggingface_hub import snapshot_download
            snapshot_download(repo_id=repo, revision=rev, local_dir=dest,
                              allow_patterns=["*.json", "*.safetensors", "merges.txt", "LICENSE"])
        else:
            files = ["config.json"]
            if repo.startswith("Qwen/"):
                files += ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
                          "generation_config.json", "model.safetensors.index.json"]
            for file in files:
                download(f"https://huggingface.co/{repo}/resolve/{rev}/{file}", dest / file)
        print(repo, rev, "weights" if weights else "metadata")


def prepare_epoch():
    """Keep each DAPO prompt once, then align the size to verl's drop_last loader."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    source = DATA / "dapo-math-17k.parquet"
    if not source.is_file() or sha256(source) != DATASETS["DAPO-Math-17k"][1]:
        raise SystemExit(f"Missing or incomplete {source}. Restore the original DAPO file first.")
    parquet = pq.ParquetFile(source)
    rows, answers, conflicts = [], {}, set()
    for batch in parquet.iter_batches(16384):
        # The pinned source contains exactly one user message per prompt.
        prompts = batch.column("prompt")
        messages = pc.list_flatten(prompts)
        if (not pc.all(pc.equal(pc.list_value_length(prompts), 1)).as_py()
                or not pc.all(pc.equal(messages.field("role"), "user")).as_py()):
            raise ValueError("Expected single-turn DAPO prompts")
        labels = batch.column("reward_model").field("ground_truth").to_pylist()
        keep = []
        for i, prompt in enumerate(messages.field("content").to_pylist()):
            if prompt not in answers:
                answers[prompt] = labels[i]
                keep.append(i)
            elif answers[prompt] != labels[i]:
                conflicts.add(prompt)
        if keep:
            rows.append(batch.take(pa.array(keep)))
    unique = pa.Table.from_batches(rows).replace_schema_metadata(None)
    padding = -len(unique) % TRAIN_BATCH_4B
    epoch = pa.concat_tables([unique, unique.slice(0, padding)])
    stats = dict(source_rows=parquet.metadata.num_rows, distinct_prompts=len(unique),
                 conflicting_answers=len(conflicts), padding=padding, batch_size=TRAIN_BATCH_4B)
    epoch = epoch.replace_schema_metadata({"dapo_epoch": json.dumps(stats)})
    tmp = EPOCH_FILE.with_suffix(".parquet.part")
    pq.write_table(epoch, tmp, compression="zstd")
    tmp.replace(EPOCH_FILE)
    print(EPOCH_FILE.name, stats, "steps", len(epoch) // TRAIN_BATCH_4B)


def datasets():
    for name, (rev, checksum) in DATASETS.items():
        file = name.lower() + ".parquet"
        url = f"https://huggingface.co/datasets/BytedTsinghua-SIA/{name}/resolve/{rev}/data/{file}"
        download(url, DATA / file, checksum)
    import pyarrow as pa
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(ASSETS / "Qwen3-4B", local_files_only=True)
    report = {}
    for name, count in (("dapo-math-17k", 64), ("aime-2024", 30)):
        parquet = pq.ParquetFile(DATA / (name + ".parquet"))
        # Rows in the released files repeat. Keep distinct prompts in source order.
        rows, seen, lengths = [], set(), []
        for batch in parquet.iter_batches(256):
            for row in batch.to_pylist():
                prompt = row["prompt"]
                key = json.dumps(prompt, sort_keys=True)
                if key in seen:
                    continue
                seen.add(key)
                if row["data_source"] != "math_dapo" or not row["reward_model"]["ground_truth"]:
                    raise ValueError("Unexpected reward schema")
                text = tok.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
                length = len(tok.encode(text, add_special_tokens=False))
                if length > 512:
                    continue
                lengths.append(length)
                rows.append({k: row[k] for k in ("prompt", "data_source", "reward_model", "extra_info", "ability")})
                if len(rows) == count:
                    break
            if len(rows) == count:
                break
        if len(rows) != count:
            raise ValueError(f"{name}: found only {len(rows)} suitable prompts")
        out = DATA / (name + ".smoke.parquet")
        pq.write_table(pa.Table.from_pylist(rows), out)
        report[name] = dict(source_rows=parquet.metadata.num_rows, selected=len(rows),
                            max_prompt_tokens=max(lengths), sha256=sha256(out))
    text = json.dumps(report, indent=2)
    (DATA / "smoke.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["sources", "verify", "data", "epoch", "weights", "weights8b", "all"])
    action = p.parse_args().action
    if action == "verify":
        verify()
    if action in ("sources", "all"):
        sources()
    if action in ("weights", "all"):
        models(True)
    if action == "weights8b":
        models(True, MODELS_8B)
    if action in ("data", "all"):
        models(False)
        datasets()
    if action in ("epoch", "data", "all"):
        prepare_epoch()

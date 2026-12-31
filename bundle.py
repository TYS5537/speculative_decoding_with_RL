"""Build a training-host ZIP, optionally including both complete Parquet files."""
import argparse
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile

from prepare import ROOT, REPOS, DATA, ASSETS, DATASETS, sha256, sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-data", action="store_true")
    args = parser.parse_args()
    sources()
    dest = ROOT / ("speco-repro-with-data.zip" if args.with_data else "speco-repro.zip")
    complete = []
    if args.with_data:
        for name, (_, checksum) in DATASETS.items():
            path = DATA / (name.lower() + ".parquet")
            if sha256(path) != checksum:
                raise ValueError(f"Unexpected dataset checksum: {path}")
            complete.append(path)
    with ZipFile(dest, "w", compression=ZIP_DEFLATED) as z:
        def add(path):
            z.write(path, "speco-repro/" + path.relative_to(ROOT).as_posix())

        for f in ["README.md", "prepare.py", "run.py", "check_binding.py", "dspark_checkpoint.py", "report.py", "cpu_smoke.py",
                  "test_report.py", "test_plan.py"]:
            add(ROOT / f)
        for f in ["README.md", "LICENSE", "smoke.json", "aime-2024.smoke.parquet",
                  "dapo-math-17k.smoke.parquet", "dapo-math-17k.epoch.parquet"]:
            add(DATA / f)
        for path in complete:
            add(path)
        for path in ASSETS.glob("*/config.json"):
            add(path)
        for repo, paths in {
            "verl": ["verl", "LICENSE", "Notice.txt", "requirements.txt", "requirements-npu.txt"],
            "verl-SpeCo": ["verl_speco", "examples/dspark_mrv2", "docs/usage.md",
                           "REQUIRED_VERL.txt", "LICENSE", "pyproject.toml"],
        }.items():
            cwd = ROOT / repo
            subprocess.run(["git", "diff", "--exit-code", "HEAD", "--", *paths], cwd=cwd, check=True)
            files = subprocess.check_output(["git", "ls-files", "-z", "--", *paths], cwd=cwd)
            for name in files.decode().split("\0"):
                if name:
                    add(cwd / name)
            z.writestr(f"speco-repro/{repo}/SOURCE_REVISION", REPOS[repo] + "\n")
    with ZipFile(dest) as z:
        if z.testzip() is not None:
            raise RuntimeError("Invalid ZIP")
        print(dest.name, len(z.namelist()), "files,", dest.stat().st_size, "bytes")


if __name__ == "__main__":
    main()

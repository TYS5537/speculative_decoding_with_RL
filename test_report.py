"""Exercise the reporter with synthetic local FileLogger and CI records."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import report


class ReportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def write_run(self, mode, *, steps=(1, 2, 3), gen=4, key="paired", publications=1):
        folder = self.root / mode
        folder.mkdir(exist_ok=True)
        meta = dict(mode=mode, steps=3, devices=8, profile="smoke", backend="npu", comparison_key=key)
        (folder / "run.json").write_text(json.dumps(meta), encoding="utf-8")
        training = mode in ("online", "adaptive")
        if mode != "ar":
            ci = dict(schema_version=1, completed=True, training=training, errors=[],
                      generation_steps=3, optimizer_steps=2 if training else 0,
                      publications=publications if training else 0)
            (folder / "result.json").write_text(json.dumps(ci), encoding="utf-8")
        with (folder / "metrics.jsonl").open("w", encoding="utf-8") as log:
            print(json.dumps({"step": 0, "data": {"val/accuracy": 0.5}}), file=log)
            for i in steps:
                row = {"training/global_step": i, "timing_s/gen": gen,
                       "timing_s/step": 10 if i == 1 else 5, report.RESPONSE: i * 20}
                if mode != "ar":
                    row[report.ACCEPTANCE] = 3.25
                print(json.dumps({"step": i, "data": row}), file=log)
        return folder

    def test_paired_runs_and_warmup(self):
        for i, mode in enumerate(report.MODES):
            self.write_run(mode, gen=4 if i == 0 else 2)
        table = report.summarize(self.root)
        self.assertIn("仅用于", table)
        self.assertIn("ar\t4.000\t6.667\t60.0%\t-\t40.00", table)
        self.assertIn("adaptive\t2.000\t6.667\t30.0%\t3.25\t40.00\t2.000x\t1.000x", table)
        self.assertIn("online\t2.000\t5.000\t40.0%\t3.25\t50.00", report.summarize(self.root, 1))

    def test_single_run_no_baseline(self):
        folder = self.write_run("frozen")
        self.assertEqual(report.summarize(folder), report.summarize(self.root))
        self.assertIn("缺少 AR", report.summarize(folder))
        with self.assertRaisesRegex(ValueError, "warmup"):
            report.summarize(folder, 3)

    def test_incomplete_duplicate_and_invalid_timing(self):
        for steps in ((1, 2), (1, 1, 3), (1, 3, 2), (1, 2, 3, 4)):
            self.write_run("ar", steps=steps)
            with self.subTest(steps=steps), self.assertRaises(ValueError):
                report.summarize(self.root)
        for gen in (0, -1, True, None, 6, float("nan"), float("inf")):
            self.write_run("ar", gen=gen)
            with self.subTest(gen=gen), self.assertRaises(ValueError):
                report.summarize(self.root)

    def test_upstream_rejects_no_publication(self):
        self.write_run("online", publications=0)
        with self.assertRaisesRegex(ValueError, "publications"):
            report.summarize(self.root)

    def test_different_verify_budgets(self):
        self.write_run("ar")
        for mode, verify in [("frozen", 7), ("online", 15)]:
            path = self.write_run(mode) / "run.json"
            meta = json.loads(path.read_text(encoding="utf-8"))
            meta.update(dspark_block_size=15, spec_verify_tokens=verify)
            path.write_text(json.dumps(meta), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "spec_verify_tokens"):
            report.summarize(self.root)

    def test_no_partial_output_on_mismatch(self):
        self.write_run("ar")
        self.write_run("online", key="different")
        run = subprocess.run([sys.executable, "-B", report.__file__, str(self.root)],
                             capture_output=True, check=False)
        self.assertNotEqual(run.returncode, 0)
        self.assertIn(b"comparison_key", run.stderr)
        self.assertEqual(run.stdout, b"")

    def test_cli_success_in_utf8(self):
        self.write_run("ar")
        run = subprocess.run([sys.executable, "-B", report.__file__, str(self.root), "--warmup", "1"],
                             capture_output=True, check=True, encoding="utf-8")
        self.assertIn("每组统计 2 步", run.stdout)
        self.assertEqual(run.stderr, "")


if __name__ == "__main__":
    unittest.main()

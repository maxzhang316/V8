"""Small CPU checks. No study archives or external test framework required."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_platform import main as launch  # noqa: E402
from v8_common import check_archive, load_input, require_fresh  # noqa: E402
from evaluation.evaluate import main as evaluate  # noqa: E402


class V8Tests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name)
        self.npz = self.tmp / "tiny.npz"
        self.crop = np.array([[0, 0], [1, 1]])
        self.gt = (np.arange(9).reshape(3, 3) / 10 + 1).astype(np.complex64)
        self.arrays = dict(
            measured_intensity=np.ones((2, 2, 2)),
            ground_truth_object=self.gt,
            scan_positions=self.crop.astype(float),
            crop_positions=self.crop,
            probe_pos_shifts=np.zeros((2, 2)),
            ground_truth_probe=np.ones((2, 2)),
            metadata_json=json.dumps(
                dict(
                    recommended_object_shape=[3, 3],
                    fitRBF_px=1.0,
                    scan_step_object_pixels=1.0,
                    pos_scan_rand_std_px=0.0,
                    dx_angstrom_per_object_pixel=0.3,
                )
            ).encode(),
        )
        self.config = next(ROOT.glob("config_abtem_b_*.yaml"))
        np.savez(self.npz, **self.arrays)

    def plan(self, method, *extra, config=None):
        with redirect_stdout(io.StringIO()) as stream:
            launch(
                [
                    "reconstruct",
                    "--method",
                    method,
                    "--config",
                    str(config or self.config),
                    "--show-settings",
                    *extra,
                ]
            )
        return json.loads(stream.getvalue())

    def test_presets(self):
        for cfg in sorted(ROOT.glob("config_abtem_*.yaml")):
            for method in ("adam", "epie", "lsqml"):
                plan = self.plan(method, config=cfg)
                p = plan["parameters"]
                expected = 2 if cfg.name.startswith(("config_abtem_b_", "config_abtem_c_")) else 1
                self.assertEqual(
                    [p[k] for k in ("epochs", "batch_size", "seed", "modes")], [200, 100, 0, expected]
                )
                self.assertTrue(Path(plan["input"]).exists())
                self.assertTrue(Path(plan["output"]).is_absolute())

    def test_precedence(self):
        obj = yaml.safe_load(self.config.read_text(encoding="utf-8"))
        obj["reconstruction"]["batch_size"] = 64
        obj["methods"] = {"epie": {"batch_size": 48}}
        path = self.tmp / "settings.yaml"
        path.write_text(yaml.safe_dump(obj), encoding="utf-8")
        for method, batch in (("adam", 64), ("epie", 48), ("lsqml", 64)):
            self.assertEqual(self.plan(method, config=path)["parameters"]["batch_size"], batch)
            p = self.plan(
                method,
                "--batch-size",
                "32",
                "--epochs",
                "7",
                "--seed",
                "3",
                "--output-dir",
                str(self.tmp / method),
                config=path,
            )
            self.assertEqual([p["parameters"][k] for k in ("batch_size", "epochs", "seed")], [32, 7, 3])
            self.assertEqual(Path(p["output"]), (self.tmp / method).resolve())

    def test_venv_interpreter_path(self):
        # Do not dereference symlinks that determine the active Python environment.
        p = self.plan("epie", "--ptychi-python", sys.executable)
        self.assertEqual(Path(p["python"]), Path(sys.executable).absolute())

    def test_bad_flags(self):
        for bad in (
            ("adam", "--object-alpha", "0.1"),
            ("epie", "--batch-size", "4"),
            ("lsqml", "--seed", "-1"),
            ("adam", "--epochs", "0"),
        ):
            with self.assertRaises(ValueError):
                self.plan(*bad)

    def test_arrays(self):
        self.assertEqual(load_input(self.npz)[0].shape, (2, 2, 2))
        for field, value in (
            ("crop_positions", self.crop.astype(float)),
            ("crop_positions", np.array([[0, 0], [1, 2]])),
            ("scan_positions", self.crop + 0.2),
            ("measured_intensity", np.full((2, 2, 2), np.nan)),
        ):
            np.savez(self.npz, **{**self.arrays, field: value})
            with self.assertRaises((ValueError, FloatingPointError)):
                load_input(self.npz)

    def test_protection(self):
        self.npz.write_bytes(b"version https://git-lfs.github.com/spec/v1\n")
        with self.assertRaisesRegex(ValueError, "git lfs pull"):
            check_archive(self.npz)
        with self.assertRaises(FileExistsError):
            require_fresh(self.tmp)
        self.assertTrue(self.npz.exists())

    def test_reject_bad_config(self):
        path = self.tmp / "invalid.yaml"
        for key, field, value in (
            ("reconstruction", "iterations", True),
            ("reconstruction", "batch_size", 1.25),
            ("output", "checkpoint_every", 0),
            ("constraints", "probe_mask_k", {"enabled": True}),
        ):
            obj = yaml.safe_load(self.config.read_text(encoding="utf-8"))
            obj[key][field] = value
            path.write_text(yaml.safe_dump(obj), encoding="utf-8")
            with self.assertRaises(ValueError):
                self.plan("adam", config=path)

    def test_incomplete_run(self):
        from v8_common import RunRecord

        root = self.tmp / "incomplete"
        with self.assertRaisesRegex(RuntimeError, "Incomplete output"):
            with RunRecord(root, "adam", self.npz, {}, self.arrays["measured_intensity"], {}, "cpu"):
                pass
        self.assertEqual(json.loads((root / "run_info.json").read_text(encoding="utf-8"))["status"], "failed")
        with self.assertRaises(FileExistsError):
            require_fresh(root)

    def test_metrics(self):
        # Identical objects up to global phase, in each supported on-disk layout.
        cmd = ["--npz", str(self.npz), "--allow-legacy"]
        for name in ("adam", "epie", "lsqml"):
            path = self.tmp / name
            cmd.extend(["--" + name, str(path)])
            path.mkdir()
            if name == "adam":
                (path / "final").mkdir()
                np.save(path / "final/object_complex.npy", self.gt * 1j)
                (path / "final/summary.json").write_text('{"selected_iteration":2,"iterations_run":2}')
            else:
                np.save(path / "object_final.npy", self.gt[None] * 1j)
                (path / "run_summary.json").write_text('{"epochs":2}')
        for dataset in "ABCD":
            out = self.tmp / dataset
            args = cmd + ["--dataset", dataset, "--output", str(out)]
            if dataset == "D":
                with self.assertRaisesRegex(ValueError, "mask"):
                    evaluate(args)
                np.save(self.tmp / "mask.npy", np.eye(3))
                args += ["--mask", str(self.tmp / "mask.npy")]
            with redirect_stdout(io.StringIO()):
                evaluate(args)
            rows = json.loads((out / "metrics.json").read_text(encoding="utf-8"))["results"]
            self.assertEqual(len(rows), 3)
            for row in rows:
                self.assertLess(row["complex_nrmse"], 1e-6)
                self.assertEqual(row["roi_pixels"], 3 if dataset == "D" else 7)
                if dataset == "D":
                    self.assertAlmostEqual(row["amplitude_correlation"], 1.0)


if __name__ == "__main__":
    unittest.main()

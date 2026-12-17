"""Shared input checks and run provenance for the three V8 entry points."""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from importlib import metadata as packages
from pathlib import Path

import numpy as np

VERSION = "v0.8.5"
ROOT = Path(__file__).resolve().parent


def positive_int(value, key, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{key} must be an integer >= {minimum}, got {value!r}")
    return value


def number(value, key, minimum=None):
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError(f"{key} must be finite, got {value!r}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{key} must be >= {minimum}")
    return float(value)


def check_parameters(p, method):
    for name in ("epochs", "batch_size", "modes"):
        positive_int(p[name], name)
    if positive_int(p["seed"], "seed", 0) >= 2**32:
        raise ValueError("seed must be < 2**32")
    number(p["probe_c10_a"], "probe_c10_a")
    power = number(p["probe_mode_init_power"], "probe_mode_init_power", 0)
    if p["modes"] > 1 and power == 0:
        raise ValueError("Multiple modes require a positive probe_mode_init_power.")
    if method == "epie":
        positive_int(p["batch_size"], "ePIE benchmark batch_size", 16)
        for name in ("object_alpha", "probe_alpha"):
            number(p[name], name, 0)
    if method == "lsqml":
        for name in ("gaussian_noise_std", "optimal_step_size_scaler"):
            if number(p[name], name, 0) == 0:
                raise ValueError(f"{name} must be positive")


def check_adam(config):
    recon = config["reconstruction"]
    out = config["output"]
    check_parameters(
        {
            "epochs": recon["iterations"],
            "batch_size": recon["batch_size"],
            "modes": recon["n_modes"],
            "seed": config["project"].get("seed", 0),
            "probe_c10_a": recon.get("probe_C10_angstrom", 0.0),
            "probe_mode_init_power": recon.get("probe_mode_init_power", 0.02),
        },
        "adam",
    )
    for key in ("probe_kv", "probe_conv_angle_mrad"):
        if number(recon[key], key, 0) <= 0:
            raise ValueError(f"{key} must be positive")
    for name in ("save_every", "checkpoint_every"):
        positive_int(out[name], name)
    positive_int(out.get("forward_summary_scans", 3), "forward_summary_scans", 0)
    for name in ("lr_obja", "lr_objp", "lr_probe", "lr_probe_pos_shifts"):
        number(recon[name], name, 0)
    loss = recon["data_loss"]
    weights = [
        number(loss.get(name, default), name, 0)
        for name, default in (("amplitude_weight", 0), ("intensity_weight", 1))
    ]
    if not any(weights):
        raise ValueError("At least one data loss weight must be positive.")
    for name in ("shuffle", "optimize_positions"):
        if name in recon and type(recon[name]) is not bool:
            raise ValueError(f"{name} must be true or false")
    for key, item in config.get("constraints", {}).items():
        if type(item.get("enabled", False)) is not bool:
            raise ValueError("enabled flags must use YAML true or false")
        if item.get("enabled", False):
            if key == "probe_mask_k":
                raise ValueError("constraints.probe_mask_k has no implementation. Leave it disabled.")
            positive_int(item.get("step", 1), key + ".step")
    for name, item in config.get("regularization", {}).items():
        if type(item.get("enabled", False)) is not bool:
            raise ValueError("enabled flags must use YAML true or false")
        if item.get("enabled", False):
            positive_int(item.get("start_iter", 1), name + ".start_iter")


def check_archive(path):
    path = Path(path)
    with path.open("rb") as stream:
        if stream.read(100).startswith(b"version https://git-lfs.github.com/spec/v1"):
            raise ValueError(f"{path.name} is a Git LFS pointer. Run git lfs pull in the repository.")
    if not zipfile.is_zipfile(path):
        raise ValueError(f"Invalid NPZ archive: {path}")


def finite_arrays(**arrays):
    for key, value in arrays.items():
        if not np.size(value) or not np.isfinite(value).all():
            raise FloatingPointError(f"{key} is empty or contains NaN/Inf.")


def load_input(path, *, baseline=False, expected=None):
    """Load once in the execution process. Validate coordinates before centring."""
    check_archive(path)
    expected = expected or {}
    with np.load(path, allow_pickle=False) as data:
        required = {"metadata_json", "measured_intensity", "scan_positions"}
        if baseline:
            required.add("ground_truth_object")
        else:
            required.update(("crop_positions", "probe_pos_shifts"))
        missing = required.difference(data.files)
        if missing:
            raise ValueError(f"{path} lacks {sorted(missing)}")
        raw = data["metadata_json"].item()
        meta = json.loads(raw)
        if not isinstance(meta, dict):
            raise ValueError("metadata_json must store a JSON object.")
        measured = data["measured_intensity"]
        if measured.ndim != 3 or measured.dtype.kind not in "fiu":
            raise ValueError("measured_intensity must be real [N,H,W].")
        measured = measured.astype(np.float32, copy=False)
        n, h, w = measured.shape
        if h != w or tuple(expected.get("detector_shape", [h, w])) != (h, w):
            raise ValueError(f"Detector must be square and match the YAML. NPZ has {(h, w)}")
        positions = data["scan_positions"]
        if positions.shape != (n, 2) or positions.dtype.kind not in "fiu":
            raise ValueError("scan_positions must be real [N,2] in [y,x] order.")
        positions = positions.astype(np.float32, copy=False)
        finite_arrays(measured_intensity=measured, scan_positions=positions)
        if measured.min() < 0 or measured.max() <= 0:
            raise ValueError("Expected nonnegative diffraction data with nonzero signal.")
        shape = meta["recommended_object_shape"]
        if len(shape) != 2 or any(positive_int(v, "object dimension") < h for v in shape):
            raise ValueError("Object must contain at least one complete detector-sized patch.")
        for field in ("dx_angstrom_per_object_pixel", "incident_probe_power"):
            if field == "incident_probe_power" and field not in meta:
                continue
            if number(meta[field], field, 0) == 0:
                raise ValueError(f"{field} must be positive")
        for key, default in (("probe_kv", 80.0), ("probe_conv_angle_mrad", 24.9)):
            actual = number(meta.get(key, default if baseline else expected.get(key, default)), key, 0)
            if not actual or (
                key in expected and not math.isclose(actual, number(expected[key], key), rel_tol=1e-6)
            ):
                raise ValueError(f"{key} mismatch or invalid value: input={actual}, YAML={expected.get(key)}")
        crops = shifts = None
        if "crop_positions" in data.files or "probe_pos_shifts" in data.files:
            if not {"crop_positions", "probe_pos_shifts"}.issubset(data.files):
                raise ValueError("Provide crop_positions and probe_pos_shifts together.")
            crops = data["crop_positions"]
            shifts = data["probe_pos_shifts"]
            if crops.dtype.kind not in "iu" or crops.shape != (n, 2):
                raise ValueError("crop_positions must have integer dtype and shape [N,2].")
            if shifts.shape != (n, 2) or shifts.dtype.kind not in "fiu":
                raise ValueError("probe_pos_shifts must be real [N,2].")
            shifts = shifts.astype(np.float32, copy=False)
            finite_arrays(probe_pos_shifts=shifts)
            if np.any(crops < 0) or np.any(crops > np.asarray(shape) - [h, w]):
                raise ValueError("A crop lies outside the object canvas.")
            crops = crops.astype(np.int64, copy=False)
            diff = np.abs(positions - (crops + shifts))
            if diff.max() > 1e-4:
                i, j = np.unravel_index(diff.argmax(), diff.shape)
                raise ValueError(f"Coordinate mismatch at scan {i}, axis {j}: {diff[i, j]:.7g} px")
        gt = data["ground_truth_object"] if baseline else None
        if not baseline:
            for field in ("fitRBF_px", "scan_step_object_pixels", "pos_scan_rand_std_px"):
                if field not in meta:
                    raise ValueError(f"Adam requires metadata.{field}")
                number(meta[field], field, 0)
        if baseline:
            finite_arrays(ground_truth_object=gt)
            if gt.shape not in (tuple(shape), (1, *shape)):
                raise ValueError("GT dimensions differ from recommended_object_shape.")
            gt = gt.astype(np.complex64, copy=False)
    return measured, positions, crops, shifts, meta, gt


def require_fresh(path):
    path = Path(path)
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(f"Output must be new or empty: {path}. Choose another --output-dir.")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git(*args):
    if not (ROOT / ".git").exists():
        return None
    try:
        return subprocess.check_output(
            ["git", *args], cwd=ROOT, timeout=8, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return None


def _pkg(name):
    try:
        return packages.version(name)
    except packages.PackageNotFoundError:
        return None


def check_results(root, method):
    adam = method == "adam"
    required = (
        [
            "final/object_complex.npy",
            "final/probe.npy",
            "final/summary.json",
            "timing_summary.json",
            "history.csv",
        ]
        if adam
        else ["object_final.npy", "probe_final.npy", "run_summary.json", "settings.json"]
    )
    for name in required:
        path = Path(root) / name
        if not path.is_file() or not path.stat().st_size:
            raise RuntimeError(f"Incomplete output: {path}")
        if path.suffix == ".json":
            obj = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(obj, dict):
                raise ValueError(f"Invalid summary in {name}")
    timing = "timing_summary.json" if adam else "run_summary.json"
    summary = json.loads((Path(root) / timing).read_text(encoding="utf-8"))
    for key in (
        ["reconstruction_core_seconds", "reconstruction_wall_seconds"] if adam else ["elapsed_seconds"]
    ):
        number(summary[key], key, 0)
    return summary


class RunRecord:
    """Claim a fresh directory and mark completion only after file checks."""

    def __init__(self, root, method, prepared, params, measured, meta, device, launch=None):
        import torch

        self.root = Path(root)
        self.method = method
        self.path = self.root / "run_info.json"
        self.launch = launch or {}
        dirty = _git("status", "--porcelain")
        gpu = torch.cuda.get_device_name(0) if str(device).startswith("cuda") else None
        self.info = dict(
            platform_version=VERSION,
            method=method,
            status="running",
            started_utc=datetime.now(timezone.utc).isoformat(),
            git_commit=_git("rev-parse", "HEAD"),
            git_dirty=None if dirty is None else bool(dirty),
            python=platform.python_version(),
            interpreter=sys.executable,
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
            gpu=gpu,
            device=str(device),
            ptychi=_pkg("ptychi"),
            numpy=np.__version__,
            argv=sys.argv,
            launcher_argv=self.launch.get("argv"),
            dataset=meta.get("dataset_name") or Path(prepared).stem,
            input_file=str(Path(prepared).resolve()),
            input_sha256=sha256(prepared),
            patterns=len(measured),
            detector_shape=list(measured.shape[1:]),
            dtype=str(measured.dtype),
            parameters=params,
            time_unit="s",
            output_dir=str(self.root.resolve()),
        )

    def _write(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.info, indent=2, allow_nan=False), encoding="utf-8")
        os.replace(tmp, self.path)

    def __enter__(self):
        require_fresh(self.root)
        self.root.mkdir(parents=True, exist_ok=True)
        with self.path.open("x", encoding="utf-8") as f:
            json.dump(self.info, f, indent=2, allow_nan=False)
        if self.launch.get("config"):
            source = Path(self.launch["config"])
            content = source.read_bytes()
            if hashlib.sha256(content).hexdigest() != self.launch["config_sha256"]:
                self.info["status"] = "failed"
                self._write()
                raise RuntimeError("Configuration changed during launch.")
            (self.root / "config_snapshot.yaml").write_bytes(content)
            self.info.update(config_source=str(source), config_sha256=self.launch["config_sha256"])
            self._write()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.info["finished_utc"] = datetime.now(timezone.utc).isoformat()
        self.info["status"] = "failed"
        try:
            if exc is None:
                summary = check_results(self.root, self.method)
                self.info["timing"] = {k: v for k, v in summary.items() if k.endswith(("_scope", "_seconds"))}
                self.info["status"] = "complete"
            else:
                self.info["error_type"] = exc_type.__name__
        finally:
            self._write()
        return False

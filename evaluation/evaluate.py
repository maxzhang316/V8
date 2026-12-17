"""Evaluate saved objects using a common reference and a single ROI per dataset.

The A-C coverage, weighting, phase alignment and error definitions follow the
archived recompute_abc_rmse.py. D requires an explicit reference ROI.
Run from a checkout with python evaluation/evaluate.py --help.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Dict, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from v8_common import VERSION, check_archive, finite_arrays, sha256  # noqa: E402

DATASETS = {
    "A": "abtem_dataset_a_v8.npz",
    "B": "abtem_dataset_b_pc_v8.npz",
    "C": "abtem_dataset_c_pc_noise_v8.npz",
    "D": "abtem_graphene_complex_v8.npz",
}
OBJECTS = {"adam": "final/object_complex.npy", "epie": "object_final.npy", "lsqml": "object_final.npy"}


def object_plane(value, name):
    array = np.asarray(value)
    if array.ndim == 3 and array.shape[0] == 1:
        array = array[0]
    if array.ndim != 2 or not np.iscomplexobj(array):
        raise ValueError(f"{name} must be complex [H,W] or [1,H,W], got {array.shape} {array.dtype}")
    array = array.astype(np.complex64, copy=False)
    finite_arrays(**{name: array})
    return array


def get_probe_intensity(data: Dict[str, np.ndarray]) -> np.ndarray:
    if "ground_truth_probe" not in data:
        raise KeyError("ground_truth_probe is required to construct the illumination coverage map.")

    probe = np.asarray(data["ground_truth_probe"])

    if probe.ndim == 2:
        probe = probe[None, ...]

    if probe.ndim != 3:
        raise ValueError(f"ground_truth_probe must have shape [M,H,W] or [H,W], got {probe.shape}")

    mode_intensity = np.abs(probe) ** 2

    if "probe_mode_weights" in data:
        weights = np.asarray(data["probe_mode_weights"], dtype=np.float64).reshape(-1)

        if len(weights) == probe.shape[0]:
            weights = np.clip(weights, 0.0, None)
            s = float(np.sum(weights))

            if s > 0:
                weights = weights / s
                return np.sum(
                    mode_intensity * weights[:, None, None],
                    axis=0,
                )

    # Fallback: if explicit weights do not match, use the power already present
    # in each stored complex probe mode.
    return np.sum(mode_intensity, axis=0)


def build_coverage_map(
    data: Dict[str, np.ndarray],
    object_shape: Tuple[int, int],
) -> np.ndarray:
    """
    Build relative illumination coverage on the object plane.

    V8 crop_positions are [y, x] coordinates of the top-left corner of each
    illuminated object patch.
    """
    if "crop_positions" in data:
        crops = np.asarray(data["crop_positions"], dtype=np.int64)
    elif "scan_positions" in data:
        crops = np.rint(np.asarray(data["scan_positions"], dtype=np.float64)).astype(np.int64)
    else:
        raise KeyError("Need crop_positions or scan_positions to build the coverage map.")

    if crops.ndim != 2 or crops.shape[1] != 2:
        raise ValueError(f"Invalid crop position shape: {crops.shape}")

    probe_intensity = np.asarray(get_probe_intensity(data), dtype=np.float64)
    ph, pw = probe_intensity.shape
    oh, ow = object_shape

    coverage = np.zeros((oh, ow), dtype=np.float64)

    for y, x in crops:
        y = int(y)
        x = int(x)

        y0 = max(y, 0)
        x0 = max(x, 0)
        y1 = min(y + ph, oh)
        x1 = min(x + pw, ow)

        if y0 >= y1 or x0 >= x1:
            continue

        py0 = y0 - y
        px0 = x0 - x
        py1 = py0 + (y1 - y0)
        px1 = px0 + (x1 - x0)

        coverage[y0:y1, x0:x1] += probe_intensity[py0:py1, px0:px1]

    max_cov = float(np.max(coverage))

    if max_cov <= 0:
        raise RuntimeError("Coverage map is zero everywhere.")

    return coverage / max_cov


def phase_align(
    reconstructed: np.ndarray,
    ground_truth: np.ndarray,
    mask: np.ndarray,
) -> Tuple[np.ndarray, float]:
    """
    Remove only one constant global phase offset.

    No amplitude scaling is performed.
    """
    overlap = np.sum(
        reconstructed[mask] * np.conj(ground_truth[mask]),
        dtype=np.complex128,
    )

    delta_phase = float(np.angle(overlap))

    aligned = reconstructed * np.exp(-1j * delta_phase)

    return aligned, delta_phase


def compute_metrics(
    reconstructed: np.ndarray,
    ground_truth: np.ndarray,
    mask: np.ndarray,
) -> Dict[str, float]:
    aligned, delta_phase = phase_align(
        reconstructed,
        ground_truth,
        mask,
    )

    amp_rec = np.abs(reconstructed)
    amp_gt = np.abs(ground_truth)

    amp_error = amp_rec[mask] - amp_gt[mask]

    # Wrapped phase error in [-pi, pi]
    phase_error = np.angle(aligned[mask] * np.conj(ground_truth[mask]))

    complex_error = aligned[mask] - ground_truth[mask]

    amplitude_rmse = float(np.sqrt(np.mean(np.square(amp_error), dtype=np.float64)))

    phase_rmse = float(np.sqrt(np.mean(np.square(phase_error), dtype=np.float64)))

    denominator = float(np.linalg.norm(ground_truth[mask].ravel()))

    if denominator == 0:
        raise ZeroDivisionError("GT complex-object norm is zero inside ROI.")

    complex_nrmse = float(np.linalg.norm(complex_error.ravel()) / denominator)

    return {
        "n_pixels": int(np.count_nonzero(mask)),
        "global_phase_offset_rad": delta_phase,
        "amplitude_rmse": amplitude_rmse,
        "phase_rmse_rad": phase_rmse,
        "complex_nrmse": complex_nrmse,
    }


def region(label, data, shape, path):
    if path:
        value = np.load(path, allow_pickle=False)
        if not isinstance(value, np.ndarray) or value.shape != shape or not np.isin(value, [0, 1]).all():
            raise ValueError("Use a binary .npy mask on the original GT grid.")
        mask = value.astype(bool)
        source = str(path.resolve())
    elif label == "D":
        raise ValueError("Dataset D needs --mask path/to/original_D_mask.npy. No A-C fallback.")
    else:
        coverage = build_coverage_map(data, shape)
        finite_arrays(coverage=coverage)
        mask = coverage >= 0.10
        source = "ABC_integer_crop_relative_coverage_ge_0.10"
    if not mask.any():
        raise ValueError("The evaluation ROI is empty.")
    return mask, source


def get_result(method, root, input_hash, allow_legacy):
    info_path = root / "run_info.json"
    if info_path.is_file():
        info = json.loads(info_path.read_text(encoding="utf-8"))
        if info.get("status") != "complete" or info.get("method") != method:
            raise ValueError(f"Wrong method or incomplete run: {root}")
        if info.get("input_sha256") != input_hash:
            raise ValueError(f"Dataset SHA-256 differs for {root}")
    elif allow_legacy:
        info = {}
    else:
        raise ValueError(f"No run_info.json in {root}. Check provenance before using --allow-legacy.")
    summary_file = "final/summary.json" if method == "adam" else "run_summary.json"
    summary = json.loads((root / summary_file).read_text(encoding="utf-8"))
    if method == "adam":
        iteration = summary["selected_iteration"]
        if iteration != summary["iterations_run"]:
            raise ValueError("Expected the final updated object. Best-state restoration was used.")
    else:
        iteration = summary["epochs"]
        identifier = summary.get("method")
        if identifier and method not in identifier.lower():
            raise ValueError(f"Method mismatch in {root}")
    if type(iteration) is not int or iteration <= 0:
        raise ValueError(f"Invalid pass count in {root}")
    objfile = root / OBJECTS[method]
    obj = object_plane(np.load(objfile, allow_pickle=False), str(objfile))
    return (
        obj,
        iteration,
        {
            "object": str(objfile.resolve()),
            "object_sha256": sha256(objfile),
            "verified_input_hash": bool(info),
            "run_version": info.get("platform_version"),
            "commit": info.get("git_commit"),
            "summary": str((root / summary_file).resolve()),
        },
    )


def evaluate(args):
    label = args.dataset
    path = args.npz or ROOT / "data" / DATASETS[label]
    roots = {k: getattr(args, k) for k in OBJECTS if getattr(args, k)}
    if not roots:
        raise ValueError("Specify at least one of --adam, --epie or --lsqml.")
    if len({p.resolve() for p in roots.values()}) != len(roots):
        raise ValueError("Every method needs its own run directory.")
    if args.output.exists():
        raise FileExistsError(f"Select a new metrics directory: {args.output}")
    for key, name in DATASETS.items():
        if path.name.lower() == name.lower() and key != label:
            raise ValueError(f"The supplied NPZ filename is for {key}, not {label}.")
    check_archive(path)
    with np.load(path, allow_pickle=False) as src:
        gt = object_plane(src["ground_truth_object"], "ground_truth_object")
        data = {
            k: src[k]
            for k in ("ground_truth_probe", "probe_mode_weights", "crop_positions", "scan_positions")
            if k in src.files and not args.mask
        }
    mask, source = region(label, data, gt.shape, args.mask)
    input_hash = sha256(path)
    report = dict(
        evaluator_version=VERSION,
        input=str(path.resolve()),
        input_sha256=input_hash,
        dataset=label,
        roi_source=source,
        roi_pixels=int(mask.sum()),
        alignment="single global phase only",
        runs={},
    )
    rows = []
    for method, root in roots.items():
        obj, passes, provenance = get_result(method, root, input_hash, args.allow_legacy)
        if obj.shape != gt.shape:
            raise ValueError(f"{method} shape {obj.shape} differs from GT {gt.shape}. No automatic crop.")
        if rows and passes != rows[0]["pass"]:
            raise ValueError("Compared objects must have the same pass count.")
        metrics = compute_metrics(obj, gt, mask)
        corr = None
        if label == "D":
            a = np.abs(obj[mask]).astype(np.float64)
            b = np.abs(gt[mask]).astype(np.float64)
            if np.ptp(a) and np.ptp(b):
                corr = float(np.corrcoef(a, b)[0, 1])
        rows.append(
            {
                "dataset": label,
                "method": method,
                "pass": passes,
                "roi_pixels": metrics.pop("n_pixels"),
                **metrics,
                "amplitude_correlation": corr,
            }
        )
        report["runs"][method] = provenance
    report["results"] = rows
    json.dumps(report, allow_nan=False)
    args.output.mkdir(parents=True, exist_ok=False)
    np.save(args.output / "roi.npy", mask, allow_pickle=False)
    report["roi_sha256"] = sha256(args.output / "roi.npy")
    with (args.output / "metrics.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(rows, indent=2))
    print("Saved metrics and ROI in", args.output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--npz", type=Path, help="Override the repository dataset path.")
    for key in OBJECTS:
        parser.add_argument("--" + key, type=Path, help="Run directory containing " + OBJECTS[key])
    parser.add_argument("--mask", type=Path, help="Original binary .npy mask. Required for D.")
    parser.add_argument(
        "--allow-legacy", action="store_true", help="Permit older runs without run_info.json."
    )
    parser.add_argument("--output", type=Path, required=True, help="New metrics directory.")
    evaluate(parser.parse_args(argv))


if __name__ == "__main__":
    main()

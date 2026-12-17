"""Unified V8 platform entry point: Adam (default), Pty-Chi ePIE, Pty-Chi LSQML.

The existing Adam implementation and its YAML schema are left unchanged. The
Pty-Chi baselines are launched as separate Python processes so an existing
validated Pty-Chi environment may be used without changing the V8 environment.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

import yaml

from v8_common import (
    VERSION,
    check_adam,
    check_archive,
    check_parameters,
    check_results,
    require_fresh,
    sha256,
)


METHODS = ("adam", "epie", "lsqml")
BENCHMARK_RUNNERS = {
    "epie": "run_ptychi_epie_v8.py",
    "lsqml": "run_ptychi_lsqml_v8.py",
}


def load_config(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must be a YAML mapping: {path}")
    return config


def _resolve_path(value: str | Path, config_path: Path) -> Path:
    path = Path(value).expanduser()
    return (config_path.parent / path).resolve()


def _existing_path(value: str | Path, config_path: Path, purpose: str) -> Path:
    path = _resolve_path(value, config_path)
    if not path.is_file():
        raise FileNotFoundError(f"{purpose} not found: {path}")
    return path


def _optional_ptychi_settings(config: dict) -> dict:
    integrations = config.get("integrations", {})
    if not isinstance(integrations, dict):
        raise ValueError("'integrations' must be a YAML mapping")
    settings = integrations.get("ptychi", {})
    if not isinstance(settings, dict):
        raise ValueError("'integrations.ptychi' must be a YAML mapping")
    return settings


def _select_method(specified_method: str | None, interactive: bool) -> str:
    # Default is always Adam when --method is not provided, regardless of YAML.
    chosen = (specified_method or "adam").lower().strip()
    if chosen not in METHODS:
        raise ValueError(f"Unknown method {chosen!r}; use one of: {', '.join(METHODS)}")
    if not interactive:
        return chosen

    print("\nChoose reconstruction method:")
    print("  1. Adam (V8, default)")
    print("  2. ePIE (Pty-Chi)")
    print("  3. LSQML (Pty-Chi)")
    answer = input("Method [Enter=Adam]: ").strip().lower()
    result = {"": "adam", "1": "adam", "2": "epie", "3": "lsqml"}.get(answer, answer)
    if result not in METHODS:
        raise ValueError(f"Unknown selection {answer!r}; choose 1, 2, 3 or press Enter")
    return result


def _validate_benchmark_npz(prepared: Path) -> None:
    """These *existing* Pty-Chi runners require synthetic GT: fail clearly here."""
    required = {"measured_intensity", "scan_positions", "ground_truth_object", "metadata_json"}
    check_archive(prepared)
    with zipfile.ZipFile(prepared) as archive:
        fields = {Path(name).stem for name in archive.namelist() if name.endswith(".npy")}
    missing = required - fields
    if missing:
        raise ValueError(
            f"The existing Pty-Chi synthetic benchmark runners require {sorted(missing)} "
            f"in {prepared.name}. For real datasets without GT, the runners must be "
            "extended to support optional ground_truth_object first."
        )


def _runner_script(method: str, args: argparse.Namespace, config: dict, config_path: Path) -> Path:
    settings = _optional_ptychi_settings(config)
    override = getattr(args, f"{method}_runner")
    configured = settings.get(f"{method}_script")
    if override or configured:
        return _existing_path(
            Path(override).expanduser().resolve() if override else configured, config_path, f"{method} runner"
        )

    dirname = args.ptychi_runner_dir or settings.get("runner_dir")
    if dirname:
        directory = (
            Path(dirname).expanduser().resolve()
            if args.ptychi_runner_dir
            else _resolve_path(dirname, config_path)
        )
        return _existing_path(directory / BENCHMARK_RUNNERS[method], config_path, f"{method} runner")

    here = Path(__file__).resolve().parent
    candidates = [
        here / "engines" / "ptychi" / BENCHMARK_RUNNERS[method],
        here / BENCHMARK_RUNNERS[method],  # backward-compatible legacy location
        here.parent / "ptychi_benchmark" / BENCHMARK_RUNNERS[method],
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Cannot find {BENCHMARK_RUNNERS[method]}. Place it under "
        "engines/ptychi/, or specify --epie-runner/--lsqml-runner."
    )


def _ptychi_python(args: argparse.Namespace, config: dict, config_path: Path) -> Path:
    settings = _optional_ptychi_settings(config)
    # Resolving a venv's python symlink can silently switch to the system interpreter.
    value = args.ptychi_python or settings.get("python") or os.environ.get("PTYCHI_PYTHON") or sys.executable
    base = config_path.parent if not args.ptychi_python and settings.get("python") else Path.cwd()
    executable = (base / Path(value).expanduser()).absolute()
    if not executable.is_file():
        raise FileNotFoundError(f"Pty-Chi Python interpreter not found: {executable}")
    return executable


SHARED = {
    "epochs": "iterations",
    "batch_size": "batch_size",
    "modes": "n_modes",
    "probe_mode_init_power": "probe_mode_init_power",
    "probe_c10_a": "probe_C10_angstrom",
}
SPECIFIC = {
    "adam": {},
    "epie": {"object_alpha": 0.1, "probe_alpha": 0.1},
    "lsqml": {"gaussian_noise_std": 0.5, "optimal_step_size_scaler": 0.9},
}


def resolve_options(config, args, method, config_path):
    allowed = set(SHARED) | {"seed", "output_dir"} | set(SPECIFIC[method])
    if method != "adam":
        allowed.update(["ptychi_python", "ptychi_runner_dir", method + "_runner"])
    for key, value in vars(args).items():
        if (
            key not in allowed | {"config", "method", "command", "interactive", "show_settings"}
            and value is not None
        ):
            raise ValueError(f"--{key.replace('_', '-')} does not apply to {method}")
    data, recon = config["data"], config["reconstruction"]
    methods = config.get("methods", {})
    if not isinstance(methods, dict):
        raise ValueError("methods must be a mapping")
    per = methods.get(method, {})
    defaults = dict(
        epochs=200,
        batch_size=100,
        modes=1,
        probe_mode_init_power=0.02,
        probe_c10_a=0.0,
        seed=0,
        **SPECIFIC[method],
    )
    if not isinstance(per, dict) or set(per) - set(defaults):
        raise ValueError(f"Unexpected methods.{method} keys. Choose from {list(defaults)}")
    values = {}
    for key, default in defaults.items():
        base = (
            config["project"].get("seed", 0)
            if key == "seed"
            else (recon.get(SHARED[key], default) if key in SHARED else default)
        )
        cli = getattr(args, key)
        values[key] = cli if cli is not None else per.get(key, base)
    check_parameters(values, method)
    data["prepared_npz_path"] = str(_resolve_path(data["prepared_npz_path"], config_path))
    out = config["output"]
    target = _resolve_path(out["reconstruction_dir"], config_path)
    if args.output_dir:
        target = Path(args.output_dir).expanduser().resolve()
    elif method != "adam":
        target = target.with_name(target.name + "_" + method)
    out["reconstruction_dir"] = str(target)
    if method == "adam":
        for key, field in SHARED.items():
            recon[field] = values[key]
        config["project"]["seed"] = values["seed"]
        check_adam(config)
    elif config["project"].get("device", "cuda") == "cpu":
        raise ValueError("The built-in Pty-Chi runners require CUDA. Select a CUDA configuration.")
    return values


def run_ptychi_method(method, plan, launch):
    prepared = Path(plan["input"])
    _validate_benchmark_npz(prepared)
    output_dir = Path(plan["output"])
    runner = Path(plan["runner"])
    command = [plan["python"], str(runner), "--prepared", str(prepared), "--output", str(output_dir)]
    for key, value in plan["parameters"].items():
        flag = "probe-c10-A" if key == "probe_c10_a" else key.replace("_", "-")
        command.extend(["--" + flag, str(value)])
    env = os.environ.copy()
    env["PYTHONNOUSERSITE"] = "1"
    env["V8_LAUNCH_INFO"] = json.dumps(launch)
    subprocess.run(command, cwd=str(runner.parent), env=env, check=True)
    summary = check_results(output_dir, method)
    return {
        "method": method,
        "prepared_path": str(prepared),
        "output_dir": str(output_dir),
        "run_summary": str(output_dir / "run_summary.json"),
        "reconstruction_seconds": summary["elapsed_seconds"],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=f"Ptychography Platform {VERSION}: Adam / ePIE / LSQML")
    parser.add_argument("command", choices=["prepare", "demo", "reconstruct"])
    parser.add_argument("--config", help="YAML path, required for prepare and reconstruct")
    parser.add_argument(
        "--show-settings", action="store_true", help="Print resolved reconstruction settings and exit"
    )
    parser.add_argument("--version", action="version", version=VERSION)
    parser.add_argument(
        "--method",
        choices=METHODS,
        default=None,
        help="Reconstruction method (default: Adam).",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Show a method selection menu; Enter chooses Adam.",
    )
    parser.add_argument("--ptychi-python", help="Python executable with installed Pty-Chi")
    parser.add_argument("--ptychi-runner-dir", help="Directory containing existing Pty-Chi runner scripts")
    parser.add_argument("--epie-runner", help="Explicit path to existing ePIE runner")
    parser.add_argument("--lsqml-runner", help="Explicit path to existing LSQML runner")
    parser.add_argument("--output-dir", help="Override output directory (all methods)")
    parser.add_argument("--epochs", type=int, help="Override full passes for all methods")
    parser.add_argument("--batch-size", type=int, help="Override batch size for all methods")
    parser.add_argument("--modes", type=int, help="Override probe modes for all methods")
    parser.add_argument("--seed", type=int, help="Override random seed for all methods")
    parser.add_argument("--probe-mode-init-power", type=float, help="Secondary-mode initial power")
    parser.add_argument("--probe-c10-a", type=float, help="Probe defocus in angstroms")
    parser.add_argument("--object-alpha", type=float, help="ePIE object update alpha")
    parser.add_argument("--probe-alpha", type=float, help="ePIE probe update alpha")
    parser.add_argument("--gaussian-noise-std", type=float, help="LSQML Gaussian noise std")
    parser.add_argument("--optimal-step-size-scaler", type=float, help="LSQML step scaler")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command != "reconstruct":
        for key, val in vars(args).items():
            if key not in {"command", "config"} and val is not None and val is not False:
                parser.error(f"--{key.replace('_', '-')} is only supported for reconstruct")
    if args.command != "demo" and not args.config:
        parser.error(
            "Specify --config PATH. Study YAMLs support reconstruct. Use a raw-data YAML for prepare."
        )
    config_path = Path(args.config).expanduser().resolve() if args.config else None
    digest = sha256(config_path) if config_path else None
    config = load_config(config_path) if config_path else {"project": {"device": "cpu"}}
    if args.command == "demo":
        from reconstruction import run_synthetic_demo

        run_synthetic_demo(config)
        return
    if args.command == "prepare":
        from experimental_data import prepare_experimental_data

        data = config["data"]
        for key in ("raw_path", "raw_mat_path", "source_path", "inspection_output_dir", "prepared_npz_path"):
            if data.get(key):
                data[key] = str(_resolve_path(data[key], config_path))
        result = prepare_experimental_data(config)
        print(f"{VERSION} data preparation complete.", result)
        return
    method = _select_method(args.method, args.interactive)
    params = resolve_options(config, args, method, config_path)
    plan = {
        "version": VERSION,
        "method": method,
        "parameters": params,
        "input": config["data"]["prepared_npz_path"],
        "output": config["output"]["reconstruction_dir"],
        "python": sys.executable,
        "config": str(config_path),
    }
    if method != "adam":
        plan.update(
            python=str(_ptychi_python(args, config, config_path)),
            runner=str(_runner_script(method, args, config, config_path)),
        )
    print(json.dumps(plan, indent=2), flush=True)
    if args.show_settings:
        return
    require_fresh(plan["output"])
    check_archive(plan["input"])
    launch = {
        "config": str(config_path),
        "config_sha256": digest,
        "argv": sys.argv if argv is None else list(argv),
        "expected": {
            "detector_shape": config["forward"]["detector_shape"],
            **{
                k: config["reconstruction"][k]
                for k in ("probe_kv", "probe_conv_angle_mrad")
                if k in config["reconstruction"]
            },
        },
    }
    if method == "adam":
        from reconstruction import run_reconstruction

        result = run_reconstruction(config, launch=launch)
    else:
        result = run_ptychi_method(method, plan, launch)
    print(f"{VERSION} {method.upper()} reconstruction complete.")
    for key, value in result.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()

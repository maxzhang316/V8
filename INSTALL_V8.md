# Installing V8 v0.8.5

## CPU quick start

The [README](README.md#quick-start) includes the complete Windows and Linux commands. The small demo uses Python 3.12 and a CPU build of PyTorch 2.8.0. It needs neither Git LFS data nor Pty-Chi. From the repository root in that environment, run the following checks.

```powershell
python run_platform.py --version
python run_platform.py demo
python -m unittest discover -s tests -v
```

The demo prints five finite-value checks and exits with an error if any one fails. The tests build their own tiny inputs in temporary directories. They check parameter resolution, input checks, output protection and object evaluation. These are software checks.

## GPU study environments

The four study YAMLs request CUDA. Keep the working reconstruction environments if already available. The existing installation records describe the following two snapshots.

| Package | Adam snapshot | Pty-Chi snapshot |
| --- | --- | --- |
| PyTorch | 2.13.0+cu130 | 2.14.0+cu132 |
| torchvision | 0.28.0+cu130 | 0.29.0+cu132 |
| Pty-Chi | absent | 2.1.0 |
| NumPy | 2.4.6 | 2.4.6 |

These are historical package records. A specific experiment's environment should come from its own run record. The [combined requirements](requirements.txt) pin the cu132 builds. Treat this as an optional candidate for a separate environment. Wheel availability depends on the target system. The CPU installation is independent of this file.

The launch environment needs PyYAML and NumPy. Adam also needs PyTorch, SciPy, h5py and Matplotlib. Both Pty-Chi runners need a Python environment with Pty-Chi, PyTorch, NumPy and Matplotlib. A notebook also needs a Jupyter kernel. Precomputed inputs can be used without abTEM.

Check the activated Adam environment before starting a study run.

```powershell
python -m pip check
python -c "import torch, reconstruction; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
```

For a shared environment, run the following import check.

```powershell
python -c "from ptychi.api.task import PtychographyTask"
```

For separate environments, set the path to the actual Pty-Chi interpreter for this PowerShell session. Replace the example path with the path to the working interpreter.

```powershell
$env:PTYCHI_PYTHON = 'C:\path\to\ptychi\python.exe'
& $env:PTYCHI_PYTHON -m pip check
& $env:PTYCHI_PYTHON -c "import torch; from ptychi.api.task import PtychographyTask; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
python run_platform.py reconstruct --method epie --config config_abtem_b_v0.8.5_200pass_timed.yaml --show-settings
```

The interpreter selection order is the explicit `--ptychi-python` option, `integrations.ptychi.python` in the YAML, the `PTYCHI_PYTHON` environment variable and finally the current Python interpreter. Keep the venv path intact.

## Study data

Fetch the selected NPZ with Git LFS as shown in the [README](README.md#1-retrieve-the-data). The program stops early if it finds an LFS pointer, an incompatible input or a nonempty result directory. See the [protocol](docs/benchmark.md) for filenames, hashes, configuration precedence and timing definitions.

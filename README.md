# V8 v0.8.5 · 2D mixed-state electron ptychography

V8 reconstructs a specimen’s complex transmission function and the illuminating probe from overlapping 4D-STEM diffraction measurements. The single-slice forward model extracts object patches, applies fractional probe shifts and sums diffraction intensities over the probe modes.

The [command-line launcher](run_platform.py) supports three reconstruction methods.

| Method | Implementation |
| --- | --- |
| `adam` | V8 uses PyTorch automatic differentiation and accumulates gradients over a full scan before updating object amplitude, phase and probe modes. |
| `epie` | [Pty-Chi ePIE runner](engines/ptychi/run_ptychi_epie_v8.py) |
| `lsqml` | [Pty-Chi LSQML runner](engines/ptychi/run_ptychi_lsqml_v8.py) |

[Installation](INSTALL_V8.md) · [Benchmark settings and timing](docs/benchmark.md) · [Object evaluation](evaluation/README.md)

## Quick start

Run commands from the repository root. The first example checks the forward model and gradients on a CPU. It generates its own small tensors in memory, so you can skip the four large datasets until you need them.

### Windows PowerShell

Use a fresh folder and Python 3.12. If you already have a checkout, skip the first two commands.

```powershell
cmd /c "set GIT_LFS_SKIP_SMUDGE=1&& git clone https://github.com/maxzhang316/V8.git V8-check"
Set-Location V8-check
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
.\.venv\Scripts\python.exe -m pip install numpy==2.2.6 scipy==1.15.3 h5py==3.14.0 matplotlib==3.10.5 PyYAML==6.0.2
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe run_platform.py demo
```

### Linux x86-64

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/maxzhang316/V8.git V8-check
cd V8-check
python3.12 -m venv .venv
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
.venv/bin/python -m pip install numpy==2.2.6 scipy==1.15.3 h5py==3.14.0 matplotlib==3.10.5 PyYAML==6.0.2
.venv/bin/python -m pip check
.venv/bin/python run_platform.py demo
```

The demo should print five `True` values, covering the loss and gradients for amplitude, phase, probe and position. It does not perform a full reconstruction or write any output files.

## Datasets and configurations

The four prepared NPZ archives in [data](data) are tracked with Git LFS. Each YAML requests 200 full data passes, a nominal batch size of 100 and seed 0.

| ID | Synthetic specimen | Illumination and perturbation | Reconstructed modes | Configuration |
| --- | --- | --- | ---: | --- |
| A | MoS₂ | Coherent, clean | 1 | [Dataset A](config_abtem_a_v0.8.5_200pass_timed.yaml) |
| B | MoS₂ | Partially coherent, clean | 2 | [Dataset B](config_abtem_b_v0.8.5_200pass_timed.yaml) |
| C | MoS₂ | Partially coherent, weak noise and background | 2 | [Dataset C](config_abtem_c_v0.8.5_200pass_timed.yaml) |
| D | Graphene | Coherent, synthetic amplitude contrast | 1 | [Dataset D](config_abtem_graphene_complex_v0.8.5.yaml) |

## Reconstruct Dataset B

### 1. Retrieve the data

Install [Git LFS](https://git-lfs.com/), then download the two-mode example in your clone.

```powershell
git lfs install --local
git lfs pull --include="data/abtem_dataset_b_pc_v8.npz"
(Get-Item .\data\abtem_dataset_b_pc_v8.npz).Length
```

The original B archive is 205,202,408 bytes. A small text file beginning with `version https://git-lfs.github.com/spec/v1` is an LFS pointer. Use `git lfs pull` to fetch all four inputs.

### 2. Select the GPU environment

The four study configurations use CUDA. Activate a CUDA-enabled Python environment for the following commands. The CPU environment above is only for the demo. See [requirements.txt](requirements.txt) for the proposed combined GPU dependencies. The launcher also supports separate V8 and [Pty-Chi](https://github.com/AdvancedPhotonSource/pty-chi) environments.

```powershell
python -m pip check
python -c "import torch, reconstruction; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
```

For a shared environment, check that `python -c "from ptychi.api.task import PtychographyTask"` succeeds before running ePIE or LSQML. For a separate installation, append `--ptychi-python` followed by the quoted path to that environment’s Python executable to each Pty-Chi command.

### 3. Run one or more methods

Choose a new or empty directory for each run. Pass `--output-dir` to override the destination. Add `--show-settings` to preview the resolved parameters without running a reconstruction or loading the data.

```powershell
python run_platform.py reconstruct --config config_abtem_b_v0.8.5_200pass_timed.yaml --method adam
python run_platform.py reconstruct --config config_abtem_b_v0.8.5_200pass_timed.yaml --method epie
python run_platform.py reconstruct --config config_abtem_b_v0.8.5_200pass_timed.yaml --method lsqml
```

All three methods read the shared batch size. Command-line overrides take precedence over method-specific settings and shared YAML values. The built-in Pty-Chi runners require synthetic ground truth. The `prepare` command imports raw experimental data and requires a separate raw-data configuration.

### 4. Inspect the results

Each run writes `run_info.json`. A launch from YAML also saves `config_snapshot.yaml`. Use runs marked `complete` for evaluation. Adam uses the directory specified by `output.reconstruction_dir`. The two baseline directories append `_epie` and `_lsqml` respectively.

| Method | Object and probe | Run records |
| --- | --- | --- |
| Adam | `final/object_complex.npy`, `final/probe.npy` | `history.csv`, `final/summary.json`, `timing_summary.json` |
| ePIE and LSQML | `object_final.npy`, `probe_final.npy` | `settings.json`, `run_summary.json` |

For a visual check, open `final/final_reconstruction_summary.png` in the Adam output. The logged training loss precedes the update. The final object includes the update. Adam records core and loop wall time. Pty-Chi records elapsed time around `task.run()`. See [timing scopes](docs/benchmark.md#timing).

### 5. Evaluate the saved objects

After the three Dataset B commands above, run the following command from the repository root.

```powershell
python evaluation/evaluate.py --dataset B --adam outputs/DatasetB_PC_2mode_v0.8.5_200pass_Timed --epie outputs/DatasetB_PC_2mode_v0.8.5_200pass_Timed_epie --lsqml outputs/DatasetB_PC_2mode_v0.8.5_200pass_Timed_lsqml --output outputs/metrics_B
```

Supply only the methods you have run. Dataset D requires the original evaluation mask. Read [evaluation instructions](evaluation/README.md) before using historical outputs.

## Code guide

| File | Purpose |
| --- | --- |
| [v8_common.py](v8_common.py) | Check inputs, protect outputs and record run metadata |
| [experimental_data.py](experimental_data.py) | Prepare and load data |
| [forward_model.py](forward_model.py) | Calculate diffraction intensities |
| [reconstruction.py](reconstruction.py) | Initialise and optimise object and probe parameters |
| [constraints.py](constraints.py) | Apply reconstruction constraints |
| [output_manager.py](output_manager.py) | Save arrays, checkpoints, plots and histories |
| [Run_V8.ipynb](notebooks/Run_V8.ipynb) | Run the platform from a notebook |

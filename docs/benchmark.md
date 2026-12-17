# V8 v0.8.5 benchmark protocol

## Scope

A full pass visits the dataset once. The study presets request 200 passes, a nominal batch size of 100, seed 0 and fixed positions. The mode counts for A, B, C and D are 1, 2, 2 and 1. Each method uses its own update scheme. A pass through V8 accumulates gradients over all batches and takes one Adam step. The Pty-Chi solvers use their own update schedules.

## Prepared inputs

These are the existing Git LFS objects. The SHA-256 entries come from their LFS pointers. The input hash recorded at runtime is computed from the downloaded file.

| ID | Archive | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| A | [abtem_dataset_a_v8.npz](../data/abtem_dataset_a_v8.npz) | 222684004 | `80c6dbd344695c12a2763d737e29030721331f7bd0c75512b762f524dc3955d8` |
| B | [abtem_dataset_b_pc_v8.npz](../data/abtem_dataset_b_pc_v8.npz) | 205202408 | `e83bc31e87ca8761dc3c3b7a8945055f53cc17e8331b2d2ff9fae1cdffed336b` |
| C | [abtem_dataset_c_pc_noise_v8.npz](../data/abtem_dataset_c_pc_noise_v8.npz) | 200580880 | `f62f925bdad59b47434a20ebb2a91a897eada325bf1fbaf4f33ff166dc4bff0a` |
| D | [abtem_graphene_complex_v8.npz](../data/abtem_graphene_complex_v8.npz) | 204437523 | `ec138fca3341da59746b4a4a91f885a258e6fd76014f700051dc28ab7c563f40` |

A is coherent MoS₂, B adds partial coherence, C adds weak noise and background to B, and D uses a complex graphene object with synthetic absorptive contrast. These prepared inputs support reconstruction. The raw-data import command does not regenerate the abTEM simulations.

## Effective settings

| Setting | Adam | ePIE | LSQML |
| --- | --- | --- | --- |
| Object and probe | Amplitude LR 0.004, phase LR 0.004, probe LR 0.0003 | Object and probe alpha 0.1 | SGD direction, both step sizes 1, optimal step scaler 0.9 |
| Additional settings | 30-pass warm-up, cosine target scale 0.45, Adam betas 0.9 and 0.999 | Native Pty-Chi updates | Gaussian noise standard deviation 0.5, joint step estimate from the first mode, zero momentum gain and damping 0.1 |
| Probe power | Fixed to available incident power or mean integrated measurement | Pty-Chi initial scaling | Pty-Chi initial scaling, first-epoch rescaling off |
| Iterative orthogonalisation | Off | Enabled for multiple modes | Enabled for multiple modes |
| Object–probe ambiguity removal | Probe power fixed, object amplitude nonnegative | Enabled | Enabled |

The configuration uses 80 kV, 24.9 mrad and zero initial defocus. Study B and C request secondary mode power 0.02. The initialisation routines differ between implementations. Equal seeds do not imply identical initial arrays. Pty-Chi shifts the coordinate origin while preserving relative positions. Its Gaussian noise setting belongs to the solver, independently of the perturbation in C.

The four presets share the Adam learning rates. The launcher uses the same ePIE and LSQML settings across datasets. This documents the final settings, without assuming an equal historical tuning budget. The study presets export the last updated state.

## Parameter resolution

Run `python run_platform.py reconstruct --config config_abtem_b_v0.8.5_200pass_timed.yaml --method epie --show-settings` to inspect the effective values without starting a task. The direct runner defaults differ from the study presets. Use the launcher for the study.

| CLI | Method block under `methods.adam`, `methods.epie` or `methods.lsqml` | Shared YAML key |
| --- | --- | --- |
| `--epochs` | `epochs` | `reconstruction.iterations` |
| `--batch-size` | `batch_size` | `reconstruction.batch_size` |
| `--modes` | `modes` | `reconstruction.n_modes` |
| `--seed` | `seed` | `project.seed` |
| `--probe-mode-init-power` | `probe_mode_init_power` | `reconstruction.probe_mode_init_power` |
| `--probe-c10-a` | `probe_c10_a` | `reconstruction.probe_C10_angstrom` |

Priority runs from left to right. The shared fallback for batch size is 100. This ePIE runner requires at least 16. For a multi-mode override of a single-mode preset, specify positive secondary power too. Paths in YAML resolve from its directory. CLI paths resolve from the working directory. An explicit output directory is used exactly as supplied for each method.

## Loss and figures

V8 divides the mean squared intensity error in each batch by the square of its mean measured intensity, with the mean clamped below at 1e-12. Each batch contributes its fraction of the total scan count. The HDF5 key `avg_losses/loss_single` retains this normalized MSE. Object errors are computed separately using [the evaluation tool](../evaluation/README.md).

Training losses precede the update for the labelled pass. The stored object and probe follow it. A forward preview samples the last batch before the update. Its sidecar JSON lists zero-based scan indices. Stored component power fractions need not equal orthogonal eigenmode occupancies. The Adam probe image shows component 0 amplitude. Pty-Chi summary figures show total probe intensity.

## Timing

| Field | Scope in seconds |
| --- | --- |
| Adam `reconstruction_core_seconds` | Synchronized intervals for each update, including active optimizer controls, backward passes, projections and scalar collection. Excludes subsequent state checks, post-update diagnostics and exports. |
| Adam `reconstruction_wall_seconds` | Complete loop including checks, diagnostics, logging, figures and checkpoints within the loop. Stops before final summary export. |
| Pty-Chi `elapsed_seconds` | Synchronized time around `task.run()`, excluding external task construction, retrieval and export. Internal solver activity remains included. |

These measurements describe fixed-pass runtime. Equal work per pass or equal image quality cannot be inferred. Version v0.8.5 skips unused pre-update diagnostics and moves the baseline start message outside the timer. Keep earlier timings labelled with their original revision and timing scope.

## Run records

The launcher preserves the original YAML alongside effective parameters and command-line arguments. Check `run_info.json` for the method, dataset hash, interpreter, device, library versions, Git state when available and completion status. The file may contain local paths. Review it before public redistribution. A cancelled or failed run must use a fresh destination on retry.

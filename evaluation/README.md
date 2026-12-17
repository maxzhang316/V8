# Object evaluation · v0.8.5

Run [evaluate.py](evaluate.py) from a checkout. It uses NumPy and the root module [v8_common.py](../v8_common.py). No reconstruction process starts. Pass the **run root** for each available method. The script reads the exact filename for that method.

| Method | Object relative to run root | Pass count |
| --- | --- | --- |
| Adam | `final/object_complex.npy` | `final/summary.json` selected_iteration must match iterations_run |
| ePIE | `object_final.npy` | `run_summary.json` epochs |
| LSQML | `object_final.npy` | `run_summary.json` epochs |

## Commands

After reconstructing B with all three study presets, evaluate all three objects in one invocation.

```powershell
python evaluation/evaluate.py --dataset B --adam outputs/DatasetB_PC_2mode_v0.8.5_200pass_Timed --epie outputs/DatasetB_PC_2mode_v0.8.5_200pass_Timed_epie --lsqml outputs/DatasetB_PC_2mode_v0.8.5_200pass_Timed_lsqml --output outputs/metrics_B
```

If you only ran Adam on A, use the following command.

```powershell
python evaluation/evaluate.py --dataset A --adam outputs/DatasetA_Coherent_1mode_v0.8.5_200pass_Timed --output outputs/metrics_A
```

D needs the binary mask used in the original graphene evaluation. The following example assumes you have provided it at `evaluation/masks/D.npy`. This mask is not included. Replace the example path with its actual location.

```powershell
python evaluation/evaluate.py --dataset D --mask evaluation/masks/D.npy --adam outputs/DatasetD_Graphene_ComplexObject_v0.8.5 --output outputs/metrics_D
```

Use `--npz` to provide a different path to the same input file. A new output directory is required. The evaluator checks the method, run status, dataset hash, object shape and common pass count. Earlier runs without `run_info.json` need `--allow-legacy`. For those inputs, verify the dataset and solver provenance yourself. The report sets `verified_input_hash` to false. The flag cannot bypass a failed run or an input-hash mismatch.

## Definition of the region

For A–C, the archived `recompute_abc_rmse.py` supplies the coverage, alignment and error calculations. The shared reference is `ground_truth_object`. The evaluator sums illumination at integer crop positions. It uses normalized nonnegative `probe_mode_weights` when available, compatible and nonzero, otherwise the power in the stored reference modes. Retain the stored probe convention of the original input. The mask includes pixels whose coverage is at least 10% of the maximum. Fractional shifts are excluded from this coverage calculation.

For an exact historical comparison, supply the archived mask with `--mask` whenever it is available. The parameter accepts a two-dimensional binary NumPy array on the object's original grid. The same mask applies to every method in a command. D does not inherit the A–C threshold. The D implementation follows the documented error definitions and requires its original region. Agreement with the historical D evaluator has not been established.

## Metrics and saved outputs

The evaluator removes one global phase derived from the complex overlap inside the mask. It leaves the amplitude scale unchanged. A leading singleton slice is accepted. A different object grid causes an error. No implicit spatial shift or crop is applied.

| Output column | Definition on the shared region |
| --- | --- |
| `amplitude_rmse` | Root mean square of the difference in object magnitudes |
| `phase_rmse_rad` | Root mean square of the wrapped phase difference in radians after alignment |
| `complex_nrmse` | Euclidean norm of the aligned complex error divided by the reference norm |
| `amplitude_correlation` | Pearson correlation of the magnitudes for D, blank for other datasets or zero variance |
| `roi_pixels`, `global_phase_offset_rad` | Number of included pixels and removed phase offset |

Each invocation writes `metrics.csv`, `metrics.json` and `roi.npy`. The JSON also records the input and object hashes, the mask source and hash, and the available run identifiers. Keep these files together. The reconstruction's training loss is a separate quantity.

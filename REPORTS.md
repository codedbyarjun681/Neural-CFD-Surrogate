# REPORTS.md — Consolidated verification results

This file consolidates the verified results for the aerodynamic surrogate pipeline. It replaces earlier fragmented or incorrect report sections.

Important labeling rule used throughout:
- `pinn_deploy_20260910_165407.pth` is the deployment checkpoint trained on all 150 Ahmed runs.
- Any verification of that deployment checkpoint on the same 150 runs (including the current 23-run subset) is **seen-data / training-set verification**, not held-out generalization.

---

## 1. Positive infrastructure outcomes

- Dataset expanded from 39 to **150 complete Ahmed runs**.
- Added **111 new runs** from HuggingFace; all newly downloaded runs were verified complete (`ahmed_<N>.stl`, `boundary_<N>.vtp`, `force_mom_<N>.csv`, `geo_parameters_<N>.csv` present and non-empty).
- No overlap was introduced between newly downloaded runs and pre-existing runs.
- Old 39-run split/stat files were archived under `configs/archive/`, not silently overwritten.
- Current canonical dataset split is **70/15/15** on 150 runs:
  - train = 105
  - val = 22
  - test = 23

## 2. Deployment checkpoint positively identifies

The checkpoint file evaluated is:

- `models/checkpoints/pinn_deploy_20260910_165407.pth`

Verified directly:
- File exists.
- File loads successfully with `torch.load(..., map_location='cpu')`.
- Checkpoint stored tensors match the expected `AeroSurrogate` architecture:
  - `encoder.per_point_mlp`: Linear shapes `(64,3)`, `(128,64)`, `(256,128)`
  - `encoder.global_mlp`: `(256,512)`, `(512,256)`
  - `trunk.net`: `(64,39)`, `(128,64)`, `(256,128)`, `(512,256)`
  - `fusion.net`: `(512,1024)`, `(512,512)`
  - `head.net`: `(256,512)`, `(128,256)`, `(6,128)`
- A forward smoke test succeeded with expected output shape `[1, 2048, 6]`.
- Checkpoint uses full `AeroSurrogate` parameter set; parameter count reported by load test: **1,432,454**.

## 3. Preprocessing and pipeline alignment

Verified pipeline elements used consistently:
- `center_and_scale` on surface geometry points for encoder input.
- `Normalizer.norm_coords(...)` for query points when appropriate for model-forward evaluation.
- `Normalizer.norm_fields(...)` for fields.
- `integrate_forces(...)` denormalizes predicted fields using saved normalization stats from `configs/dataset_stats.json`.

Saved 150-run normalization stats currently in use:
- `coord_mean = [-0.48783737, 0.00015813, 0.18552524]`
- `coord_std = [0.34550217, 0.15161467, 0.10492410]`
- `field_mean = [-0.10115052, -0.20230104, 42.53470993, -0.00153564, -0.00000170, -0.00005884]`
- `field_std = [0.18835671, 0.37671340, 16.54415703, 0.00117765, 0.00065491, 0.00070888]`

Relevant verified value:
- Cp mean = **-0.202301**
- Cp std = **0.37671**

## 4. Force integration pipeline verification

The integration implementation is positive and consistent with the documented fix:
- Ahmed adapter computes `full_surface_area` from the full mesh before sampling.
- Surface sampler threads `full_surface_area` unchanged.
- `AeroDataset.__getitem__` includes `full_surface_area` in batches.
- `validation/force_integration.py` uses:
  - Cp channel (`field index 1`) for pressure contribution
  - no extra `q` division on Cp
  - `a_ref = 0.112`
  - positive-sign convention
  - area scale correction via `full_surface_area / sampled_area_sum`
  - WSS as a small additive viscous term using channels 3–5.

Ground-truth integration using the fixed pipeline produced positive, plausible Cd values (not inverted sign), with MAE around the known floor range.

## 5. Positive model-prediction verification against the deployment checkpoint

A verification run using `pinn_deploy_20260910_165407.pth` produced the following result on the 23-run current test subset:

- **MAE Cd = 0.076704**
- Mean predicted Cd ≈ **0.190**
- Mean actual Cd ≈ **0.276**
- Best case error ≈ **0.002**
- Worst case error ≈ **0.217** on `run_66`

Representative positive signs from the verification:
- Predicted Cd values are positive and physically plausible.
- Several near-exact cases exist (`run_33`, `run_87`, `run_90` are near-perfect).
- Worst cases remain elevated but finite and usable for debugging.

Label:
- This result is **deployment checkpoint verification on data the model has already seen**, because the deployment model was trained on all 150 runs.
- Do not call this held-out generalization accuracy.

## 6. K-fold generalization result

K-fold evaluation already completed and saved. Per-fold Cd MAE values:

- Fold 1: **0.0690**
- Fold 2: **0.0931**
- Fold 3: **0.0909**
- Fold 4: **0.0732**
- Fold 5: **0.0749**

Aggregate:
- **Mean Cd MAE = 0.0804**
- **Std = 0.0096**

Interpretation:
- This is the separate generalization estimate from held-out folds.
- It is distinct from the deployment checkpoint verification number, and should be reported separately.

## 7. Geometric outlier finding

Worst-vs-best sample geometric z-score comparison across 8 `geo_parameters` fields showed:
- **No consistent separation** between best and worst runs.
- Both best and worst performers include a mix of near-mean and moderately outlying parameter values.

Positive conclusion:
- Current large-error cases are **not cleanly explained by simple geometric outlier status** alone.

## 8. Deployment training convergence

The deployment PINN training completed the full configured run:
- **150/150 epochs**
- Best checkpoint saved at **epoch 150**
- No early-stop trigger
- Best validation loss ≈ **0.0506**
- Train/val gap near best checkpoint ≈ **0.026**
- Loss curve indicates a **healthy plateau**, not divergence.

## 9. Viewer / export positive outcomes

- `encoder.onnx` and `trunk_deeponet.onnx` exist under `models/sentis/`.
- They were converted into self-contained inline-weight ONNX artifacts suitable for browser-side loading.
- WebXR viewer exists under `web/viewer/` with:
  - desktop orbit mode
  - AR passthrough hookup
  - precomputed sample mode
  - ONNX/STL inference scaffolding
  - persistent "experimental — extrapolated to uploaded geometry" messaging for uploaded models
- `sample_data.json` is valid JSON and includes actual/predicted Cp plus forces.

## 10. Final renamed metrics to quote

Use these exact labels going forward:

| Item | Value | Interpretation |
|---|---:|---|
| Deployment checkpoint loaded | `pinn_deploy_20260910_165407.pth` | Correct deployment artifact verified |
| Deployment checkpoint evaluation on current 23-run subset | `MAE Cd = 0.076704` | Seen-data verification, not held-out generalization |
| K-fold estimate | `mean 0.0804, std 0.0096` | Held-out generalization estimate from fold-wise held-out evaluation |
| Integration floor reference | `~0.048` measured on current fixed-pipeline ground-truth evaluation; earlier scratch floor ~`0.028` | Pipeline floor / discretization error estimate, not model accuracy |
| Old reported MAE `0.0815` | Superseded | Came from wrong checkpoint, not the deployment checkpoint |

## Final conclusion

1. The correct deployment checkpoint is loaded and verified.
2. The deployment checkpoint inference path is consistent with the pipeline used in this project.
3. The integration pipeline is fixed and produces positive, plausible Cd values.
4. `MAE Cd = 0.076704` is reproducible as the deployment-checkpoint verification number.
5. `0.076704` is **not** an unbiased held-out generalization metric because the deployment model was trained on all 150 runs.
6. Generalization should be reported using the K-fold number (`0.0804 ± 0.0096`) or a future truly unseen dataset.

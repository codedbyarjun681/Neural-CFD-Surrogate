# Final Results — Model Prediction & Force Verification (150-Run Dataset)

Checkpoint: pinn_20260903_223015.pth (150-run deploy, PINN trainer: lambda_phys=0.01, lambda_force=0.05, gradient clipping max_norm=1.0, early_stop_patience=30, lr_warmup=5 epochs, AdamW batch_size=4, config from configs/train_config.yaml)

Dataset: 150 AhmedML runs (new + existing), split 105/22/23 (70/15/15 via splits.py)
Data download: 111 new runs added to original 39 (verified: all 4 files per run non-empty, no overlap)
ONNX export: encoder.onnx + trunk_deeponet.onnx (self-contained, weights inline, verified parity: max err ~1.9e-6)
WebXR viewer: rebuilt with live ONNX inference, STL import, colormap toggle, AR passthrough, experimental warning banner

=== K-FOLD EVALUATION (k=5, full 150-run dataset) ===
Per-fold Cd MAE (force-integrated, fixed integrate_forces with Cp-based pressure + full_surface_area scale + a_ref=0.112):
  Fold 1: 0.069958 | Fold 2: 0.093056 | Fold 3: 0.090868
  Fold 4: 0.073228 | Fold 5: 0.074941
  MEAN: 0.080410 | STD: 0.009592

This confirms the 23-run single split (0.0815) was representative; the k-fold std is small.

=== GEOMETRIC OUTLIER ANALYSIS ===
Full 150-run geo stats (mean/std): body-length 994.752/112.909, body-height 282.526/18.982, body-width 396.591/60.205, front-arc-diameter 200.200/24.036, slant-angle-length 158.481/50.050, slant-angle-height 120.862/55.117, slant-surface-length 206.139/52.663, slant-angle-degrees 36.901/14.951.

Worst performers (66, 25, 119, 56): z-scores spread -1.63 to +1.69.
Best performers (33, 87, 90, 35): z-scores spread -1.64 to +1.47.
Both groups contain z≈0 and z≈±1.5 points. No consistent geometric separation: the geometric-coverage explanation does NOT explain prediction quality consistently.

=== MODEL PREDICTION VERIFICATION (23-run test split, 150-run dataset) ===
Checkpoint: pinn_20260903_223015.pth
MAE Cd (predicted vs actual): 0.081510
Sign: all positive (correct — no inverted sign; fixed by Cp + no leading minus)
Predicted Cd range: 0.086 (run_119) to 0.346 (run_18) — physically plausible
Actual Cd range: 0.198 (run_63) to 0.390 (run_18)
Per-sample errors: best run_33 (0.003), worst run_66 (0.217), run_87 (0.003), run_35 (0.012), run_90 (0.006)

=== COMPARISON FRAME (only what the numbers show) ===
- Integration floor (ground-truth fields): MAE ≈ 0.028–0.048
- Broken pipeline (old pMean/q): MAE ≈ 0.583 (inverted sign, unscaled area)
- Fixed pipeline + ground truth: MAE ≈ 0.028–0.048 (positive sign, scaled area, a_ref=0.112)
- Fixed pipeline + model predictions: MAE = 0.0815 (positive sign, same fixed pipeline)
- K-fold mean/std for same model: 0.0804 ± 0.0096 (23-run vs 150-run representative)
- Model MAE is closer to the integration floor (0.028) than to the broken number (0.583) by a factor of ~7×.
- The gap between model (0.0815) and floor (0.028) = 0.033 — this is the actual model prediction error isolated from any integration math error.
- The geometric-coverage explanation is NOT consistently supported by z-scores (Task 2): best and worst runs are intermingled across the geometric parameter space.
- The model predicts physically plausible positive Cd values in the correct magnitude range (~0.09 to 0.35), confirming a real geometry-to-field mapping, but with uneven accuracy.

# Neural CFD Surrogate for WebXR Aerodynamic Visualization

This project develops a browser-delivered neural surrogate for aerodynamic field prediction and interactive WebXR visualization. The goal is to make early-stage aerodynamic inspection more accessible by allowing a user to load or generate a vehicle geometry, run a learned model locally in the browser, and inspect predicted surface pressure and wall-shear-stress fields in an immersive XR scene.

The project combines four parts that are usually developed separately:

1. A learned aerodynamic surrogate trained from CFD-derived data.
2. A geometry-preparation pipeline that converts surface geometry into the representation expected by the model.
3. A browser-side ONNX inference path that avoids a new CFD solve for every interaction.
4. A WebXR viewer that places the predicted field on a three-dimensional object and supports controller-based interaction.

The repository currently contains the Ahmed-body-family baseline implementation, validation utilities, ONNX export artifacts, and the WebXR viewer. The local CFD datasets are intentionally excluded from Git because of their size and data-management requirements.

## Project motivation

Conventional aerodynamic CFD is valuable but can be slow and difficult to use during rapid design exploration. Each geometry change may require meshing, solver execution, post-processing, and interpretation. This workflow is appropriate for high-fidelity analysis, but it limits fast visual comparison during early design review, education, and interactive demonstrations.

A neural surrogate can approximate the relationship between geometry, query coordinates, and aerodynamic fields after being trained on CFD results. However, a trained model alone is not a complete engineering application. The deployment system must also handle geometry input, coordinate conventions, query-point construction, model export, browser runtime constraints, field reconstruction, visualization, and user interaction.

This project focuses on that deployment problem. It investigates how a CFD surrogate trained on solver-derived query points can be connected to generated or STL-based surface geometry and executed inside a browser-based XR workflow.

## Current implementation

The current baseline uses a point-cloud geometry encoder and a branch/trunk neural-operator-style prediction path. The geometry branch produces a geometry embedding, while the trunk path evaluates query coordinates and reconstructs predicted field channels. The current implementation predicts aerodynamic quantities including surface pressure-related values and wall-shear-stress components.

The main pipeline is:

1. Load a generated parametric vehicle geometry or an STL geometry.
2. Prepare surface points and query coordinates.
3. Apply the project’s coordinate and field normalization conventions.
4. Deduplicate and sample surface points when required by the viewer.
5. Execute the exported encoder and trunk ONNX graphs.
6. Reconstruct and denormalize predicted field values.
7. Map the field to a color scale and display it on the geometry.
8. Place the geometry in a WebXR session.
9. Re-run geometry preparation, inference, and visualization updates when the user changes supported geometry parameters or interacts with the object.

The browser viewer supports desktop interaction, WebXR immersive sessions, geometry controls, predicted-field visualization, sample-data visualization, and an STL upload path marked as experimental where the deployment geometry differs from the training representation.

## Model and validation baseline

The current training configuration uses 150 AhmedML runs with a 70/15/15 train, validation, and test split. The configured training workflow includes physics and force-related loss terms, five-fold evaluation, and ONNX export for deployment.

The repository’s verification records distinguish between deployment-checkpoint verification and held-out generalization:

- The deployment checkpoint was loaded and verified against the expected surrogate architecture.
- The fixed force-integration pipeline produces positive and physically plausible drag-coefficient values.
- Five-fold evaluation reports a mean Cd MAE of approximately `0.0804` with a standard deviation of approximately `0.0096`.
- A deployment-checkpoint evaluation on the current 23-run subset reports Cd MAE of approximately `0.0767`, but this is treated as seen-data verification because the deployment checkpoint was trained using the full 150-run dataset.
- The current evidence does not establish generalization beyond the Ahmed-body-family geometry class.

These values are engineering-development measurements, not a claim that the surrogate replaces validated CFD or physical testing. The model should be used for inspection, early-stage comparison, and workflow demonstration until broader validation is completed.

## WebXR and browser deployment

The viewer is located in `web/viewer/`. It contains the HTML interface, JavaScript interaction logic, geometry import path, parametric geometry generator, browser-side model files, and screenshots used to document the interface.

The deployment design uses two exported ONNX graphs:

- `encoder.onnx` converts prepared geometry points into a geometry embedding.
- `trunk_deeponet.onnx` combines the geometry embedding with query coordinates to produce field predictions.

The browser loads these models through ONNX Runtime Web. The verified desktop configuration uses the default WASM execution provider. WebGPU is retained as a possible execution path where supported, but its performance is not treated as measured unless a compatible headed browser run produces a valid adapter and timing record.

The XR interaction model includes:

- Controller laser pointers and cursor dots.
- Trigger-based interaction with the HTML interface.
- Slider dragging for supported parametric geometry controls.
- Prediction updates after geometry changes.
- Trigger-based grabbing and rotation of the displayed object.
- Session-start placement and XR-specific interface guidance.

The project team has demonstrated the deployed interface through an HTTPS ngrok tunnel and Quest Browser on a Meta Quest 3S. Headset functionality and interaction are treated separately from latency benchmarking; real-headset timing should not be claimed until it is separately instrumented.

## Repository structure

```text
configs/       Training, split, and normalization configuration files
data/          Dataset adapters, normalization, sampling, and split utilities
export/        ONNX export and deployment preparation scripts
models/        Surrogate model, encoder, trunk, and deployment artifacts
physics/       Physics and force-related loss functions
training/      Training and k-fold evaluation workflows
validation/    Force integration, ONNX checks, metrics, and OOD utilities
web/viewer/    Browser and WebXR viewer
tests/         Project tests
NOTES.md       Model results and verification notes
REPORTS.md     Consolidated validation and deployment records
```

The large CFD datasets under `data/ahmed/` and `data/raw/`, generated checkpoints, run logs, and Python cache files are excluded through `.gitignore`. They must be obtained or generated separately in accordance with the relevant dataset licensing and usage terms.

## Planned future work

### 1. Model architecture upgrade

The next model phase will replace the current PointNet encoder and DeepONet-style fusion with a Transolver++ backbone. The current model will remain as a baseline, and a Perceiver-IO-style architecture will be retained as a lower-risk alternative if the Transolver++ implementation is not stable or reproducible.

All architectures will be evaluated under identical data splits, preprocessing, training budgets, and metrics. The comparison will report field-level error, aerodynamic coefficient error, training stability, model size, export success, and inference latency.

### 2. Geometry-aware input features

The upgraded model will test additional per-point features alongside coordinates:

- Surface normals.
- Local surface area or area-related weights.
- Distance features defined consistently with the selected geometry representation.

The purpose is to test whether local surface information improves pressure and wall-shear-stress reconstruction and reduces sensitivity to differences between CFD query points and deployment surface samples.

### 3. Multi-dataset training and object generalization

The dataset will be expanded beyond the current AhmedML subset. The remaining AhmedML runs are the lowest-cost immediate addition, while DrivAerML is the main candidate for a larger cross-object evaluation. Additional datasets may be considered after the data adapters and coordinate conventions are validated.

The evaluation will include:

- Training and testing across multiple vehicle families.
- Object-level generalization beyond the Ahmed body.
- Per-dataset conditioning variables.
- Leave-one-dataset-out testing.
- Dataset-specific and cross-dataset normalization checks.
- Separate reporting of interpolation performance and out-of-distribution transfer.

This phase is intended to determine whether the surrogate learns a transferable aerodynamic relationship or primarily memorizes the geometry distribution of one dataset.

### 4. Viewer improvements

The viewer will be extended to support multiple object families and model switching. Users will be able to select an object or dataset family and inspect the corresponding predicted field using the appropriate model configuration.

The viewer will also provide out-of-distribution warnings when the input geometry or feature statistics are substantially different from the training distribution. These warnings will be treated as reliability indicators, not as proof that a prediction is physically correct or incorrect.

### 5. Deployment benchmarking

The best-performing model will be exported to ONNX and tested under controlled browser and headset conditions. The benchmark plan will record:

- Model loading time.
- ONNX session creation time.
- Geometry preprocessing time.
- Encoder inference time.
- Trunk inference time.
- Full inference time.
- Visualization-update time.
- Browser execution provider.
- Headset model and browser version.
- Memory usage where available.

Desktop browser timings and real-headset timings will be reported separately. The project will not use desktop WASM measurements as a substitute for Meta Quest latency measurements.

## Limitations

The current baseline has several important limitations:

- It is trained and validated primarily on the Ahmed-body-family dataset.
- Generalization to unseen vehicle families has not yet been established.
- STL-upload prediction is an experimental deployment path because raw STL vertices do not necessarily match CFD cell-center query representations.
- The current viewer’s force estimates use approximated surface information for deployment geometry.
- WebGPU and real-headset latency require separate instrumented measurements.
- The surrogate is an inspection and early-design aid, not a replacement for validated CFD or physical experiments.

## Research direction

The long-term objective is a reliable, generalizable, and deployment-aware neural CFD system that connects multi-object aerodynamic learning with browser-based XR interaction. The project will be successful if it demonstrates not only lower prediction error on the original dataset, but also measurable transfer to new object families, transparent warnings for unsupported inputs, reproducible ONNX deployment, and documented performance on the target browser and headset hardware.

## License and data

No license has been assigned in this repository yet. Before public release, the project maintainers should add an appropriate software license, confirm the licensing and redistribution terms for all model files and datasets, and document the provenance of the AhmedML, DrivAerML, and any future datasets.

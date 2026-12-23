# Testing the WebXR viewer on Meta Quest 3

The viewer implements a WebXR **immersive-ar** session with color passthrough
and a dom-overlay HUD. It runs on **Quest Browser** (Quest 3's default
browser), which supports WebXR immersive-ar with passthrough and dom-overlay.

## Why plain `python3 -m http.server` is NOT enough

WebXR requires a **secure context** (`https://` or `localhost`). A plain HTTP
dev server over `http://` is treated as insecure and WebXR will not start on
the headset. `localhost` is the one exception the spec allows, but the Quest 3
headset cannot reach your computer's `localhost` — it loads the site over your
LAN/WAN, so you need real HTTPS.

## Recommended path: ngrok (HTTPS tunnel to your local dev server)

This is the fastest way to test on real hardware without deploying anything.

### 1. Serve the viewer folder locally

```bash
cd "/home/arjun/AR projects/pinn_1/web/viewer"
python3 -m http.server 8080
```

Leave this running. It serves `index.html`, `main.js`, and `sample_data.json`.

### 2. Expose it over HTTPS with ngrok

In a second terminal:

```bash
ngrok http 8080
```

ngrok prints a public `https://xxxxxxxx.ngrok.io` URL. Copy it.

### 3. Open it on the Quest 3

1. Put on the Quest 3 and open **Browser**.
2. Enter the `https://…ngrok.io` URL from step 2.
3. The page loads the point cloud on the desktop-style canvas.
4. Tap **"Enter AR (Passthrough)"**.
5. Grant the passthrough / camera permissions when prompted.
6. The Ahmed-body point cloud appears roughly 1 m in front of you at tabletop
   scale. Use the on-screen (dom-overlay) buttons to switch between
   **Predicted Cp / Actual Cp / Error**, and the Cd/Cl/Cs readout stays visible.

> If ngrok isn't installed: `brew install ngrok` (macOS) or download from
> https://ngrok.com/download. A `ngrok authtoken` is required for the free
> account (see https://dashboard.ngrok.com).

## Alternative path: static host with HTTPS

If you don't want a tunnel, deploy the three files (`index.html`, `main.js`,
`sample_data.json`) to any static host that serves HTTPS:

- **GitHub Pages**: push the `web/viewer/` contents to a repo and enable Pages.
- **Netlify / Vercel**: drag-and-drop or `netlify deploy`.

Then open that `https://…` URL in Quest Browser and tap **Enter AR**, same as
above.

## Live-inference workflow (ONNX + uploaded geometry)

The viewer has two tabs in the HUD:

1. **Sample data** — loads the precomputed `sample_data.json` (one Ahmed run)
   for a quick static view.
2. **Live inference** — lets you load the two ONNX models and upload your own
   STL geometry, then predict the surface Cp field in the browser:

   1. The viewer auto-loads `web/viewer/models/encoder.onnx` and
      `web/viewer/models/trunk_deeponet.onnx` at startup. The file inputs are
      still available only as manual overrides if you want to select different ONNX files.
   2. In **"2. Upload geometry"**, pick an `.stl` file.
   3. Tap **"Predict surface fields"**. The browser runs the encoder
      (geometry → 512-d embedding) and trunk (embedding + coords → 6 fields)
      via `onnxruntime-web`, denormalizes the Cp channel, and renders the
      resulting point cloud.

   The two ONNX files are produced by
   `export/export_onnx.py` / `export/run_export_deploy.py` from the deployment
   checkpoint (`pinn_deploy_20260910_165407.pth`) and copied into
   `web/viewer/models/`.

## Controller ray interaction (no keyboard/mouse needed in-headset)

While an XR session is presenting, each connected controller draws a laser
with a blue cursor dot at its hit point:

- **Aim at the HUD or geometry sliders + pull trigger** to click buttons
  (tabs, mode selection, checkboxes, "Predict surface fields") or drag the
  geometry sliders. On Quest the browser's **dom-overlay** performs this
  hit-testing natively; the app only synthesizes DOM events itself when the
  runtime did NOT grant dom-overlay, so on-device input is not duplicated.
- **Aim at the car geometry + hold trigger** to grab and rotate the loaded
  model around its content centre (similar to the desktop orbit drag).
- **Thumbsticks**: left stick walks, right stick turns (smooth yaw around
  the head). Implemented app-side from the `xr-standard` gamepad axes, so it
  works with the emulator's WASD/arrow key bindings and real controllers.

The bottom hint switches to these controls automatically on session start.
Slider drags go through the same `input` events as mouse input, so the
parametric prediction re-runs exactly as on desktop.

### In-XR 3D control panel (emulator runtimes without dom-overlay)

The desktop emulator (IWE) does not implement dom-overlay and covers the
page during a session, so the HTML HUD is not visible in the emulated view.
When that is detected (no `dom-overlay` in `session.enabledFeatures`), the
app renders a floating 3D panel to the left of the model containing:

- the three geometry sliders (drag with the laser + trigger; re-runs the
  prediction exactly like the DOM sliders),
- **LOAD SAMPLE** (loads `sample_data.json`),
- **UPLOAD STL** (ends the session and opens the OS file picker — file
  pickers cannot render inside an immersive view),
- **EXIT AR**.

On Quest the panel hides itself because the real dom-overlay HUD is
composited natively there.

## Notes / known limitations

- `sample_data.json` is precomputed (one Ahmed run: `run_104`, 2048 points,
  actual + predicted Cp, and Cd/Cl/Cs).
- For **uploaded geometry**, the model predicts surface fields on the STL's
  own vertices (sampled to ≤2048 via farthest-point sampling). This is an
  approximation: the model was trained on CFD cell-center queries in a
  specific coordinate frame, so a raw STL's absolute scale/orientation is not
  the same as the training frame. Predictions on arbitrary geometry are a
  best-effort extrapolation, not a calibrated result.
- The AR session uses `requiredFeatures: ['local-floor']` and
  `optionalFeatures: ['dom-overlay']` so the HUD stays visible in-headset.
- The point cloud is scaled by `AR_SCALE = 0.35 m` and placed
  `MODEL_OFFSET_Z = -1.0 m` in front of the origin so it appears tabletop-sized
  (~0.35–0.5 m long) about 1 m ahead of where the session starts.
- This implements the WebXR immersive-ar pattern correctly per the three.js
  APIs used, but **real on-device testing is the next step for a human to
  perform** — I have not run it on actual Quest 3 hardware.
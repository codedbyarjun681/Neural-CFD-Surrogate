import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { ARButton } from 'three/addons/webxr/ARButton.js';
import { Line2 } from 'three/addons/lines/Line2.js';
import { LineGeometry } from 'three/addons/lines/LineGeometry.js';
import { LineMaterial } from 'three/addons/lines/LineMaterial.js';
import { centerAndScale, parseSTL, sampleForInference, N_TARGET_PTS } from './geometry_import.js';
import { buildAhmedBody, PARAM_DEFS } from './parametric_body.js';

// ---------------------------------------------------------------------------
// Normalizer statistics loaded from configs/dataset_stats.json at startup.
// ---------------------------------------------------------------------------
let FIELD_MEAN = null;
let FIELD_STD  = null;
let COORD_MEAN = null;
let COORD_STD  = null;

// ---------------------------------------------------------------------------
// Named configuration constants
// ---------------------------------------------------------------------------
const AR_SCALE = 0.35;
const MODEL_OFFSET_Z = -1.0;
const POINT_SIZE_DESKTOP = 0.02;
const POINT_SIZE_AR = 0.012;
const CP_CLAMP = 1.5;
const A_REF = 0.112;

// Visualization timing
const FORM_DURATION_MS = 1600;   // point-cloud "assembling" animation
const FLOW_DURATION_MS = 5200;   // flow pass before results are revealed
const FLOW_LINES = 40;           // streamline count
const FLOW_SEGS = 60;            // vertices per streamline path
const FLOW_GROW_MS = 2100;       // per-line reveal duration
const FLOW_CYCLE_MS = 5200;      // reveal loop period (continuous flow motion)

const COLOR_MODE_FIELD = {
    pred: 'pred_cp',
    actual: 'actual_cp',
    error: 'error',
    uploaded: 'pred_cp',
};

let currentMode = 'pred';
let modeIsUpload = false;

// ---------------------------------------------------------------------------
// Renderer / scene / camera  (light theme)
// ---------------------------------------------------------------------------
const canvas = document.getElementById('webgl');
const renderer = new THREE.WebGLRenderer({
    canvas,
    antialias: true,
    alpha: true,
});

renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.xr.enabled = true;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0xf4f6fa);
scene.fog = new THREE.Fog(0xf4f6fa, 6, 14);

const camera = new THREE.PerspectiveCamera(
    55,
    window.innerWidth / window.innerHeight,
    0.01,
    100
);
camera.position.set(1.6, 1.1, 2.2);

const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 0.05, 0);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.update();

scene.add(new THREE.HemisphereLight(0xffffff, 0xdfe6f0, 1.0));
const dirLight = new THREE.DirectionalLight(0xffffff, 0.6);
dirLight.position.set(2, 4, 3);
scene.add(dirLight);

// Ground reference: light grid that adapts to the model footprint
const groundGroup = new THREE.Group();
scene.add(groundGroup);

function rebuildGround(minY, size) {
    // Intentionally empty: the grid/disc read as a spurious "platform".
    groundGroup.clear();
}

// ---------------------------------------------------------------------------
// Model group: point cloud + flow particles, grouped so AR scaling is uniform
// ---------------------------------------------------------------------------
const modelGroup = new THREE.Group();
modelGroup.scale.setScalar(AR_SCALE);
modelGroup.position.set(0, 0, MODEL_OFFSET_Z);
scene.add(modelGroup);

let pointCloud = null;
let pointGeo = null;
let bodyShell = null;   // solid Cp-colored surface (exact inference mesh)

const state = {
    positions: null,
    predCp: null,
    actualCp: null,
    normals: null,
    areas: null,
    totalSurfArea: 0,
};

// ---------------------------------------------------------------------------
// Animation state machine
//   phases: idle -> forming -> flowing -> done
// ---------------------------------------------------------------------------
const anim = {
    phase: 'idle',
    t0: 0,
    scatter: null,      // Float32Array: dispersed start positions (model coords)
    target: null,       // Float32Array: final positions (model coords)
    delay: null,        // per-point stagger delays [0..0.5]
    pendingForces: null,
    onPhaseDone: null,
};

function setPhasePill(text) {
    const pill = document.getElementById('phase');
    if (!text) {
        pill.classList.remove('visible');
        return;
    }
    pill.textContent = text;
    pill.classList.add('visible');
}

function easeOutCubic(t) {
    return 1 - Math.pow(1 - t, 3);
}

// ---------------------------------------------------------------------------
// Colormap: classic blue-white-red diverging ramp for Cp
//   (blue = negative/low pressure, red = positive/high pressure)
// ---------------------------------------------------------------------------
function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
}

// lerp between anchor stops: navy-blue -> white -> deep red
function coolWarmR(t) {
    return t < 0.5 ? 0.23 + 1.54 * t : 1.0;
}

function coolWarmG(t) {
    return t < 0.5 ? 0.30 + 1.40 * t : 1.0 - 0.99 * (t - 0.5) * 2;
}

function coolWarmB(t) {
    return t < 0.5 ? 0.75 + 0.50 * t : 1.0 - 1.85 * (t - 0.5) * 2;
}

function cpToColor(cp, out, o) {
    const t = (clamp(cp, -CP_CLAMP, CP_CLAMP) + CP_CLAMP) / (2 * CP_CLAMP);
    out[o] = clamp(coolWarmR(t), 0, 1);
    out[o + 1] = clamp(coolWarmG(t), 0, 1);
    out[o + 2] = clamp(coolWarmB(t), 0, 1);
}

function fieldData(field) {
    if (field === 'pred_cp') {
        return state.predCp;
    }

    if (field === 'actual_cp') {
        return state.actualCp;
    }

    if (field === 'error') {
        if (!state.predCp || !state.actualCp) {
            return null;
        }

        const error = new Float32Array(state.predCp.length);

        for (let i = 0; i < error.length; i++) {
            error[i] = state.predCp[i] - state.actualCp[i];
        }

        return error;
    }

    return null;
}

// Nearest-sampled-point lookup: uniform grid hash over the 2048 sampled
// query points, used to transfer Cp colors onto the full-resolution surface
// mesh vertices and onto flow-line vertices.
let nnGrid = null;   // { cell, map: Map<string, int[]>, min:[3] }

function buildNNGrid() {
    const sp = state.positions;
    const n = sp.length / 3;
    let min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
    for (let i = 0; i < n; i++) {
        for (let a = 0; a < 3; a++) {
            min[a] = Math.min(min[a], sp[i * 3 + a]);
            max[a] = Math.max(max[a], sp[i * 3 + a]);
        }
    }
    const cell = Math.max(max[0] - min[0], max[1] - min[1], max[2] - min[2]) / 24 || 1;
    const map = new Map();
    const key = (x, y, z) =>
        Math.floor((x - min[0]) / cell) + ',' + Math.floor((y - min[1]) / cell) + ',' + Math.floor((z - min[2]) / cell);
    for (let i = 0; i < n; i++) {
        const k = key(sp[i * 3], sp[i * 3 + 1], sp[i * 3 + 2]);
        let arr = map.get(k);
        if (!arr) { arr = []; map.set(k, arr); }
        arr.push(i);
    }
    nnGrid = { cell, map, min, n };
    return key;
}

function nearestSampled(x, y, z) {
    const { cell, map, min, n } = nnGrid;
    const cx = Math.floor((x - min[0]) / cell);
    const cy = Math.floor((y - min[1]) / cell);
    const cz = Math.floor((z - min[2]) / cell);
    const sp = state.positions;

    // expanding Chebyshev ring search over occupied cells
    for (let r = 1; r <= 4; r++) {
        let best = -1, bestD = Infinity;
        for (let dx = -r; dx <= r; dx++)
            for (let dy = -r; dy <= r; dy++)
                for (let dz = -r; dz <= r; dz++) {
                    const arr = map.get((cx + dx) + ',' + (cy + dy) + ',' + (cz + dz));
                    if (!arr) continue;
                    for (const i of arr) {
                        const ddx = sp[i * 3] - x, ddy = sp[i * 3 + 1] - y, ddz = sp[i * 3 + 2] - z;
                        const d = ddx * ddx + ddy * ddy + ddz * ddz;
                        if (d < bestD) { bestD = d; best = i; }
                    }
                }
        if (best >= 0) return best;
    }
    // fallback: brute force (rare — only for vertices far outside bbox +4 cells)
    let best = 0, bestD = Infinity;
    for (let i = 0; i < n; i++) {
        const ddx = sp[i * 3] - x, ddy = sp[i * 3 + 1] - y, ddz = sp[i * 3 + 2] - z;
        const d = ddx * ddx + ddy * ddy + ddz * ddz;
        if (d < bestD) { bestD = d; best = i; }
    }
    return best;
}

// Color any vertex list by a field sampled at state.positions.
// mapping: null | (i -> sampled index)
function colorsFor(field, positions, mapping) {
    const data = fieldData(field);
    const count = positions.length / 3;
    const colors = new Float32Array(count * 3);

    for (let i = 0; i < count; i++) {
        if (data) {
            const j = mapping ? mapping(i) : i;
            cpToColor(data[j], colors, i * 3);
        } else {
            colors[i * 3] = 0.55;
            colors[i * 3 + 1] = 0.62;
            colors[i * 3 + 2] = 0.74;
        }
    }

    return colors;
}

function applyColor(field) {
    // solid surface (full mesh, colors via nearest-sampled-vertex transfer)
    if (bodyShell) {
        const posAttr = bodyShell.geometry.getAttribute('position');
        const mapping = i => nearestSampled(
            posAttr.getX(i), posAttr.getY(i), posAttr.getZ(i)
        );
        const colors = colorsFor(field, posAttr.array, mapping);
        bodyShell.geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
        bodyShell.geometry.attributes.color.needsUpdate = true;
        bodyShell.userData.baseColors = colors; // reused by flow fade-in
    }

    // sparse sampled-point cloud (optional layer, off by default)
    if (pointGeo) {
        pointGeo.setAttribute(
            'color',
            new THREE.BufferAttribute(colorsFor(field, state.positions, null), 3)
        );
        pointGeo.attributes.color.needsUpdate = true;
    }

    // flow lines: recompute per-vertex Cp colors
    colorFlowLines(field);
}

// ---------------------------------------------------------------------------
// Point cloud with scatter -> shape "forming" animation
// ---------------------------------------------------------------------------
function buildPointCloud() {
    if (pointCloud) {
        modelGroup.remove(pointCloud);
        pointGeo.dispose();
        pointCloud.material.dispose();
        pointCloud = null;
        pointGeo = null;
    }

    if (!state.positions) {
        return;
    }

    const n = state.positions.length / 3;

    pointGeo = new THREE.BufferGeometry();

    pointGeo.setAttribute(
        'position',
        new THREE.BufferAttribute(state.positions.slice(), 3)
    );

    pointGeo.setAttribute(
        'color',
        new THREE.BufferAttribute(colorsFor('pred_cp', state.positions, null), 3)
    );

    const material = new THREE.PointsMaterial({
        size: POINT_SIZE_DESKTOP,
        vertexColors: true,
        sizeAttenuation: true,
        transparent: true,
        opacity: 0.95,
        depthWrite: false,
    });

    pointCloud = new THREE.Points(pointGeo, material);
    modelGroup.add(pointCloud);

    // Scatter origin: random points on a shell around the cloud's bbox
    pointGeo.computeBoundingBox();
    const bb = pointGeo.boundingBox;
    const center = new THREE.Vector3();
    bb.getCenter(center);
    const radius = bb.getSize(new THREE.Vector3()).length();

    anim.scatter = new Float32Array(state.positions.length);
    anim.target = state.positions;
    anim.delay = new Float32Array(n);

    for (let i = 0; i < n; i++) {
        const theta = Math.random() * Math.PI * 2;
        const u = Math.random() * 2 - 1;
        const s = Math.sqrt(1 - u * u);
        const r = radius * (1.1 + Math.random() * 0.9);
        anim.scatter[i * 3]     = center.x + s * Math.cos(theta) * r;
        anim.scatter[i * 3 + 1] = center.y + u * r * 0.7 + radius * 0.25;
        anim.scatter[i * 3 + 2] = center.z + s * Math.sin(theta) * r;
        anim.delay[i] = Math.random() * 0.45;
    }

    // Start at scattered positions
    const posAttr = pointGeo.getAttribute('position');
    posAttr.array.set(anim.scatter);
    posAttr.needsUpdate = true;

    anim.phase = 'forming';
    anim.t0 = performance.now();
    setPhasePill('Assembling geometry…');

    if (renderer.xr.isPresenting) {
        pointCloud.material.size = POINT_SIZE_AR;
    }
}

function tickForming(now) {
    const elapsed = (now - anim.t0) / FORM_DURATION_MS;
    const posAttr = pointGeo.getAttribute('position');
    const arr = posAttr.array;
    const n = anim.target.length / 3;
    let allDone = true;

    for (let i = 0; i < n; i++) {
        const local = clamp((elapsed - anim.delay[i]) / (1 - 0.45), 0, 1);
        const e = easeOutCubic(local);

        if (local < 1) {
            allDone = false;
        }

        arr[i * 3]     = anim.scatter[i * 3]     + (anim.target[i * 3]     - anim.scatter[i * 3]) * e;
        arr[i * 3 + 1] = anim.scatter[i * 3 + 1] + (anim.target[i * 3 + 1] - anim.scatter[i * 3 + 1]) * e;
        arr[i * 3 + 2] = anim.scatter[i * 3 + 2] + (anim.target[i * 3 + 2] - anim.scatter[i * 3 + 2]) * e;
    }

    posAttr.needsUpdate = true;

    // solid surface fades in over the same forming pass as the points assemble
    if (bodyShell) {
        bodyShell.material.opacity = easeOutCubic(clamp(elapsed, 0, 1));
    }

    if (allDone) {
        // Snap exactly to targets and start the flow phase
        arr.set(anim.target);
        posAttr.needsUpdate = true;
        if (bodyShell) {
            bodyShell.material.opacity = 1;
        }
        anim.scatter = null;
        anim.delay = null;
        startFlow();
    }
}

// ---------------------------------------------------------------------------
// Flow field: continuous streamline paths emerging from an upstream source
// plane, curving around/past the body, each vertex colored by the local
// predicted Cp at the nearest sampled surface point. Lines reveal along
// their length on a looping cycle (drawRange) to convey flow direction.
// ---------------------------------------------------------------------------
const flow = {
    group: null,     // THREE.Group of THREE.Line streamline objects
    lines: [],       // { obj, nPts, delay }
    bbox: null,
    size: null,
    center: null,
    speed: 0,
    t0: 0,
};

function clearFlowLines() {
    if (!flow.group) {
        return;
    }
    for (const l of flow.lines) {
        l.obj.geometry.dispose();
        l.obj.material.dispose();
    }
    flow.lines = [];
    modelGroup.remove(flow.group);
    flow.group = null;
}

function buildFlow() {
    clearFlowLines();

    if (!state.positions) {
        return;
    }

    flow.bbox = new THREE.Box3().setFromBufferAttribute(
        new THREE.BufferAttribute(state.positions, 3)
    );
    flow.size = flow.bbox.getSize(new THREE.Vector3());
    flow.center = flow.bbox.getCenter(new THREE.Vector3());
    flow.speed = flow.size.x / 1.9;

    flow.group = new THREE.Group();
    flow.group.visible = false;
    flow.lines = [];

    const sx = flow.size.x, sy = flow.size.y, sz = flow.size.z;
    const cy = flow.center.y, cz = flow.center.z;
    const xStart = flow.bbox.min.x - sx * 0.30;
    const travel = flow.bbox.max.x + sx * 0.85 - xStart;
    const dt = (travel / flow.speed) / FLOW_SEGS;

    for (let i = 0; i < FLOW_LINES; i++) {
        // seed on an upstream plane, spread across the body's cross-section
        let px = xStart;
        let py = cy + (Math.random() - 0.5) * sy * 1.7;
        let pz = cz + (Math.random() - 0.5) * sz * 1.9;

        const pts = new Float32Array(FLOW_SEGS * 3);

        for (let k = 0; k < FLOW_SEGS; k++) {
            pts[k * 3] = px; pts[k * 3 + 1] = py; pts[k * 3 + 2] = pz;

            // deflection: push the path around the body's cross-section
            const dxr = (py - cy) / (sy * 0.60);
            const dzr = (pz - cz) / (sz * 0.60);
            const r2 = dxr * dxr + dzr * dzr;
            const nearBody = px > flow.bbox.min.x - sx * 0.25 &&
                             px < flow.bbox.max.x + sx * 0.55;

            let vx = flow.speed, vy = 0, vz = 0;
            if (nearBody && r2 < 2.6) {
                const push = (1 - r2 / 2.6) * flow.speed * 1.6;
                vy = dxr * push;
                vz = dzr * push;
                if (px < flow.bbox.min.x) {                 // slow at the nose
                    vx = flow.speed * (1 - 0.45 * (1 - r2 / 2.6));
                }
            }
            const wobble = Math.sin(k * 0.55 + i * 1.7) * flow.speed * 0.02;

            px += vx * dt;
            py += (vy + wobble) * dt;
            pz += vz * dt;
        }

        const geo = new LineGeometry();
        geo.setPositions(Array.from(pts));
        geo.setColors(new Array(FLOW_SEGS * 3).fill(0.6));

        const line = new Line2(geo, new LineMaterial({
            vertexColors: true,
            linewidth: 5,               // screen-space pixels
            transparent: true,
            opacity: 0.9,
            depthWrite: false,
            resolution: new THREE.Vector2(
                renderer.domElement.width, renderer.domElement.height),
        }));

        flow.group.add(line);
        flow.lines.push({
            obj: line,
            pts,
            nPts: FLOW_SEGS,
            delay: Math.random() * (FLOW_CYCLE_MS - FLOW_GROW_MS),
        });
    }

    // ---- clearance + smoothing: keep every streamline outside the body ---
    // For each path vertex, find the nearest SAMPLED surface point; if the
    // path is closer than the clearance margin, displace it radially away
    // from that surface point to the margin. Then Laplacian-smooth to keep
    // the path continuous (no kinks from per-vertex displacement).
    if (nnGrid) {
        const margin = Math.max(sy, sz) * 0.10;
        const sp = state.positions;
        for (let pass = 0; pass < 2; pass++) {
            for (const l of flow.lines) {
                const a = l.pts;
                for (let k = 0; k < l.nPts; k++) {
                    const px = a[k*3], py = a[k*3+1], pz = a[k*3+2];
                    const j = nearestSampled(px, py, pz);
                    const dx = px - sp[j*3], dy = py - sp[j*3+1], dz = pz - sp[j*3+2];
                    const d = Math.hypot(dx, dy, dz);
                    if (d < margin && d > 1e-9) {
                        const s = margin / d;
                        a[k*3]   = sp[j*3]   + dx * s;
                        a[k*3+1] = sp[j*3+1] + dy * s;
                        a[k*3+2] = sp[j*3+2] + dz * s;
                    }
                }
            }
        }
        for (let pass = 0; pass < 3; pass++) {
            for (const l of flow.lines) {
                const a = l.pts;
                for (let k = 1; k < l.nPts - 1; k++) {
                    for (let c = 0; c < 3; c++) {
                        const i = k * 3 + c;
                        a[i] = a[i] * 0.5 + (a[i - 3] + a[i + 3]) * 0.25;
                    }
                }
            }
        }
    }

    // push final paths into the fat-line geometries
    for (const l of flow.lines) {
        l.obj.geometry.setPositions(Array.from(l.pts));
    }

    modelGroup.add(flow.group);
    colorFlowLines(COLOR_MODE_FIELD[currentMode]);
}

function startFlow() {
    if (!flow.group) {
        finishFlow();
        return;
    }
    anim.phase = 'flowing';
    anim.t0 = performance.now();
    flow.t0 = anim.t0;
    flow.group.visible = true;
    setPhasePill('Simulating flow field…');
}

// Color every streamline vertex by the Cp of the nearest sampled surface
// point, fading to a neutral slate with distance from the body.
function colorFlowLines(field) {
    if (!flow.group || !nnGrid) {
        return;
    }

    const data = fieldData(field);
    const fadeRange = (flow.size
        ? Math.max(flow.size.x, flow.size.y, flow.size.z) : 1) * 0.9;

    for (const l of flow.lines) {
        const pos = l.pts;
        const col = l.cols || (l.cols = new Float32Array(l.nPts * 3));

        for (let i = 0; i < l.nPts; i++) {
            const px = pos[i * 3], py = pos[i * 3 + 1], pz = pos[i * 3 + 2];

            if (data) {
                const j = nearestSampled(px, py, pz);
                cpToColor(data[j], col, i * 3);
                const d = Math.hypot(
                    state.positions[j * 3] - px,
                    state.positions[j * 3 + 1] - py,
                    state.positions[j * 3 + 2] - pz
                );
                const influence = clamp(1 - d / fadeRange, 0, 1);
                col[i * 3]     = 0.62 + (col[i * 3]     - 0.62) * influence;
                col[i * 3 + 1] = 0.68 + (col[i * 3 + 1] - 0.68) * influence;
                col[i * 3 + 2] = 0.82 + (col[i * 3 + 2] - 0.82) * influence;
            } else {
                col[i * 3] = 0.62; col[i * 3 + 1] = 0.68; col[i * 3 + 2] = 0.82;
            }
        }

        l.obj.geometry.setColors(Array.from(col));
    }
}

function tickFlow(now) {
    const t = (now - flow.t0) % FLOW_CYCLE_MS;

    for (const l of flow.lines) {
        const progress = clamp((t - l.delay) / FLOW_GROW_MS, 0, 1);
        const count = 2 + Math.floor(progress * (l.nPts - 2));
        l.obj.geometry.setDrawRange(0, progress <= 0 ? 0 : count);
    }

    if (anim.phase === 'flowing' && now - anim.t0 >= FLOW_DURATION_MS) {
        finishFlow(); // lines keep cycling as ambient motion after reveal
    }
}

function finishFlow() {
    anim.phase = 'done';
    setPhasePill(null);
    revealResults();
}

// Results appear only after the flow animation has completed.
function revealResults() {
    if (anim.pendingForces) {
        renderForces(anim.pendingForces.data, anim.pendingForces.approx);
        anim.pendingForces = null;
    }
    document.getElementById('results').classList.add('revealed');
}

function stopAllAnimation() {
    anim.phase = 'idle';
    anim.pendingForces = null;
    anim.scatter = null;
    anim.delay = null;
    setPhasePill(null);

    if (pointCloud) {
        modelGroup.remove(pointCloud);
        pointGeo.dispose();
        pointCloud.material.dispose();
        pointCloud = null;
        pointGeo = null;
    }

    clearFlowLines();
    nnGrid = null;

    removeShell();
}

// ---------------------------------------------------------------------------
// Solid shaded body surface, built from the FULL triangle mesh of the exact
// geometry used for inference (uploaded STL triangles or parametric panels).
// Vertex colors = Cp transferred from the nearest of the 2048 sampled query
// points. Visualization only — never feeds inference.
// ---------------------------------------------------------------------------
function removeShell() {
    if (!bodyShell) {
        return;
    }
    modelGroup.remove(bodyShell);
    bodyShell.geometry.dispose();
    bodyShell.material.dispose();
    bodyShell = null;
    document.getElementById('shell-toggle-row').style.display = 'none';
}

function buildShell(meshGeom) {
    removeShell();

    if (!meshGeom) {
        return;
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(meshGeom.positions, 3));
    // Index type MUST be Uint16/Uint32 for drawElements. The STL parser and
    // parametric generator produce Int32Array, which draws as garbage
    // (GL_INVALID_ENUM / sparse line-like triangles on real GPUs).
    geo.setIndex(new THREE.BufferAttribute(new Uint32Array(meshGeom.triIndices), 1));
    geo.computeVertexNormals(); // render normals only; inference normals unchanged

    bodyShell = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({
        vertexColors: true,
        side: THREE.DoubleSide,
        transparent: true,      // opacity ramps 0 -> 1 during the forming pass
        opacity: 0,
        roughness: 0.55,
        metalness: 0.08,
        depthWrite: true,
    }));

    modelGroup.add(bodyShell);
    updateShellVisibility();
}

function updateShellVisibility() {
    const toggle = document.getElementById('show-shell');
    if (bodyShell) {
        bodyShell.visible = !toggle || toggle.checked;
    }
    document.getElementById('shell-toggle-row').style.display =
        bodyShell ? 'inline-block' : 'none';
    updatePointVisibility();
}

function updatePointVisibility() {
    const chk = document.getElementById('show-points');
    if (pointCloud) {
        // points are the fallback view when there is no full-mesh surface
        pointCloud.visible = !bodyShell || (chk && chk.checked);
    }
}

document
    .getElementById('show-shell')
    .addEventListener('change', updateShellVisibility);

document
    .getElementById('show-points')
    .addEventListener('change', updatePointVisibility);

// ---------------------------------------------------------------------------
// Camera auto-framing: 3/4 view that shows the slanted rear face
// ---------------------------------------------------------------------------
function frameCamera() {
    if (!state.positions) {
        return;
    }

    const bb = new THREE.Box3().setFromBufferAttribute(
        new THREE.BufferAttribute(state.positions, 3)
    );
    bb.applyMatrix4(modelGroup.matrixWorld);

    const center = bb.getCenter(new THREE.Vector3());
    const radius = bb.getSize(new THREE.Vector3()).length() / 2;

    controls.target.copy(center);

    // 3/4 view: front-side-upper direction so the slanted rear face reads
    const dir = new THREE.Vector3(-0.95, 0.55, 1.0).normalize();
    const dist = (radius / Math.sin(THREE.MathUtils.degToRad(camera.fov / 2))) * 1.12;

    camera.position.copy(center).addScaledVector(dir, dist);
    camera.near = dist / 100;
    camera.far = dist * 20;
    camera.updateProjectionMatrix();
    controls.update();

    rebuildGround(bb.min.y, radius);
}

// ---------------------------------------------------------------------------
// Cloud lifecycle
// ---------------------------------------------------------------------------
function setCloudData(positions, predCp, actualCp, opts = {}) {
    stopAllAnimation();

    state.positions = positions;
    state.predCp = predCp;
    state.actualCp = actualCp;
    state.normals = opts.normals || null;
    state.areas = opts.areas || null;
    state.totalSurfArea = opts.totalSurfArea || 0;

    buildNNGrid();
    buildPointCloud();
    buildFlow();
    buildShell(opts.shell || null);
    applyColor(COLOR_MODE_FIELD[currentMode]);
    updatePointVisibility();
    frameCamera();
    updateModeAvailability();

    document.getElementById('legend').style.display =
        state.predCp || state.actualCp ? 'block' : 'none';
}

// ---------------------------------------------------------------------------
// Colormap toggle
// ---------------------------------------------------------------------------
function setMode(mode) {
    if (!COLOR_MODE_FIELD[mode]) {
        return;
    }

    if (modeIsUpload && mode !== 'pred' && mode !== 'uploaded') {
        setStatus(
            'Uploaded geometry has no ground truth — showing predicted Cp only.'
        );
        mode = 'uploaded';
    }

    currentMode = mode;
    applyColor(COLOR_MODE_FIELD[mode]);

    document
        .querySelectorAll('.mode-btn')
        .forEach(button => {
            button.classList.toggle('active', button.dataset.mode === mode);
        });

    updateBanner();
}

document
    .querySelectorAll('.mode-btn')
    .forEach(button => {
        button.addEventListener('click', () => setMode(button.dataset.mode));
    });

function updateModeAvailability() {
    const isSample = !modeIsUpload;

    document.querySelector('[data-mode="actual"]').style.display =
        isSample ? 'inline-block' : 'none';

    document.querySelector('[data-mode="error"]').style.display =
        isSample ? 'inline-block' : 'none';

    document.querySelector('[data-mode="uploaded"]').style.display =
        isSample ? 'none' : 'inline-block';
}

// ---------------------------------------------------------------------------
// Force text + warning banner
// ---------------------------------------------------------------------------
const forceQ = {
    cd: document.getElementById('cd'),
    cl: document.getElementById('cl'),
    cs: document.getElementById('cs'),
    banner: document.getElementById('experimental-banner'),
};

function renderForces(forces, isApprox) {
    const formatValue = value => (
        value === null ||
        value === undefined ||
        Number.isNaN(value)
    )
        ? '--'
        : Number(value).toFixed(4);

    if (forces) {
        forceQ.cd.textContent =
            `actual ${formatValue(forces.actual?.cd)} / pred ${formatValue(forces.pred?.cd)}`;

        forceQ.cl.textContent =
            `actual ${formatValue(forces.actual?.cl)} / pred ${formatValue(forces.pred?.cl)}`;

        forceQ.cs.textContent =
            `actual ${formatValue(forces.actual?.cs)} / pred ${formatValue(forces.pred?.cs)}`;
    } else {
        forceQ.cd.textContent = '--';
        forceQ.cl.textContent = '--';
        forceQ.cs.textContent = '--';
    }
}

// Dismissible in-session only: any new prediction run resets the flag
// so the warning is always visible by default again.
let bannerDismissed = false;

document.getElementById('dismiss-banner').addEventListener('click', () => {
    bannerDismissed = true;
    forceQ.banner.style.display = 'none';
});

function updateBanner() {
    forceQ.banner.style.display =
        (modeIsUpload && !bannerDismissed) ? 'block' : 'none';
}

function resetBannerForNewRun() {
    bannerDismissed = false;
    updateBanner();
}

function setStatus(message) {
    document.getElementById('status').textContent = message;
}

// Queue results to be revealed after the flow animation completes.
function queueResults(forces, approx) {
    anim.pendingForces = { data: forces, approx };
}

// Clears all result text AND visualization immediately before a new
// upload or inference attempt — no stale numbers or stale point clouds.
function clearResultsDisplay() {
    stopAllAnimation();

    state.positions = null;
    state.predCp = null;
    state.actualCp = null;
    state.normals = null;
    state.areas = null;
    state.totalSurfArea = 0;

    renderForces({
        actual: { cd: null, cl: null, cs: null },
        pred: { cd: null, cl: null, cs: null },
    }, true);

    document.getElementById('results').classList.remove('revealed');
    document.getElementById('run-label').textContent = '';
    document.getElementById('legend').style.display = 'none';
}

// ---------------------------------------------------------------------------
// Tabs
// ---------------------------------------------------------------------------
document
    .querySelectorAll('.tab')
    .forEach(tab => {
        tab.addEventListener('click', () => {
            document
                .querySelectorAll('.tab')
                .forEach(item => item.classList.toggle('active', item === tab));

            document
                .querySelectorAll('.panel')
                .forEach(panel => {
                    panel.classList.toggle(
                        'active',
                        panel.id === tab.dataset.panel
                    );
                });
        });
    });

// ---------------------------------------------------------------------------
// Load normalizer stats
// ---------------------------------------------------------------------------
async function loadStats() {
    const response = await fetch('../../configs/dataset_stats.json');
    const stats = await response.json();

    FIELD_MEAN = stats.field_mean;
    FIELD_STD = stats.field_std;
    COORD_MEAN = stats.coord_mean;
    COORD_STD = stats.coord_std;
}

// ---------------------------------------------------------------------------
// Sample data viewer
// ---------------------------------------------------------------------------
document
    .getElementById('load-sample')
    .addEventListener('click', async () => {
        clearResultsDisplay();
        setStatus('Loading sample_data.json…');
        modeIsUpload = false;

        try {
            const response = await fetch('./sample_data.json');
            const data = await response.json();
            const n = data.n_points;

            const positions = new Float32Array(n * 3);
            const actual = new Float32Array(n);
            const pred = new Float32Array(n);

            for (let i = 0; i < n; i++) {
                positions[i * 3] = data.points[i][0];
                positions[i * 3 + 1] = data.points[i][1];
                positions[i * 3 + 2] = data.points[i][2];

                actual[i] = data.actual_cp[i];
                pred[i] = data.pred_cp[i];
            }

            setCloudData(positions, pred, actual);

            document.getElementById('run-label').textContent =
                `Precomputed sample: ${data.run_id} (${n} points)`;

            queueResults(data.forces, false);
            updateBanner();
            updateModeAvailability();
            setStatus('Loaded precomputed sample.');
        } catch (error) {
            setStatus('Failed to load sample: ' + error.message);
        }
    });

// ---------------------------------------------------------------------------
// ONNX runtime state
// ---------------------------------------------------------------------------
const DEFAULT_ENCODER_URL = './models/encoder.onnx';
const DEFAULT_TRUNK_URL = './models/trunk_deeponet.onnx';

const onnxState = {
    encoder: null,
    trunk: null,
    loadingPromise: null,
};

async function createOnnxSession(buffer) {
    return await ort.InferenceSession.create(buffer);
}

async function loadModel(input) {
    const file = input.files[0];

    if (!file) {
        throw new Error('No file selected');
    }

    const buffer = await file.arrayBuffer();
    return await createOnnxSession(buffer);
}

async function loadModelFromUrl(url) {
    const response = await fetch(url);

    if (!response.ok) {
        throw new Error(`HTTP ${response.status} while loading ${url}`);
    }

    const buffer = await response.arrayBuffer();
    return await createOnnxSession(buffer);
}

async function ensureOnnxModelsLoaded() {
    if (onnxState.encoder && onnxState.trunk) {
        return true;
    }

    if (onnxState.loadingPromise) {
        return await onnxState.loadingPromise;
    }

    onnxState.loadingPromise = (async () => {
        setStatus('Loading bundled ONNX models…');

        try {
            const [encoder, trunk] = await Promise.all([
                loadModelFromUrl(DEFAULT_ENCODER_URL),
                loadModelFromUrl(DEFAULT_TRUNK_URL),
            ]);

            onnxState.encoder = encoder;
            onnxState.trunk = trunk;

            setStatus('Onnx models loaded from models/.');
            return true;
        } catch (error) {
            setStatus(
                'Auto-load failed. Select the ONNX files manually. ' +
                error.message
            );
            return false;
        }
    })();

    return await onnxState.loadingPromise;
}

document
    .getElementById('onnx-encoder')
    .addEventListener('change', async () => {
        try {
            onnxState.encoder = await loadModel(
                document.getElementById('onnx-encoder')
            );

            setStatus('Encoder loaded from selected file.');
        } catch (error) {
            setStatus('Encoder load failed: ' + error.message);
        }
    });

document
    .getElementById('onnx-trunk')
    .addEventListener('change', async () => {
        try {
            onnxState.trunk = await loadModel(
                document.getElementById('onnx-trunk')
            );

            setStatus('Trunk loaded from selected file.');
        } catch (error) {
            setStatus('Trunk load failed: ' + error.message);
        }
    });

// ---------------------------------------------------------------------------
// Coordinate normalization for trunk
// ---------------------------------------------------------------------------
function normCoords(positions) {
    const n = positions.length / 3;
    const output = new Float32Array(positions.length);

    for (let i = 0; i < n; i++) {
        output[i * 3] =
            (positions[i * 3] - COORD_MEAN[0]) / COORD_STD[0];

        output[i * 3 + 1] =
            (positions[i * 3 + 1] - COORD_MEAN[1]) / COORD_STD[1];

        output[i * 3 + 2] =
            (positions[i * 3 + 2] - COORD_MEAN[2]) / COORD_STD[2];
    }

    return output;
}

function denormCp(normed) {
    const output = new Float32Array(normed.length);

    for (let i = 0; i < normed.length; i++) {
        output[i] = normed[i] * FIELD_STD[1] + FIELD_MEAN[1];
    }

    return output;
}

// ---------------------------------------------------------------------------
// JS port of integrate_forces (VERIFIED — do not modify)
// ---------------------------------------------------------------------------
function integrateForcesJS(
    cpDenorm,
    wssDenorm,
    normals,
    areas,
    fullSurfaceArea
) {
    const sampledAreaSum = areas.reduce((sum, value) => sum + value, 0);
    const scaleFactor = sampledAreaSum > 0
        ? fullSurfaceArea / sampledAreaSum
        : 1.0;

    let fx = 0;
    let fy = 0;
    let fz = 0;

    let vx = 0;
    let vy = 0;
    let vz = 0;

    for (let i = 0; i < cpDenorm.length; i++) {
        const coefficient = cpDenorm[i];
        const area = areas[i];

        fx += coefficient * normals[i * 3] * area;
        fy += coefficient * normals[i * 3 + 1] * area;
        fz += coefficient * normals[i * 3 + 2] * area;

        vx += wssDenorm[i * 3] * area;
        vy += wssDenorm[i * 3 + 1] * area;
        vz += wssDenorm[i * 3 + 2] * area;
    }

    const coefficients = [
        (fx + vx) * scaleFactor / A_REF,
        (fy + vy) * scaleFactor / A_REF,
        (fz + vz) * scaleFactor / A_REF,
    ];

    return {
        cd_pred: coefficients[0],
        cs_pred: coefficients[1],
        cl_pred: coefficients[2],
    };
}

// ---------------------------------------------------------------------------
// Inference pipeline
// ---------------------------------------------------------------------------
async function runInference() {
    clearResultsDisplay();
    resetBannerForNewRun();

    const modelsReady = await ensureOnnxModelsLoaded();

    if (!modelsReady) {
        setStatus('ONNX models are not available yet.');
        return;
    }

    const file = document.getElementById('stl-upload').files[0];

    if (!file) {
        setStatus('Upload an STL geometry first.');
        return;
    }

    setStatus('Parsing STL…');

    try {
        const mesh = await parseSTL(file);

        setStatus(
            `Parsed ${mesh.vertexCount.toLocaleString()} unique vertices ` +
            `across ${mesh.faceCount.toLocaleString()} triangles. Sampling…`
        );

        const sampled = sampleForInference(mesh, N_TARGET_PTS, 42);

        const encInput = centerAndScale(sampled.positions);
        const encTensor = new ort.Tensor(
            'float32',
            encInput,
            [1, N_TARGET_PTS, 3]
        );

        const queryInput = normCoords(sampled.positions);
        const queryTensor = new ort.Tensor(
            'float32',
            queryInput,
            [1, N_TARGET_PTS, 3]
        );

        setStatus('Running encoder…');

        const embOut = await onnxState.encoder.run({
            surface_pts: encTensor,
        });

        const geomEmb = embOut.geometry_embedding;

        const embTensor = new ort.Tensor(
            'float32',
            geomEmb.data,
            [1, 1, 512]
        );

        setStatus('Running trunk…');

        const fieldOut = await onnxState.trunk.run({
            geometry_embedding: embTensor,
            query_coords: queryTensor,
        });

        const predFields = fieldOut.predicted_fields.data;

        const predCpNorm = new Float32Array(N_TARGET_PTS);
        const wssNorm = new Float32Array(N_TARGET_PTS * 3);

        for (let i = 0; i < N_TARGET_PTS; i++) {
            predCpNorm[i] = predFields[i * 6 + 1];

            wssNorm[i * 3] = predFields[i * 6 + 3];
            wssNorm[i * 3 + 1] = predFields[i * 6 + 4];
            wssNorm[i * 3 + 2] = predFields[i * 6 + 5];
        }

        const predCp = denormCp(predCpNorm);
        const wssDenorm = new Float32Array(wssNorm.length);

        for (let i = 0; i < wssNorm.length; i++) {
            const fieldIndex = 3 + (i % 3);
            wssDenorm[i] =
                wssNorm[i] * FIELD_STD[fieldIndex] + FIELD_MEAN[fieldIndex];
        }

        modeIsUpload = true;
        setCloudData(
            sampled.positions,
            predCp,
            null,
            {
                normals: sampled.normals,
                areas: sampled.areas,
                totalSurfArea: mesh.totalSurfaceArea,
                // Full uploaded STL triangles — used ONLY to render the
                // translucent body shell. Not fed to any inference input.
                shell: {
                    positions: mesh.positions,
                    triIndices: mesh.triIndices,
                },
            }
        );

        const forces = integrateForcesJS(
            predCp,
            wssDenorm,
            sampled.normals,
            sampled.areas,
            mesh.totalSurfaceArea
        );

        // Uploaded geometry NEVER shows an "actual" ground-truth value.
        queueResults({
            actual: { cd: null, cl: null, cs: null },
            pred: {
                cd: forces.cd_pred,
                cl: forces.cl_pred,
                cs: forces.cs_pred,
            },
        }, true);

        updateBanner();
        updateModeAvailability();

        document.getElementById('run-label').textContent =
            `Uploaded geometry: ${mesh.vertexCount.toLocaleString()} ` +
            `verts → ${N_TARGET_PTS} sampled`;

        setStatus(
            'Prediction complete (experimental interpolation on uploaded geometry).'
        );
    } catch (error) {
        console.error(error);
        clearResultsDisplay();
        setStatus('Inference failed: ' + error.message);
        updateBanner();
    }
}

document
    .getElementById('run-inference')
    .addEventListener('click', runInference);

// Clear stale results the INSTANT a new file is chosen, before inference starts.
document
    .getElementById('stl-upload')
    .addEventListener('change', clearResultsDisplay);

// ---------------------------------------------------------------------------
// Parametric geometry sliders (top-right) — regenerate an Ahmed body and
// re-run the SAME verified inference sequence on each change.
// ---------------------------------------------------------------------------
const paramInputs = {
    slant: document.getElementById('param-slant'),
    width: document.getElementById('param-width'),
    arc: document.getElementById('param-arc'),
};

function initParamSliders() {
    const bind = (input, def, label) => {
        input.min = def.min;
        input.max = def.max;
        input.value = def.def;
        document.getElementById(label).textContent = def.def + def.unit;
    };
    bind(paramInputs.slant, PARAM_DEFS.slantAngleDeg, 'val-slant');
    bind(paramInputs.width, PARAM_DEFS.bodyWidthMm, 'val-width');
    bind(paramInputs.arc, PARAM_DEFS.frontArcMm, 'val-arc');
}

function readParams() {
    return {
        slantAngleDeg: parseFloat(paramInputs.slant.value),
        bodyWidthMm: parseFloat(paramInputs.width.value),
        frontArcMm: parseFloat(paramInputs.arc.value),
    };
}

let paramDebounce = null;
let paramBusy = false;
let paramPending = false;

async function runParamInference() {
    if (paramBusy) {
        paramPending = true;
        return;
    }
    paramBusy = true;

    clearResultsDisplay();
    resetBannerForNewRun();

    try {
        const modelsReady = await ensureOnnxModelsLoaded();

        if (!modelsReady) {
            setStatus('ONNX models are not available yet.');
            return;
        }

        const params = readParams();
        const mesh = buildAhmedBody(params);

        modeIsUpload = true; // parametric geometry: no ground truth either
        const sampled = sampleForInference(mesh, N_TARGET_PTS, 42);

        const encInput = centerAndScale(sampled.positions);
        const encTensor = new ort.Tensor('float32', encInput, [1, N_TARGET_PTS, 3]);

        const queryInput = normCoords(sampled.positions);
        const queryTensor = new ort.Tensor('float32', queryInput, [1, N_TARGET_PTS, 3]);

        setStatus('Running encoder…');
        const embOut = await onnxState.encoder.run({ surface_pts: encTensor });
        const embTensor = new ort.Tensor('float32', embOut.geometry_embedding.data, [1, 1, 512]);

        setStatus('Running trunk…');
        const fieldOut = await onnxState.trunk.run({
            geometry_embedding: embTensor,
            query_coords: queryTensor,
        });

        const predFields = fieldOut.predicted_fields.data;

        const predCpNorm = new Float32Array(N_TARGET_PTS);
        const wssNorm = new Float32Array(N_TARGET_PTS * 3);

        for (let i = 0; i < N_TARGET_PTS; i++) {
            predCpNorm[i] = predFields[i * 6 + 1];
            wssNorm[i * 3] = predFields[i * 6 + 3];
            wssNorm[i * 3 + 1] = predFields[i * 6 + 4];
            wssNorm[i * 3 + 2] = predFields[i * 6 + 5];
        }

        const predCp = denormCp(predCpNorm);
        const wssDenorm = new Float32Array(wssNorm.length);

        for (let i = 0; i < wssNorm.length; i++) {
            const fieldIndex = 3 + (i % 3);
            wssDenorm[i] =
                wssNorm[i] * FIELD_STD[fieldIndex] + FIELD_MEAN[fieldIndex];
        }

        setCloudData(
            sampled.positions,
            predCp,
            null,
            {
                normals: sampled.normals,
                areas: sampled.areas,
                totalSurfArea: mesh.totalSurfaceArea,
                // Full parametric triangles — used ONLY to render the solid
                // surface. Not fed to any inference input.
                shell: {
                    positions: mesh.positions,
                    triIndices: mesh.triIndices,
                },
            }
        );

        const forces = integrateForcesJS(
            predCp,
            wssDenorm,
            sampled.normals,
            sampled.areas,
            mesh.totalSurfaceArea
        );

        queueResults({
            actual: { cd: null, cl: null, cs: null },
            pred: {
                cd: forces.cd_pred,
                cl: forces.cl_pred,
                cs: forces.cs_pred,
            },
        }, true);

        updateBanner();
        updateModeAvailability();

        const fmt = v => String(Math.round(v * 100) / 100);
        document.getElementById('run-label').textContent =
            `Parametric body: slant ${fmt(params.slantAngleDeg)}°, ` +
            `width ${fmt(params.bodyWidthMm)} mm, ` +
            `arc ${fmt(params.frontArcMm)} mm`;

        setStatus('Prediction complete (parametric geometry).');
    } catch (error) {
        console.error(error);
        clearResultsDisplay();
        setStatus('Inference failed: ' + error.message);
        updateBanner();
    } finally {
        paramBusy = false;
        if (paramPending) {
            paramPending = false;
            runParamInference();
        }
    }
}

function scheduleParamInference() {
    clearTimeout(paramDebounce);
    paramDebounce = setTimeout(runParamInference, 500);
}

function wireParamSliders() {
    initParamSliders();

    // number inputs mirror the slider ranges and accept exact decimal values
    const numInputs = {
        slant: document.getElementById('num-slant'),
        width: document.getElementById('num-width'),
        arc: document.getElementById('num-arc'),
    };

    // exact display: up to 2 decimals, trailing zeros trimmed
    const fmtParam = v => String(Math.round(v * 100) / 100);

    const clampToRange = (input, v) =>
        Math.min(parseFloat(input.max), Math.max(parseFloat(input.min), v));

    const bindPair = (slider, num, def, label) => {
        num.min = def.min; num.max = def.max;
        num.value = def.def;

        const syncFromSlider = () => {
            num.value = parseFloat(slider.value);
            document.getElementById(label).textContent =
                fmtParam(parseFloat(slider.value)) + def.unit;
            scheduleParamInference();
        };
        // typed values commit on Enter/blur ('change'), clamped to range
        const syncFromNumber = () => {
            const v = parseFloat(num.value);
            if (Number.isNaN(v)) { num.value = slider.value; return; }
            const c = clampToRange(slider, v);
            num.value = c;
            slider.value = c;
            document.getElementById(label).textContent = fmtParam(c) + def.unit;
            scheduleParamInference();
        };

        slider.addEventListener('input', syncFromSlider);
        num.addEventListener('change', syncFromNumber);
        num.addEventListener('keydown', e => { if (e.key === 'Enter') num.blur(); });
    };

    bindPair(paramInputs.slant, numInputs.slant, PARAM_DEFS.slantAngleDeg, 'val-slant');
    bindPair(paramInputs.width, numInputs.width, PARAM_DEFS.bodyWidthMm, 'val-width');
    bindPair(paramInputs.arc, numInputs.arc, PARAM_DEFS.frontArcMm, 'val-arc');
}

wireParamSliders();

// ---------------------------------------------------------------------------
// WebXR AR session
// ---------------------------------------------------------------------------
const arTrigger = document.getElementById('ar-button');

if (
    navigator.xr &&
    typeof navigator.xr.isSessionSupported === 'function'
) {
    navigator.xr
        .isSessionSupported('immersive-ar')
        .then(supported => {
            if (supported) {
                arTrigger.style.display = 'block';
            }
        })
        .catch(() => {});
}

arTrigger.addEventListener('click', () => {
    const button = ARButton.createButton(renderer, {
        requiredFeatures: ['local-floor'],
        optionalFeatures: ['dom-overlay'],
        domOverlay: {
            root: document.getElementById('overlay'),
        },
    });

    document.body.appendChild(button);
    arTrigger.style.display = 'none';

    setTimeout(() => button.click(), 50);
});

renderer.xr.addEventListener('sessionstart', () => {
    if (pointCloud) {
        pointCloud.material.size = POINT_SIZE_AR;
    }

    controls.enabled = false;
    hintEl.textContent = hintTextXR;
});

renderer.xr.addEventListener('sessionend', () => {
    if (pointCloud) {
        pointCloud.material.size = POINT_SIZE_DESKTOP;
    }

    controls.enabled = true;
    hintEl.textContent = hintTextDesktop;
    xrRig.position.set(0, 0, 0);   // leave the rig parked for the desktop view
    xrRig.quaternion.identity();
    xrPanel.visible = false;
});

// ---------------------------------------------------------------------------
// XR controller ray interaction
// Each controller gets a laser + cursor. The ray can:
//  (a) click/drag the DOM HUD and slider panel: the ray is intersected with
//      the head-facing screen plane (same quad the dom-overlay compositor
//      uses on Quest), mapped to CSS pixels, and real DOM events are sent to
//      whatever element sits there. Used ONLY when the platform did not
//      grant dom-overlay (e.g. the desktop emulator) — on Quest the platform
//      hit-tests the overlay natively and this path stays off to avoid
//      double input.
//  (b) grab the car geometry and rotate it with the trigger held.
// ---------------------------------------------------------------------------
const hintEl = document.getElementById('hint');
const hintTextDesktop = hintEl.textContent;
const hintTextXR = 'Aim laser + trigger: click/drag panel · grab car to rotate · left stick: move · right stick: turn';

// ---------------------------------------------------------------------------
// XR locomotion rig
// The camera (and the controller objects) are parented to this group so the
// thumbsticks can move/turn the user relative to the content. The rig sits
// at the identity transform until an XR session drives it, so the desktop
// experience (OrbitControls on the camera) is untouched.
// ---------------------------------------------------------------------------
const XR_MOVE_SPEED = 1.2;    // m/s, along the head-projected floor plane
const XR_TURN_SPEED = 1.6;    // rad/s, smooth yaw turn
const XR_STICK_DEADZONE = 0.15;

const xrRig = new THREE.Group();
xrRig.add(camera);
scene.add(xrRig);

let xrLocoLastTime = null;
const _up = new THREE.Vector3(0, 1, 0);
const _moveFwd = new THREE.Vector3();
const _moveRight = new THREE.Vector3();
const _moveDelta = new THREE.Vector3();
const _rigHead = new THREE.Vector3();
const _rigOldPos = new THREE.Vector3();
const _rigRel = new THREE.Vector3();
const _rigDq = new THREE.Quaternion();

// Reads the xr-standard thumbstick axes of every connected input source:
//   left  stick X/Y → strafe / forward-back in the head-facing direction
//   right stick X   → smooth yaw turn around the head's current position
function updateXRLocomotion(now) {
    const session = renderer.xr.getSession && renderer.xr.getSession();
    if (!session) { xrLocoLastTime = null; return; }

    const dt = xrLocoLastTime === null
        ? 0
        : Math.min((now - xrLocoLastTime) / 1000, 0.1);
    xrLocoLastTime = now;
    if (dt <= 0) return;

    let lx = 0;
    let ly = 0;
    let rx = 0;
    for (let i = 0; i < session.inputSources.length; i++) {
        const gp = session.inputSources[i].gamepad;
        if (!gp || !gp.axes || gp.axes.length < 4) continue;
        const ax = Math.abs(gp.axes[2]) > XR_STICK_DEADZONE ? gp.axes[2] : 0;
        const ay = Math.abs(gp.axes[3]) > XR_STICK_DEADZONE ? gp.axes[3] : 0;
        if (session.inputSources[i].handedness === 'left') {
            lx = ax; ly = ay;
        } else if (session.inputSources[i].handedness === 'right') {
            rx = ax;
        }
    }
    if (lx === 0 && ly === 0 && rx === 0) return;

    const cam = renderer.xr.getCamera();
    cam.getWorldDirection(_moveFwd);
    cam.getWorldPosition(_rigHead);
    _moveFwd.y = 0;                       // stay on the floor plane
    if (_moveFwd.lengthSq() < 1e-6) _moveFwd.set(0, 0, -1);
    _moveFwd.normalize();
    _moveRight.crossVectors(_moveFwd, _up);

    if (lx !== 0 || ly !== 0) {
        _moveDelta.set(0, 0, 0)
            .addScaledVector(_moveFwd, -ly)   // stick up = forward
            .addScaledVector(_moveRight, lx);
        if (_moveDelta.lengthSq() > 0) {
            xrRig.position.addScaledVector(
                _moveDelta.normalize(), XR_MOVE_SPEED * dt);
        }
    }

    if (rx !== 0) {
        // yaw the rig around the head so turning does not swing the user
        _rigOldPos.copy(xrRig.position);
        _rigDq.setFromAxisAngle(_up, -rx * XR_TURN_SPEED * dt);
        xrRig.quaternion.premultiply(_rigDq);
        _rigRel.copy(_rigOldPos).sub(_rigHead).applyQuaternion(_rigDq);
        xrRig.position.copy(_rigHead).add(_rigRel);
    }
}

// ---------------------------------------------------------------------------
// In-XR control panel (3D)
// Runtimes without dom-overlay (e.g. the IWE desktop emulator) cover the
// page during an immersive session, so the HTML HUD is not visible in the
// emulated view. This panel renders the geometry sliders and data actions
// as 3D widgets inside the scene. It hides itself whenever the runtime
// granted dom-overlay (Quest), where the real DOM HUD is composited
// natively and a 3D duplicate would be redundant.
// ---------------------------------------------------------------------------
const UP = new THREE.Vector3(0, 1, 0);

function platformOverlayActive() {
    const session = renderer.xr.getSession && renderer.xr.getSession();
    return !!session && Array.isArray(session.enabledFeatures)
        && session.enabledFeatures.includes('dom-overlay');
}

const XR_PANEL = {
    W: 0.36, H: 0.34,
    TRACK_X0: -0.115, TRACK_LEN: 0.23,
    ROW_Y: [0.075, 0.02, -0.035],
    BTN_Y: [-0.10, -0.142],
    DIST: 0.5,      // head-locked panel distance (m)
    LATERAL: -0.20, // offset to the left of the view centre (m)
    LIFT: 0.02,     // vertical offset (m)
};
const XR_PANEL_BG = 0x1c2333;
const XR_PANEL_ACCENT = 0x2563eb;
const XR_PANEL_HOVER = 0x60a5fa;

const xrPanelRows = [
    { domId: 'param-slant', def: PARAM_DEFS.slantAngleDeg, name: 'Slant' },
    { domId: 'param-width', def: PARAM_DEFS.bodyWidthMm, name: 'Width' },
    { domId: 'param-arc', def: PARAM_DEFS.frontArcMm, name: 'Front arc' },
];

function makeLabelMesh(wM, hM, pxW = 256, pxH = 64) {
    const canvas = document.createElement('canvas');
    canvas.width = pxW;
    canvas.height = pxH;
    const ctx = canvas.getContext('2d');
    const tex = new THREE.CanvasTexture(canvas);
    tex.colorSpace = THREE.SRGBColorSpace;
    const mesh = new THREE.Mesh(
        new THREE.PlaneGeometry(wM, hM),
        new THREE.MeshBasicMaterial({ map: tex, transparent: true })
    );
    mesh.userData.setText = (text, fg = '#e8ecf4', bg = null, px = 30) => {
        ctx.clearRect(0, 0, pxW, pxH);
        if (bg) {
            ctx.fillStyle = bg;
            ctx.beginPath();
            const r = 12;
            ctx.roundRect(2, 2, pxW - 4, pxH - 4, r);
            ctx.fill();
        }
        ctx.fillStyle = fg;
        ctx.font = `600 ${px}px Inter, system-ui, sans-serif`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(text, pxW / 2, pxH / 2 + 1);
        tex.needsUpdate = true;
    };
    return mesh;
}

function makeButtonMesh(label, action) {
    const btn = makeLabelMesh(0.15, 0.032, 256, 56);
    btn.userData.setText(label, '#ffffff', '#2563eb', 26);
    btn.userData.kind = 'button';
    btn.userData.action = action;
    btn.userData.baseColor = 0xffffff;
    return btn;
}

function syncXrPanelFromDom() {
    for (const row of xrPanelRows) {
        const el = document.getElementById(row.domId);
        const v = parseFloat(el.value);
        const frac = THREE.MathUtils.clamp(
            (v - row.def.min) / (row.def.max - row.def.min), 0, 1);
        row.handle.position.x =
            XR_PANEL.TRACK_X0 + frac * XR_PANEL.TRACK_LEN;
        row.label.userData.setText(
            `${row.name}: ${Math.round(v * 10) / 10}${row.def.unit}`);
    }
}

function setXrRowFrac(row, frac) {
    const el = document.getElementById(row.domId);
    const v = row.def.min + frac * (row.def.max - row.def.min);
    el.value = String(v);
    el.dispatchEvent(new Event('input', { bubbles: true }));
}

const xrPanel = new THREE.Group();
{
    const backdrop = new THREE.Mesh(
        new THREE.PlaneGeometry(XR_PANEL.W, XR_PANEL.H),
        new THREE.MeshBasicMaterial({
            color: XR_PANEL_BG, transparent: true, opacity: 0.9,
            side: THREE.DoubleSide,
        })
    );
    xrPanel.add(backdrop);

    const title = makeLabelMesh(0.30, 0.026, 512, 56);
    title.userData.setText('GEOMETRY', '#9aa4b8', null, 26);
    title.position.set(0, 0.135, 0.002);
    xrPanel.add(title);

    xrPanelRows.forEach((row, i) => {
        const y = XR_PANEL.ROW_Y[i];

        const label = makeLabelMesh(0.30, 0.02, 512, 48);
        label.position.set(0, y + 0.019, 0.002);
        xrPanel.add(label);
        row.label = label;

        const track = new THREE.Mesh(
            new THREE.BoxGeometry(XR_PANEL.TRACK_LEN, 0.005, 0.004),
            new THREE.MeshBasicMaterial({ color: 0x3a4254 })
        );
        track.position.set(
            XR_PANEL.TRACK_X0 + XR_PANEL.TRACK_LEN / 2, y, 0.004);
        track.userData.kind = 'track';
        track.userData.row = row;
        track.userData.baseColor = 0x3a4254;
        xrPanel.add(track);

        const handle = new THREE.Mesh(
            new THREE.BoxGeometry(0.012, 0.03, 0.01),
            new THREE.MeshBasicMaterial({ color: XR_PANEL_ACCENT })
        );
        handle.position.set(0, y, 0.008);
        handle.userData.kind = 'handle';
        handle.userData.row = row;
        handle.userData.baseColor = XR_PANEL_ACCENT;
        xrPanel.add(handle);
        row.handle = handle;
    });

    const xrPanelActions = {
        sample: () => document.getElementById('load-sample').click(),
        upload: () => {
            const s = renderer.xr.getSession && renderer.xr.getSession();
            if (s) s.end().catch(() => {});
            setTimeout(
                () => document.getElementById('stl-upload').click(), 300);
        },
        exit: () => {
            const s = renderer.xr.getSession && renderer.xr.getSession();
            if (s) s.end().catch(() => {});
        },
    };

    const buttons = [
        ['LOAD SAMPLE', xrPanelActions.sample, -0.085, XR_PANEL.BTN_Y[0]],
        ['UPLOAD STL', xrPanelActions.upload, 0.085, XR_PANEL.BTN_Y[0]],
        ['EXIT AR', xrPanelActions.exit, 0, XR_PANEL.BTN_Y[1]],
    ];
    for (const [name, action, x, y] of buttons) {
        const btn = makeButtonMesh(name, action);
        btn.position.set(x, y, 0.006);
        xrPanel.add(btn);
    }

    const hint = makeLabelMesh(0.32, 0.016, 512, 40);
    hint.userData.setText(
        'Slider drag re-runs the prediction', '#9aa4b8', null, 22);
    hint.position.set(0, -0.165, 0.002);
    xrPanel.add(hint);
}
xrPanel.visible = false;
scene.add(xrPanel);
document.getElementById('param-panel')
    .addEventListener('input', syncXrPanelFromDom);
syncXrPanelFromDom();

// View-locked ("HUD") panel pose: recomputed every frame from the current
// head pose, so the panel always stays in view — following head tracking on
// Quest and mouse-look in the emulator — independent of the car/scene.
const _panelPos = new THREE.Vector3();
const _panelDir = new THREE.Vector3();
const _panelRight = new THREE.Vector3();

function updateXrPanelPose() {
    const cam = renderer.xr.getCamera();
    cam.getWorldPosition(_panelPos);
    cam.getWorldDirection(_panelDir);
    _panelRight.crossVectors(_panelDir, UP).normalize();
    xrPanel.position.copy(_panelPos)
        .addScaledVector(_panelDir, XR_PANEL.DIST)
        .addScaledVector(_panelRight, XR_PANEL.LATERAL);
    xrPanel.position.y += XR_PANEL.LIFT;
    xrPanel.lookAt(_panelPos);
    xrPanel.updateMatrixWorld();
}

const xrInput = (() => {
    const RAY_FAR = 5.0;
    const raycaster = new THREE.Raycaster();
    raycaster.params.Points.threshold = 0.02;   // world units (AR-scale model ~12cm)
    const slots = [];

    // Grabbable scene content: only visible geometry, never hidden layers
    // or the flow streamlines.
    function sceneTargets() {
        const t = [];
        if (pointCloud && pointCloud.visible) t.push(pointCloud);
        if (bodyShell && bodyShell.visible) t.push(bodyShell);
        return t;
    }

    const _origin = new THREE.Vector3();
    const _dir = new THREE.Vector3();
    const _headPos = new THREE.Vector3();
    const _headDir = new THREE.Vector3();
    const _plane = new THREE.Plane();
    const _box = new THREE.Box3();
    const _ctrlQuat = new THREE.Quaternion();
    const _dq = new THREE.Quaternion();
    const _a = new THREE.Vector3();
    const _b = new THREE.Vector3();
    const _offset = new THREE.Vector3();
    const _pn = new THREE.Vector3();
    const _css = { x: 0, y: 0, world: new THREE.Vector3() };
    let xrHover = null;

    function controllerRay(ctrl) {
        ctrl.getWorldPosition(_origin);
        _dir.set(0, 0, -1).applyQuaternion(ctrl.getWorldQuaternion(_ctrlQuat));
    }

    function headPose() {
        const cam = renderer.xr.getCamera();
        cam.getWorldPosition(_headPos);
        cam.getWorldDirection(_headDir);
    }

    // Head-facing "screen" plane, 1 m ahead of the viewer — the quad a
    // dom-overlay would occupy. out receives CSS pixel coords of the ray hit
    // (plus the world hit point). Returns null when the ray misses the quad.
    function rayToCssPx(out) {
        // NOTE: normal and plane point must use different temp vectors —
        // passing _b twice would overwrite the normal before the call runs.
        _plane.setFromNormalAndCoplanarPoint(
            _b.copy(_headDir).negate(),
            _a.copy(_headPos).add(_headDir)
        );
        const hit = raycaster.ray.set(_origin, _dir).intersectPlane(_plane, _b);
        if (!hit) return null;

        const cam = renderer.xr.getCamera();
        const refCam = cam.isArrayCamera && cam.cameras.length > 0
            ? cam.cameras[0]
            : cam;
        const ndc = _a.copy(hit).project(refCam);
        if (!Number.isFinite(ndc.x) || Math.abs(ndc.x) > 1 || Math.abs(ndc.y) > 1) {
            return null;
        }

        out.x = (ndc.x + 1) / 2 * window.innerWidth;
        out.y = (1 - ndc.y) / 2 * window.innerHeight;
        out.world.copy(hit);
        return out;
    }

    function interactiveDomAt(cssX, cssY) {
        const stack = document.elementsFromPoint(cssX, cssY);
        for (const el of stack) {
            const t = el.closest && el.closest('input, button, label');
            if (t && t.closest('#overlay, #param-panel, #ar-button')) {
                return t;
            }
        }
        return null;
    }

    function setRangeFromCssX(el, cssX) {
        const rect = el.getBoundingClientRect();
        if (rect.width <= 0) return;
        const min = parseFloat(el.min);
        const max = parseFloat(el.max);
        const step = parseFloat(el.step);
        const frac = Math.min(1, Math.max(0, (cssX - rect.left) / rect.width));
        let v = min + frac * (max - min);
        if (Number.isFinite(step) && step > 0) {
            v = min + Math.round((v - min) / step) * step;
        }
        el.value = String(Math.min(max, Math.max(min, v)));
        el.dispatchEvent(new Event('input', { bubbles: true }));
    }

    function makeVisuals(ctrl) {
        const laser = new THREE.Line(
            new THREE.BufferGeometry().setFromPoints([
                new THREE.Vector3(0, 0, 0),
                new THREE.Vector3(0, 0, -1),
            ]),
            new THREE.LineBasicMaterial({
                color: 0x2563eb,
                transparent: true,
                opacity: 0.85,
                depthTest: false,
                depthWrite: false,
            })
        );
        laser.renderOrder = 998;
        laser.frustumCulled = false;
        laser.visible = false;
        ctrl.add(laser);

        const cursor = new THREE.Mesh(
            new THREE.CircleGeometry(0.0075, 24),
            new THREE.MeshBasicMaterial({
                color: 0x2563eb,
                transparent: true,
                opacity: 0.9,
                depthTest: false,
                depthWrite: false,
                side: THREE.DoubleSide,
            })
        );
        cursor.renderOrder = 999;
        cursor.visible = false;
        scene.add(cursor);
        return { laser, cursor };
    }

    function onSelectStart(slot) {
        controllerRay(slot.ctrl);
        headPose();

        // 1) In-scene 3D panel (runtimes without dom-overlay, e.g. IWE)
        if (xrPanel.visible) {
            raycaster.set(_origin, _dir);
            raycaster.far = RAY_FAR;
            const ph = raycaster.intersectObject(xrPanel, true);
            if (ph.length > 0) {
                const ud = ph[0].object.userData;
                if (ud.kind === 'track' || ud.kind === 'handle') {
                    slot.mode = 'xr-slider';
                    slot.xrRow = ud.row;
                    const lp = xrPanel.worldToLocal(ph[0].point.clone());
                    setXrRowFrac(ud.row, THREE.MathUtils.clamp(
                        (lp.x - XR_PANEL.TRACK_X0) / XR_PANEL.TRACK_LEN, 0, 1));
                    return;
                }
                if (ud.kind === 'button') {
                    ud.action();
                    slot.mode = 'xr-click';
                    return;
                }
                // inert panel part (backdrop/labels): fall through
            }
        }

        // 2) DOM HUD / sliders — emulator path only (see platformOverlayActive)
        if (!xrPanel.visible && !platformOverlayActive() && rayToCssPx(_css)) {
            const el = interactiveDomAt(_css.x, _css.y);
            if (el) {
                if (el instanceof HTMLInputElement && el.type === 'range') {
                    slot.mode = 'dom-range';
                    slot.el = el;
                    setRangeFromCssX(el, _css.x);
                } else {
                    // buttons, tabs, checkboxes, labels: a plain click suffices
                    el.click();
                    slot.mode = 'dom-click';
                }
                return;
            }
        }

        // 2) Scene grab: rotate modelGroup around its content centre
        const targets = sceneTargets();
        if (targets.length > 0) {
            raycaster.set(_origin, _dir);
            raycaster.far = RAY_FAR;
            const hits = raycaster.intersectObjects(targets, false);
            if (hits.length > 0) {
                slot.mode = 'grab';
                slot.grabHit.copy(hits[0].point);
                if (pointGeo) {
                    if (!pointGeo.boundingBox) pointGeo.computeBoundingBox();
                    modelGroup.localToWorld(
                        _b.copy(pointGeo.boundingBox.getCenter(_a)));
                    slot.grabPivot.copy(_b);
                } else {
                    _box.setFromObject(modelGroup).getCenter(slot.grabPivot);
                }
                slot.grabStartQuat.copy(modelGroup.quaternion);
                slot.grabStartPos.copy(modelGroup.position);
            }
        }
    }

    function onSelectEnd(slot) {
        if (slot.mode === 'dom-range' && slot.el) {
            slot.el.dispatchEvent(new Event('change', { bubbles: true }));
        } else if (slot.mode === 'xr-slider' && slot.xrRow) {
            document.getElementById(slot.xrRow.domId)
                .dispatchEvent(new Event('change', { bubbles: true }));
        }
        slot.mode = null;
        slot.el = null;
        slot.xrRow = null;
    }

    for (let i = 0; i < 2; i++) {
        const ctrl = renderer.xr.getController(i);
        const slot = {
            ctrl,
            visuals: makeVisuals(ctrl),
            connected: false,
            mode: null,   // null | 'dom-range' | 'dom-click' | 'grab'
            el: null,
            grabPivot: new THREE.Vector3(),
            grabHit: new THREE.Vector3(),
            grabStartQuat: new THREE.Quaternion(),
            grabStartPos: new THREE.Vector3(),
        };
        ctrl.addEventListener('connected', e => {
            slot.connected = !!e.data;
        });
        ctrl.addEventListener('disconnected', () => {
            slot.connected = false;
            slot.mode = null;
            slot.el = null;
            slot.xrRow = null;
        });
        ctrl.addEventListener('selectstart', () => onSelectStart(slot));
        ctrl.addEventListener('selectend', () => onSelectEnd(slot));
        xrRig.add(ctrl);   // locomotion rig must carry the controllers too
        slots.push(slot);
    }

    // Per-frame: move lasers/cursors, drive slider drags and model rotation.
    function update() {
        headPose();

        const panelActive =
            renderer.xr.isPresenting && !platformOverlayActive();
        xrPanel.visible = panelActive;
        if (panelActive) {
            updateXrPanelPose();
        }

        for (const slot of slots) {
            const vis = slot.visuals;
            const active = slot.connected && renderer.xr.isPresenting;
            vis.laser.visible = active;
            vis.cursor.visible = false;

            if (!active) {
                continue;
            }

            controllerRay(slot.ctrl);

            const domActive = panelActive ? false : !platformOverlayActive();
            const cssHit = domActive ? rayToCssPx(_css) : null;
            let cursorPos = null;

            if (slot.mode === 'xr-slider' && slot.xrRow) {
                xrPanel.getWorldDirection(_pn);
                _plane.setFromNormalAndCoplanarPoint(_pn, xrPanel.position);
                const hit = raycaster.ray
                    .set(_origin, _dir)
                    .intersectPlane(_plane, _b);
                if (hit) {
                    const lp = xrPanel.worldToLocal(_b.clone());
                    setXrRowFrac(slot.xrRow, THREE.MathUtils.clamp(
                        (lp.x - XR_PANEL.TRACK_X0) / XR_PANEL.TRACK_LEN, 0, 1));
                    cursorPos = hit.clone();
                }
            } else if (slot.mode === 'dom-range' && slot.el) {
                if (cssHit) {
                    setRangeFromCssX(slot.el, _css.x);
                    cursorPos = _css.world;
                }
            } else if (slot.mode === 'grab') {
                // rotate the model so the grabbed point follows the ray,
                // pivoting around the content centre
                _plane.setFromNormalAndCoplanarPoint(
                    _b.copy(_headDir).negate(), slot.grabPivot);
                const now = raycaster.ray
                    .set(_origin, _dir)
                    .intersectPlane(_plane, _b);
                if (now) {
                    _a.copy(slot.grabHit).sub(slot.grabPivot).normalize();
                    _b.sub(slot.grabPivot).normalize();
                    if (_a.lengthSq() > 0 && _b.lengthSq() > 0) {
                        _dq.setFromUnitVectors(_a, _b);
                        modelGroup.quaternion
                            .copy(_dq)
                            .multiply(slot.grabStartQuat);
                        _offset.copy(slot.grabStartPos)
                            .sub(slot.grabPivot)
                            .applyQuaternion(_dq);
                        modelGroup.position.copy(slot.grabPivot).add(_offset);
                    }
                    cursorPos = now.clone();
                }
            } else {
                if (xrHover) {
                    xrHover.material.color.setHex(xrHover.userData.baseColor);
                    xrHover = null;
                }
                if (panelActive) {
                    raycaster.set(_origin, _dir);
                    raycaster.far = RAY_FAR;
                    const ph = raycaster.intersectObject(xrPanel, true);
                    if (ph.length > 0) {
                        const ud = ph[0].object.userData;
                        if (ud.kind === 'track' || ud.kind === 'handle'
                            || ud.kind === 'button') {
                            ph[0].object.material.color
                                .setHex(XR_PANEL_HOVER);
                            xrHover = ph[0].object;
                        }
                        cursorPos = ph[0].point;
                    }
                }
                if (!cursorPos && cssHit
                    && interactiveDomAt(_css.x, _css.y)) {
                    cursorPos = _css.world;    // laser tip rests on the HUD
                }
                if (!cursorPos) {
                    const targets = sceneTargets();
                    if (targets.length > 0) {
                        raycaster.set(_origin, _dir);
                        raycaster.far = RAY_FAR;
                        const hits = raycaster
                            .intersectObjects(targets, false);
                        cursorPos = hits.length > 0 ? hits[0].point : null;
                    }
                }
            }

            // slide the laser to the hit distance; park cursor at the hit
            const tip = cursorPos || _dir.clone()
                .multiplyScalar(1.5)
                .add(_origin);
            vis.laser.scale.z = Math.min(tip.distanceTo(_origin), RAY_FAR);
            vis.cursor.position.copy(tip);
            vis.cursor.visible = true;
            vis.cursor.lookAt(_headPos);
        }
    }

    return { update };
})();

// ---------------------------------------------------------------------------
// Main loop
// ---------------------------------------------------------------------------
renderer.setAnimationLoop(() => {
    window.__XR_LOOP_TICKS__ = (window.__XR_LOOP_TICKS__ || 0) + 1;

    if (!renderer.xr.isPresenting) {
        controls.update();
    }

    if (anim.phase === 'forming' && pointGeo) {
        tickForming(performance.now());
    } else if ((anim.phase === 'flowing' || anim.phase === 'done') && flow.group) {
        tickFlow(performance.now());
    }

    if (renderer.xr.isPresenting) {
        updateXRLocomotion(performance.now());
        xrInput.update();
    }

    renderer.render(scene, camera);
});

window.addEventListener('resize', () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
    if (flow.group) {
        for (const l of flow.lines) {
            l.obj.material.resolution.set(
                renderer.domElement.width, renderer.domElement.height);
        }
    }
});

// ---------------------------------------------------------------------------
// Startup
// ---------------------------------------------------------------------------
async function start() {
    try {
        await loadStats();
        setStatus('Loaded normalizer stats.');

        const modelsReady = await ensureOnnxModelsLoaded();

        if (modelsReady) {
            setStatus('Ready. Bundled ONNX models loaded automatically.');
        } else {
            setStatus(
                'Ready, but bundled ONNX auto-load failed; select ONNX files manually.'
            );
        }
    } catch (error) {
        setStatus(
            'Warning: setup failed during startup (' + error.message + ')'
        );
    }
}

start();

// Test/debug hooks (harmless in production)
window.__TEST_CAMERA__ = () => ({ x: camera.position.x, y: camera.position.y, z: camera.position.z });

window.__TEST_XR__ = {
    panelState: () => ({
        visible: xrPanel.visible,
        headLocked: xrPanel.visible,
        dist: xrPanel.visible
            ? +xrPanel.position.distanceTo(
                renderer.xr.getCamera().getWorldPosition(new THREE.Vector3()))
                .toFixed(3)
            : null,
    }),
    headPos: () => {
        const v = new THREE.Vector3();
        renderer.xr.getCamera().getWorldPosition(v);
        return v.toArray().map(x => +x.toFixed(4));
    },
    xrPresenting: () => renderer.xr.isPresenting,
    rawSession: () => (renderer.xr.getSession && renderer.xr.getSession()) || null,
    xrLoopTicks: () => window.__XR_LOOP_TICKS__,
    sessionInfo: () => {
        const s = renderer.xr.getSession && renderer.xr.getSession();
        if (!s) return null;
        return {
            enabledFeatures: s.enabledFeatures,
            hasDomOverlayState: !!s.domOverlay,
            visibilityState: s.visibilityState,
        };
    },
    sliderValue: domId => parseFloat(document.getElementById(domId).value),
    aimControllerAtPanel: (i, lx, ly) => {
        const c = renderer.xr.getController(i);
        const target = xrPanel.localToWorld(new THREE.Vector3(lx, ly, 0.01));
        const head = renderer.xr.getCamera()
            .getWorldPosition(new THREE.Vector3());
        const dir = target.clone().sub(head).normalize();
        const origin = head.clone().addScaledVector(dir, 0.35);
        // XR controller groups run with matrixAutoUpdate=false (three.js
        // drives them via matrix.fromArray), so the synthetic pose must be
        // written into the matrix itself — updateMatrix() would rebuild it
        // from the stale position/quaternion.
        const q = new THREE.Quaternion().setFromRotationMatrix(
            new THREE.Matrix4().lookAt(origin, target, UP));
        c.matrix.compose(origin, q, new THREE.Vector3(1, 1, 1));
        c.matrixWorldNeedsUpdate = true;
        return { origin: origin.toArray(), target: target.toArray() };
    },
    fireSelect: (start, i = 0) => {
        const c = renderer.xr.getController(i);
        c.dispatchEvent({ type: start ? 'selectstart' : 'selectend' });
    },
    debugPanelHit: (lx, ly) => {
        const aim = window.__TEST_XR__.aimControllerAtPanel(0, lx, ly);
        const c = renderer.xr.getController(0);
        const origin = c.getWorldPosition(new THREE.Vector3());
        const dir = new THREE.Vector3(0, 0, -1)
            .applyQuaternion(c.getWorldQuaternion(new THREE.Quaternion()));
        const rc = new THREE.Raycaster(origin, dir, 0, 5);
        const hits = rc.intersectObject(xrPanel, true);
        return {
            aim,
            origin: origin.toArray().map(v => +v.toFixed(3)),
            dir: dir.toArray().map(v => +v.toFixed(3)),
            panelPos: xrPanel.position.toArray().map(v => +v.toFixed(3)),
            hits: hits.map(h => ({
                kind: h.object.userData.kind ?? null,
                d: +h.distance.toFixed(3),
                p: h.point.toArray().map(v => +v.toFixed(3)),
            })),
        };
    },
};
window.__TEST_CAMDIST__ = () => camera.position.distanceTo(controls.target);
window.__TEST_SCENE__ = () => ({
    cloudVisible: !!pointCloud,
    surfaceTris: bodyShell ? bodyShell.geometry.index.count / 3 : 0,
    surfaceOpacity: bodyShell ? bodyShell.material.opacity : 0,
    flowLineCount: flow.lines.length,
    pointsVisible: !!(pointCloud && pointCloud.visible),
    cloudPoints: pointGeo ? pointGeo.getAttribute('position').count : 0,
    flowVisible: !!(flow.group && flow.group.visible),
    phase: anim.phase,
    colorVar: (pointGeo && pointGeo.getAttribute('color')) ? (() => {
        const c = pointGeo.getAttribute('color').array;
        let mn = 1, mx = 0;
        for (let i = 0; i < c.length; i++) { if (c[i] < mn) mn = c[i]; if (c[i] > mx) mx = c[i]; }
        return mx - mn;
    })() : 0,
});
window.__TEST_DETAIL__ = () => {
    const out = {};
    if (bodyShell) {
        const c = bodyShell.geometry.getAttribute('color').array;
        const n = c.length / 3;
        let colored = 0, nan = 0;
        const set = new Set();
        for (let i = 0; i < n; i++) {
            const r = c[i*3], g = c[i*3+1], b = c[i*3+2];
            if (Number.isNaN(r + g + b)) { nan++; continue; }
            if (!(Math.abs(r-0.55)<0.01 && Math.abs(g-0.62)<0.01 && Math.abs(b-0.74)<0.01)) colored++;
            set.add(Math.round(r*40) + ',' + Math.round(g*40) + ',' + Math.round(b*40));
        }
        out.surface = { verts: n, colored, nan, distinctColors: set.size,
                        coverage: +(colored / n).toFixed(3) };
    }
    if (flow.lines.length && state.positions) {
        let minD = Infinity, nan = 0;
        const colSet = new Set();
        for (const l of flow.lines) {
            const a = l.pts;
            const col = l.cols;
            for (let k = 0; k < l.nPts; k++) {
                if (Number.isNaN(col[k*3] + col[k*3+1] + col[k*3+2])) nan++;
                colSet.add(Math.round(col[k*3]*20) + ',' + Math.round(col[k*3+1]*20) + ',' + Math.round(col[k*3+2]*20));
                const j = nearestSampled(a[k*3], a[k*3+1], a[k*3+2]);
                const d = Math.hypot(a[k*3] - state.positions[j*3],
                                     a[k*3+1] - state.positions[j*3+1],
                                     a[k*3+2] - state.positions[j*3+2]);
                minD = Math.min(minD, d);
            }
        }
        out.flow = { lines: flow.lines.length, minDistToSurface: +minD.toFixed(4),
                     nanColorVerts: nan, distinctLineColors: colSet.size };
    }
    return out;
};

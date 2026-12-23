// geometry_import.js — STL upload and preprocessing for live inference.
// Faithfully replicates the training pipeline's center_and_scale (centroid
// subtraction, divide by max-abs over ALL coordinates) and farthest-point
// sampling (no padding: errors if the mesh has fewer than N points).
import * as THREE from 'three';
import { STLLoader } from 'three/addons/loaders/STLLoader.js';

export const N_TARGET_PTS = 2048;

// ---------------------------------------------------------------------------
// Exact port of data/sampling/surface_sampler.py::center_and_scale
//   centroid = pts.mean(axis=0)
//   pts = pts - centroid
//   scale = np.abs(pts).max()      <-- single global scalar across ALL axes
//   if scale > 0: pts = pts / scale
// ---------------------------------------------------------------------------
export function centerAndScale(positions /*Float32Array [N*3]*/) {
    const n = positions.length / 3;
    let cx = 0, cy = 0, cz = 0;
    for (let i = 0; i < n; i++) {
        cx += positions[i * 3];
        cy += positions[i * 3 + 1];
        cz += positions[i * 3 + 2];
    }
    cx /= n; cy /= n; cz /= n;
    let scale = 0;
    for (let i = 0; i < n; i++) {
        const dx = positions[i * 3] - cx;
        const dy = positions[i * 3 + 1] - cy;
        const dz = positions[i * 3 + 2] - cz;
        scale = Math.max(scale, Math.abs(dx), Math.abs(dy), Math.abs(dz));
    }
    if (scale === 0) scale = 1;
    const out = new Float32Array(positions.length);
    for (let i = 0; i < n; i++) {
        out[i * 3]     = (positions[i * 3]     - cx) / scale;
        out[i * 3 + 1] = (positions[i * 3 + 1] - cy) / scale;
        out[i * 3 + 2] = (positions[i * 3 + 2] - cz) / scale;
    }
    return out;
}

// ---------------------------------------------------------------------------
// Farthest-point sampling (mirrors farthest_point_sample in the Python code)
// No padding: if N < target, caller must reject. Iterates in O(N*target).
// ---------------------------------------------------------------------------
function farthestPointSampleIdx(positions, target, seed = 42) {
    const N = positions.length / 3;
    if (N === target) return Array.from({ length: N }, (_, i) => i);
    if (N < target) throw new Error('Not enough points: ' + N + ' < ' + target);
    // deterministic LCG
    let s = seed >>> 0;
    const rnd = () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; };
    const selected = new Int32Array(target);
    const dist = new Float32Array(N).fill(Infinity);
    let far = Math.floor(rnd() * N);
    for (let k = 0; k < target; k++) {
        selected[k] = far;
        const fx = positions[far * 3], fy = positions[far * 3 + 1], fz = positions[far * 3 + 2];
        let best = -1, bestD = -1;
        for (let i = 0; i < N; i++) {
            const dx = positions[i * 3] - fx;
            const dy = positions[i * 3 + 1] - fy;
            const dz = positions[i * 3 + 2] - fz;
            const d = dx * dx + dy * dy + dz * dz;
            if (d < dist[i]) dist[i] = d;
            if (dist[i] > bestD) { bestD = dist[i]; best = i; }
        }
        far = best;
    }
    return Array.from(selected);
}

// ---------------------------------------------------------------------------
// Parse an STL file into a deduplicated vertex set with per-vertex normals
// and approximate per-vertex areas.
// ---------------------------------------------------------------------------
export async function parseSTL(file) {
    const stl = new STLLoader();
    const geo = await stl.loadAsync(URL.createObjectURL(file));
    // Non-indexed geometry: every 3 consecutive vertices form a triangle.
    const posAttr = geo.getAttribute('position');
    const triCount = posAttr.count / 3;

    // Deduplicate vertices by exact coordinate
    const map = new Map();
    const verts = [];       // flat unique vertices [x,y,z,...]
    const triIdx = new Int32Array(posAttr.count);
    for (let i = 0; i < posAttr.count; i++) {
        const x = posAttr.getX(i), y = posAttr.getY(i), z = posAttr.getZ(i);
        const key = x.toFixed(9) + ',' + y.toFixed(9) + ',' + z.toFixed(9);
        let idx = map.get(key);
        if (idx === undefined) {
            idx = verts.length / 3;
            map.set(key, idx);
            verts.push(x, y, z);
        }
        triIdx[i] = idx;
    }
    const positions = new Float32Array(verts);
    const NV = positions.length / 3;

    // Per-face normal + area; accumulate to vertices.
    const vnx = new Float32Array(NV), vny = new Float32Array(NV), vnz = new Float32Array(NV);
    const varea = new Float32Array(NV);
    let totalArea = 0;
    for (let t = 0; t < triCount; t++) {
        const i = triIdx[t * 3], j = triIdx[t * 3 + 1], k = triIdx[t * 3 + 2];
        const ax = positions[i*3], ay = positions[i*3+1], az = positions[i*3+2];
        const bx = positions[j*3], by = positions[j*3+1], bz = positions[j*3+2];
        const cx = positions[k*3], cy = positions[k*3+1], cz = positions[k*3+2];
        const e1x = bx - ax, e1y = by - ay, e1z = bz - az;
        const e2x = cx - ax, e2y = cy - ay, e2z = cz - az;
        const cxv = e1y * e2z - e1z * e2y;
        const cyv = e1z * e2x - e1x * e2z;
        const czv = e1x * e2y - e1y * e2x;
        const len = Math.hypot(cxv, cyv, czv);
        const area = len / 2;
        totalArea += area;
        if (len > 0) {
            const nxu = cxv / len, nyu = cyv / len, nzu = czv / len;
            for (const v of [i, j, k]) { vnx[v] += nxu; vny[v] += nyu; vnz[v] += nzu; varea[v] += area / 3; }
        }
    }
    // Normalize per-vertex normals
    for (let v = 0; v < NV; v++) {
        const l = Math.hypot(vnx[v], vny[v], vnz[v]);
        if (l > 0) { vnx[v] /= l; vny[v] /= l; vnz[v] /= l; }
    }

    const vertexNormals = new Float32Array(
        [...Array(NV)].flatMap((_, v) => [vnx[v], vny[v], vnz[v]])
    );

    enforceDatasetNormalConvention(positions, vertexNormals, triIdx, 'STL normals');

    return {
        positions,                       // Float32Array [NV*3] deduplicated, raw STL units
        normals: vertexNormals,

        areas: varea,                    // Float32Array [NV]  (approximate, per-vertex share)
        totalSurfaceArea: totalArea,
        vertexCount: NV,
        faceCount: triCount,
        // Renderable triangle indices into `positions` — visualization only,
        // used to build the translucent body shell. Not used by inference.
        triIndices: triIdx,
    };
}

// ---------------------------------------------------------------------------
// Orientation auto-correction (shared by parseSTL and the parametric
// geometry generator).
//
// The verified force-integration formula was calibrated against the
// dataset's CFD surface meshes (boundary_*.vtp), whose normals point
// INWARD (toward the mesh centroid) — confirmed on the raw data: 100% of
// VTP faces have (faceCenter - centroid)·normal < 0. Mesh winding is not
// guaranteed to match; an opposite winding flips the sign of
// sum(Cp * n * A) and hence of Cd/Cl/Cs.
//
// Per-mesh check: dot each face normal with (faceCenter - centroid). If
// the MAJORITY is positive (outward-pointing, the common STL convention),
// flip ALL vertex normals to inward so they match the dataset convention.
// If already majority-inward, leave unchanged.
// Mutates `vertexNormals` in place; returns 'flipped' or 'kept'.
// ---------------------------------------------------------------------------
export function enforceDatasetNormalConvention(
    positions,       // Float32Array [NV*3]
    vertexNormals,   // Float32Array [NV*3]
    triIdx,          // Int32Array/Array [triCount*3]
    label = 'mesh'
) {
    const NV = positions.length / 3;
    const triCount = triIdx.length / 3;

    let ccx = 0, ccy = 0, ccz = 0;
    for (let v = 0; v < NV; v++) {
        ccx += positions[v * 3]; ccy += positions[v * 3 + 1]; ccz += positions[v * 3 + 2];
    }
    ccx /= NV; ccy /= NV; ccz /= NV;

    let outwardVotes = 0, inwardVotes = 0;
    for (let t = 0; t < triCount; t++) {
        const i = triIdx[t * 3], j = triIdx[t * 3 + 1], k = triIdx[t * 3 + 2];
        const ax = positions[i*3], ay = positions[i*3+1], az = positions[i*3+2];
        const bx = positions[j*3], by = positions[j*3+1], bz = positions[j*3+2];
        const cx = positions[k*3], cy = positions[k*3+1], cz = positions[k*3+2];
        const e1x = bx - ax, e1y = by - ay, e1z = bz - az;
        const e2x = cx - ax, e2y = cy - ay, e2z = cz - az;
        const nx = e1y * e2z - e1z * e2y;
        const ny = e1z * e2x - e1x * e2z;
        const nz = e1x * e2y - e1y * e2x;
        const fcx = (ax + bx + cx) / 3 - ccx;
        const fcy = (ay + by + cy) / 3 - ccy;
        const fcz = (az + bz + cz) / 3 - ccz;
        if (nx * fcx + ny * fcy + nz * fcz > 0) outwardVotes++; else inwardVotes++;
    }

    let result;
    if (outwardVotes > inwardVotes) {
        for (let v = 0; v < NV; v++) {
            vertexNormals[v * 3] = -vertexNormals[v * 3];
            vertexNormals[v * 3 + 1] = -vertexNormals[v * 3 + 1];
            vertexNormals[v * 3 + 2] = -vertexNormals[v * 3 + 2];
        }
        result = 'flipped';
        console.log(
            `${label}: flipped (${outwardVotes}/${triCount} faces outward ` +
            `-> inverted to match inward dataset convention)`
        );
    } else {
        result = 'kept';
        console.log(
            `${label}: kept (${inwardVotes}/${triCount} faces already ` +
            `inward, matching dataset convention)`
        );
    }
    return result;
}

// ---------------------------------------------------------------------------
// Sample exactly target points from the mesh (error instead of padding).
// Returns sampled positions + aligned normals + areas.
// ---------------------------------------------------------------------------
export function sampleForInference(mesh, target = N_TARGET_PTS, seed = 42) {
    if (mesh.vertexCount < target) {
        throw new Error(
            `Uploaded mesh has only ${mesh.vertexCount} unique vertices, but ${target} are required. ` +
            `Provide a mesh with at least ${target} vertices (no padding: matches training pipeline behavior).`
        );
    }
    const sel = farthestPointSampleIdx(mesh.positions, target, seed);
    const n = sel.length;
    const pos = new Float32Array(n * 3);
    const nrm = new Float32Array(n * 3);
    const ara = new Float32Array(n);
    for (let i = 0; i < n; i++) {
        const s = sel[i];
        pos[i*3]   = mesh.positions[s*3];
        pos[i*3+1] = mesh.positions[s*3+1];
        pos[i*3+2] = mesh.positions[s*3+2];
        nrm[i*3]   = mesh.normals[s*3];
        nrm[i*3+1] = mesh.normals[s*3+1];
        nrm[i*3+2] = mesh.normals[s*3+2];
        ara[i]     = mesh.areas[s];
    }
    return { positions: pos, normals: nrm, areas: ara, count: n };
}

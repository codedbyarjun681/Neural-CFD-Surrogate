// parametric_body.js — parametric Ahmed-body mesh generator for the
// interactive "explore geometry" sliders. Produces a surface mesh in the
// SAME output shape as parseSTL() (positions/normals/areas/totalSurfaceArea/
// vertexCount/faceCount) so the verified sampling and inference pipeline is
// reused unchanged.
//
// Coordinate frame matches the AhmedML dataset STLs (meters):
//   x: streamwise, body spans [-L, 0], front (stagnation) at min-x
//   y: lateral, centered at 0
//   z: up, body bottom at GROUND_Z, flat below, slant cuts the rear top
import { enforceDatasetNormalConvention } from './geometry_import.js';

// Fixed dimensions from dataset means (m) — only the three slider
// parameters vary.
const BODY_LEN = 1.00;      // body-length mean 0.995
const BODY_H = 0.283;       // body-height mean 0.283
const GROUND_Z = 0.05;      // underbody clearance, matches dataset STLs

// Slider parameter ranges from the 150 dataset runs (geo_parameters_*.csv)
export const PARAM_DEFS = {
    slantAngleDeg: { min: 6.6, max: 68.5, def: 25.0, unit: '°' },
    bodyWidthMm: { min: 300.8, max: 500.0, def: 400.0, unit: ' mm' },
    frontArcMm: { min: 160.2, max: 239.8, def: 200.0, unit: ' mm' },
};

// Grid resolution (per panel). Chosen so deduplicated-only-where-exact
// vertex count stays comfortably above the encoder's 2048-point minimum.
const NX = 52, NY = 16, NZ = 14;

export function buildAhmedBody({ slantAngleDeg, bodyWidthMm, frontArcMm }) {
    const W = bodyWidthMm / 1000;
    const r = frontArcMm / 2000;          // front rounding radius
    const theta = slantAngleDeg * Math.PI / 180;

    const x0 = -BODY_LEN, x1 = 0;
    const z0 = GROUND_Z, z1 = GROUND_Z + BODY_H;

    // Rear slant: the slant SURFACE length is constant (classic Ahmed
    // construction; dataset mean slant-surface-length = 0.206 m). The slant
    // angle determines its streamwise run and vertical drop, which moves
    // the flat-roof -> slant transition point along x.
    const SLANT_SURF = 0.206;
    let slantLen = SLANT_SURF * Math.cos(theta);       // streamwise run
    let slantDrop = SLANT_SURF * Math.sin(theta);       // vertical drop
    if (slantDrop > BODY_H - 0.03) {                    // never cut full height
        slantDrop = BODY_H - 0.03;
        slantLen = slantDrop / Math.tan(theta);
    }
    const zRear = z1 - slantDrop;

    const zTop = x =>
        x > x1 - slantLen ? z1 - slantDrop * (x - (x1 - slantLen)) / slantLen : z1;

    const rr = Math.min(r, W / 2 - 0.01, BODY_H - 0.02);
    // Rounded front section (Ahmed construction): the front cap curves back
    // in x near ALL FOUR edges (top, bottom, both sides) with radius rr
    // (dataset "front-arc-diameter" / 2), blending the flat central face
    // smoothly into the top/bottom/side panels.
    const frontOffset = (y, z) => {
        let ox = 0;
        if (z > z1 - rr) {
            const dz = z - (z1 - rr);                    // top rounding
            ox = Math.max(ox, rr - Math.sqrt(Math.max(0, rr * rr - dz * dz)));
        }
        if (z < z0 + rr) {
            const dz = (z0 + rr) - z;                    // bottom rounding
            ox = Math.max(ox, rr - Math.sqrt(Math.max(0, rr * rr - dz * dz)));
        }
        const ay = Math.abs(y);
        if (ay > W / 2 - rr) {
            const dy = ay - (W / 2 - rr);                // side rounding
            ox = Math.max(ox, rr - Math.sqrt(Math.max(0, rr * rr - dy * dy)));
        }
        return ox;
    };
    const xFrontEdge = x0 + rr;

    // ---- panel assembly -------------------------------------------------
    const positions = [];
    const triIdx = [];

    // All panels must wind the SAME way (triangles CCW seen from outside).
    // addGrid's face normal is (u-dir) x (v-dir); panels whose parametric
    // axes make that normal point INWARD are emitted with swapped winding
    // (flip=true: swap the 2nd/3rd vertex of each triangle).
    function addGrid(nu, nv, pointAt, flip = false) {
        const base = positions.length / 3;
        for (let iu = 0; iu <= nu; iu++) {
            for (let iv = 0; iv <= nv; iv++) {
                const p = pointAt(iu / nu, iv / nv);
                positions.push(p[0], p[1], p[2]);
            }
        }
        for (let iu = 0; iu < nu; iu++) {
            for (let iv = 0; iv < nv; iv++) {
                const a = base + iu * (nv + 1) + iv;
                const b = a + (nv + 1);
                if (flip) {
                    triIdx.push(a, a + 1, b, b, a + 1, b + 1);
                } else {
                    triIdx.push(a, b, a + 1, b, b + 1, a + 1);
                }
            }
        }
    }

    // top + slant (z = zTop(x)) — u=+x, v=+y -> normal +z (outward)
    addGrid(NX, NY, (u, v) => {
        const x = xFrontEdge + u * (x1 - xFrontEdge);
        const y = -W / 2 + v * W;
        return [x, y, zTop(x)];
    });
    // bottom — same axes give +z (inward here) -> flip winding
    addGrid(NX, NY, (u, v) => {
        const x = xFrontEdge + u * (x1 - xFrontEdge);
        const y = -W / 2 + v * W;
        return [x, y, z0];
    }, true);
    // side wall y=+W/2 — u=+x, v=+z -> normal -y (inward here) -> flip
    addGrid(NX, NZ, (u, v) => {
        const x = xFrontEdge + u * (x1 - xFrontEdge);
        return [x, W / 2, z0 + v * (zTop(x) - z0)];
    }, true);
    // side wall y=-W/2 — same axes -> -y (outward here)
    addGrid(NX, NZ, (u, v) => {
        const x = xFrontEdge + u * (x1 - xFrontEdge);
        return [x, -W / 2, z0 + v * (zTop(x) - z0)];
    });
    // rear face (vertical closure below the slant) — u=+y, v=+z -> +x (outward)
    addGrid(NY, NZ, (u, v) => {
        const y = -W / 2 + u * W;
        return [x1, y, z0 + v * (zRear - z0)];
    });
    // rounded front cap — u=+y, v=+z -> +x (inward at the nose) -> flip
    addGrid(NY, NZ, (u, v) => {
        const y = -W / 2 + u * W;
        const z = z0 + v * (z1 - z0);
        return [x0 + frontOffset(y, z), y, z];
    }, true);

    const posArr = new Float32Array(positions);
    const idxArr = new Int32Array(triIdx);
    const vcount = posArr.length / 3;
    const triCount = triIdx.length / 3;

    // ---- vertex normals + areas (same scheme as parseSTL) ---------------
    const normals = new Float32Array(posArr.length);
    const areas = new Float32Array(vcount);
    let totalArea = 0;
    for (let t = 0; t < triCount; t++) {
        const i = idxArr[t * 3], j = idxArr[t * 3 + 1], k = idxArr[t * 3 + 2];
        const ax = posArr[i*3], ay = posArr[i*3+1], az = posArr[i*3+2];
        const bx = posArr[j*3], by = posArr[j*3+1], bz = posArr[j*3+2];
        const cx = posArr[k*3], cy = posArr[k*3+1], cz = posArr[k*3+2];
        const e1x = bx - ax, e1y = by - ay, e1z = bz - az;
        const e2x = cx - ax, e2y = cy - ay, e2z = cz - az;
        const nx = e1y * e2z - e1z * e2y;
        const ny = e1z * e2x - e1x * e2z;
        const nz = e1x * e2y - e1y * e2x;
        const len = Math.hypot(nx, ny, nz);
        const area = len / 2;
        totalArea += area;
        if (len > 0) {
            const ux = nx / len, uy = ny / len, uz = nz / len;
            for (const v of [i, j, k]) {
                normals[v*3] += ux; normals[v*3+1] += uy; normals[v*3+2] += uz;
                areas[v] += area / 3;
            }
        }
    }
    for (let v = 0; v < vcount; v++) {
        const l = Math.hypot(normals[v*3], normals[v*3+1], normals[v*3+2]);
        if (l > 0) { normals[v*3] /= l; normals[v*3+1] /= l; normals[v*3+2] /= l; }
    }

    enforceDatasetNormalConvention(posArr, normals, idxArr, 'parametric body');

    return {
        positions: posArr,
        normals,
        areas,
        totalSurfaceArea: totalArea,
        vertexCount: vcount,
        faceCount: triCount,
        triIndices: idxArr,   // full triangle connectivity for rendering
    };
}

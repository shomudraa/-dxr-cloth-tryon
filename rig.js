// Maps camera body joints to garment pins and body capsules for the NeDO solver.
// Sim space: metres, y up, person faces +z. Rest = Style3D female A pose (faces +z, left = +x).

export const REST = {
  0: [0, 1.62, 0.08], 11: [0.17, 1.43, -0.01], 12: [-0.17, 1.43, -0.01],
  13: [0.30, 1.18, -0.01], 14: [-0.30, 1.18, -0.01], 15: [0.415, 0.95, 0.045], 16: [-0.415, 0.95, 0.045],
  23: [0.09, 0.93, 0], 24: [-0.09, 0.93, 0], 25: [0.09, 0.5, 0], 26: [-0.09, 0.5, 0], 27: [0.1, 0.08, 0], 28: [-0.1, 0.08, 0],
};

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]], add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const mul = (a, s) => [a[0] * s, a[1] * s, a[2] * s], dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const len = a => Math.hypot(a[0], a[1], a[2]), norm = a => { const l = len(a) || 1; return mul(a, 1 / l); };
const lerp = (a, b, t) => add(a, mul(sub(b, a), t));
export const V3 = { sub, add, mul, dot, cross, len, norm, lerp };

// body frame: origin + orthonormal axes + per-axis scale
function frame(J, a, b, c, d, ref) { // a,b = left/right pair at origin, c,d = pair for the up direction
  const o = lerp(J[a], J[b], 0.5), o2 = lerp(J[c], J[d], 0.5);
  let up = norm(sub(o, o2)); let r = sub(J[a], J[b]); r = norm(sub(r, mul(up, dot(r, up))));
  const f = cross(r, up);
  const s = ref ? [len(sub(J[a], J[b])) / ref.w, len(sub(o, o2)) / ref.h] : [1, 1];
  return { o, r, up, f, sx: s[0], sy: s[1], w: len(sub(J[a], J[b])), h: len(sub(o, o2)) };
}
const toLocal = (F, p) => { const d = sub(p, F.o); return [dot(d, F.r), dot(d, F.up), dot(d, F.f)]; };
const toWorld = (F, l) => add(F.o, add(mul(F.r, l[0] * F.sx), add(mul(F.up, l[1] * F.sy), mul(F.f, l[2] * F.sx))));
function rotBetween(a, b, v) { // rotate v by the minimal rotation taking unit a to unit b
  const k = cross(a, b), s = len(k), c = dot(a, b); if (s < 1e-8) return c > 0 ? v : mul(v, -1);
  const kn = mul(k, 1 / s); return add(add(mul(v, c), mul(cross(kn, v), s)), mul(kn, dot(kn, v) * (1 - c)));
}

function boundaryLoops(F, N) {
  const ec = new Map();
  for (let t = 0; t < F.length; t += 3) for (const [a, b] of [[F[t], F[t + 1]], [F[t + 1], F[t + 2]], [F[t + 2], F[t]]]) {
    const k = a < b ? a * N + b : b * N + a; ec.set(k, (ec.get(k) || 0) + 1);
  }
  const adj = new Map();
  for (const [k, c] of ec) if (c === 1) { const a = Math.floor(k / N), b = k % N;
    (adj.get(a) || adj.set(a, []).get(a)).push(b); (adj.get(b) || adj.set(b, []).get(b)).push(a); }
  const seen = new Set(), loops = [];
  for (const s of adj.keys()) { if (seen.has(s)) continue; const st = [s], comp = [];
    while (st.length) { const v = st.pop(); if (seen.has(v)) continue; seen.add(v); comp.push(v); st.push(...adj.get(v)); } loops.push(comp); }
  return loops;
}

export class Rig {
  constructor(V, F, kind) {
    this.V = V; this.F = F; this.kind = kind; const N = V.length / 3; this.N = N;
    const p = i => [V[i * 3], V[i * 3 + 1], V[i * 3 + 2]];
    this.restTorso = frame(REST, 11, 12, 23, 24); this.restHip = frame(REST, 23, 24, 11, 12);
    const loops = boundaryLoops(F, N).map(l => ({ l, c: l.map(p).reduce(add, [0, 0, 0]).map(x => x / l.length) }));
    const pins = [], bind = [];
    if (kind === 'skirt') {
      const waist = loops.reduce((a, b) => a.c[1] > b.c[1] ? a : b); const wy = waist.c[1];
      for (let i = 0; i < N; i++) if (V[i * 3 + 1] > wy - 0.035) { pins.push(i); bind.push({ b: 'hip', l: toLocal(this.restHip, p(i)) }); }
      this.base = 'hip';
    } else {
      const neck = loops.reduce((a, b) => a.c[1] > b.c[1] ? a : b); const ny = neck.c[1];
      for (let i = 0; i < N; i++) { const v = p(i); if (v[1] > ny - 0.075 && Math.abs(v[0]) < 0.19) { pins.push(i); bind.push({ b: 'torso', l: toLocal(this.restTorso, v) }); } }
      this.base = 'torso';
    }
    this.pins = pins; this.bind = bind;
    // skinning weights to bones (torso/hip frame + limbs), and attachment strength per vertex
    this.bones = kind === 'skirt' ? [['base'], ['limb', 23, 25], ['limb', 24, 26]] : [['base'], ['limb', 11, 13], ['limb', 13, 15], ['limb', 12, 14], ['limb', 14, 16]];
    const segD = (q, a, b, r) => { const ab = sub(b, a), t = Math.max(0, Math.min(1, dot(sub(q, a), ab) / dot(ab, ab))); return Math.max(len(sub(q, add(a, mul(ab, t)))) - r, 0.004); };
    const nm = [0, 1.5, 0], hm = lerp(REST[23], REST[24], .5);
    this.W = new Float32Array(N * this.bones.length); this.A = new Float32Array(N);
    const ys = []; for (let i = 0; i < N; i++) ys.push(V[i * 3 + 1]); const ymin = Math.min(...ys), ymax = Math.max(...ys);
    for (let i = 0; i < N; i++) {
      const q = p(i); let tot = 0;
      const d = this.bones.map(bn => bn[0] === 'base' ? (kind === 'skirt' ? segD(q, hm, add(hm, [0, -0.6, 0]), 0.14) : segD(q, nm, hm, 0.13)) : segD(q, REST[bn[1]], REST[bn[2]], 0.055));
      d.forEach((v, k) => { const w = 1 / v ** 4; this.W[i * this.bones.length + k] = w; tot += w; });
      for (let k = 0; k < this.bones.length; k++) this.W[i * this.bones.length + k] /= tot;
      const h = (q[1] - ymin) / (ymax - ymin); // 0 at hem, 1 at top
      this.A[i] = kind === 'skirt' ? 0.04 + 0.96 * h ** 3 : 0.12 + 0.88 * Math.min(1, h * 1.6);
    }
  }
  skin(J) { // linear blend skinning of the rest garment onto the live body
    const fr = this.frames(J), F = fr[this.base], R = this.base === 'hip' ? this.restHip : this.restTorso, nb = this.bones.length, N = this.N;
    const rot = v => [dot(v, R.r), dot(v, R.up), dot(v, R.f)], torsoRot = v => { const l = rot(v); return add(mul(F.r, l[0]), add(mul(F.up, l[1]), mul(F.f, l[2]))); };
    const limb = this.bones.map(bn => { if (bn[0] === 'base') return null; const a0 = REST[bn[1]], b0 = REST[bn[2]];
      const d0 = norm(torsoRot(sub(b0, a0))), d1 = norm(sub(J[bn[2]], J[bn[1]])); return { a0, a1: J[bn[1]], d0, d1 }; });
    const out = new Float32Array(N * 3);
    for (let i = 0; i < N; i++) {
      const q = [this.V[i * 3], this.V[i * 3 + 1], this.V[i * 3 + 2]]; let acc = [0, 0, 0];
      for (let k = 0; k < nb; k++) { const w = this.W[i * nb + k]; if (w < 1e-3) continue;
        let t; if (!limb[k]) t = toWorld(F, toLocal(R, q)); else { const L = limb[k]; t = add(L.a1, mul(rotBetween(L.d0, L.d1, torsoRot(sub(q, L.a0))), F.sx)); }
        acc = add(acc, mul(t, w)); }
      out.set(acc, i * 3);
    }
    return out;
  }
  frames(J) {
    return { torso: frame(J, 11, 12, 23, 24, this.restTorso), hip: frame(J, 23, 24, 11, 12, this.restHip) };
  }
  pinTargets(J) {
    const fr = this.frames(J), out = new Float32Array(this.pins.length * 3);
    const fa = side => { const e = side === 'L' ? 13 : 14, w = side === 'L' ? 15 : 16; return { w: J[w], d0: norm(sub(REST[w], REST[e])), d1: norm(sub(J[w], J[e])) }; };
    const arms = { L: fa('L'), R: fa('R') };
    this.bind.forEach((b, k) => {
      let t;
      if (b.b === 'torso' || b.b === 'hip') t = toWorld(fr[b.b], b.l);
      else { const a = arms[b.b.slice(5)]; t = add(a.w, mul(rotBetween(a.d0, a.d1, b.off), fr.torso.sx)); }
      out.set(t, k * 3);
    });
    return out;
  }
  matrix(J) { // column-major 4x4: rest space -> live space for the base frame
    const F = this.frames(J)[this.base], R = this.base === 'hip' ? this.restHip : this.restTorso;
    // world = F.o + Rf*diag(s)*(Rr^T (p - R.o))
    const A = [0, 1, 2].map(c => [0, 1, 2].map(rw => F.r[rw] * F.sx * R.r[c] + F.up[rw] * F.sy * R.up[c] + F.f[rw] * F.sx * R.f[c]));
    const t = [0, 1, 2].map(rw => F.o[rw] - (A[0][rw] * R.o[0] + A[1][rw] * R.o[1] + A[2][rw] * R.o[2]));
    return [...A[0], 0, ...A[1], 0, ...A[2], 0, ...t, 1];
  }
  initial(J) { return this.skin(J); }
  initialRigid(J) { // whole garment placed with the base frame
    const F = this.frames(J)[this.base], R = this.base === 'hip' ? this.restHip : this.restTorso, out = new Float32Array(this.N * 3);
    for (let i = 0; i < this.N; i++) out.set(toWorld(F, toLocal(R, [this.V[i * 3], this.V[i * 3 + 1], this.V[i * 3 + 2]])), i * 3);
    return out;
  }
  capsules(J) {
    const s = this.frames(J).torso.sx, c = (a, b, r) => ({ a, b, r: r * s });
    const shM = lerp(J[11], J[12], .5), hpM = lerp(J[23], J[24], .5);
    return [
      c(lerp(shM, J[11], .45), lerp(hpM, J[23], .6), 0.075), c(lerp(shM, J[12], .45), lerp(hpM, J[24], .6), 0.075),
      c(add(shM, mul(sub(shM, hpM), 0.12)), hpM, 0.08),
      c(J[11], J[13], 0.04), c(J[12], J[14], 0.04), c(J[13], J[15], 0.033), c(J[14], J[16], 0.033),
      c(J[23], J[25], 0.07), c(J[24], J[26], 0.07), c(J[25], J[27], 0.048), c(J[26], J[28], 0.048),
    ];
  }
}

// Synthetic moving pose in sim space (for the demo and tests)
export function demoJoints(t) {
  const turn = 0.5 * Math.sin(t * 0.8), step = Math.sin(t * 2.2), raise = Math.max(0, Math.sin(t * 0.6)) * 0.9;
  const J = {};
  for (const k in REST) J[k] = REST[k].slice();
  // arms: swing and lift
  for (const [s, e, w, sg] of [[11, 13, 15, 1], [12, 14, 16, -1]]) {
    const ang = raise * (sg > 0 ? 1 : 0.4) + 0.15 * step * sg;
    const th = sg * ang, rot = v => { const d = sub(v, J[s]), c = Math.cos(th), sn = Math.sin(th); return add(J[s], [d[0] * c - d[1] * sn, d[0] * sn + d[1] * c, d[2]]); };
    J[e] = rot(J[e]); J[w] = rot(J[w]); J[w][2] += 0.15 * step * sg;
  }
  J[25][2] += 0.12 * step; J[26][2] -= 0.12 * step; J[27][2] += 0.2 * step; J[28][2] -= 0.2 * step;
  const c = Math.cos(turn), sn = Math.sin(turn), sway = 0.1 * Math.sin(t * 0.5);
  for (const k in J) { const [x, y, z] = J[k]; J[k] = [x * c + z * sn + sway, y + 0.015 * Math.sin(t * 4.4), -x * sn + z * c]; }
  return J;
}

export function mat4Inv(m) { // general 4x4 inverse, column-major
  const inv = new Array(16), a = m;
  inv[0] = a[5]*a[10]*a[15]-a[5]*a[11]*a[14]-a[9]*a[6]*a[15]+a[9]*a[7]*a[14]+a[13]*a[6]*a[11]-a[13]*a[7]*a[10];
  inv[4] = -a[4]*a[10]*a[15]+a[4]*a[11]*a[14]+a[8]*a[6]*a[15]-a[8]*a[7]*a[14]-a[12]*a[6]*a[11]+a[12]*a[7]*a[10];
  inv[8] = a[4]*a[9]*a[15]-a[4]*a[11]*a[13]-a[8]*a[5]*a[15]+a[8]*a[7]*a[13]+a[12]*a[5]*a[11]-a[12]*a[7]*a[9];
  inv[12] = -a[4]*a[9]*a[14]+a[4]*a[10]*a[13]+a[8]*a[5]*a[14]-a[8]*a[6]*a[13]-a[12]*a[5]*a[10]+a[12]*a[6]*a[9];
  inv[1] = -a[1]*a[10]*a[15]+a[1]*a[11]*a[14]+a[9]*a[2]*a[15]-a[9]*a[3]*a[14]-a[13]*a[2]*a[11]+a[13]*a[3]*a[10];
  inv[5] = a[0]*a[10]*a[15]-a[0]*a[11]*a[14]-a[8]*a[2]*a[15]+a[8]*a[3]*a[14]+a[12]*a[2]*a[11]-a[12]*a[3]*a[10];
  inv[9] = -a[0]*a[9]*a[15]+a[0]*a[11]*a[13]+a[8]*a[1]*a[15]-a[8]*a[3]*a[13]-a[12]*a[1]*a[11]+a[12]*a[3]*a[9];
  inv[13] = a[0]*a[9]*a[14]-a[0]*a[10]*a[13]-a[8]*a[1]*a[14]+a[8]*a[2]*a[13]+a[12]*a[1]*a[10]-a[12]*a[2]*a[9];
  inv[2] = a[1]*a[6]*a[15]-a[1]*a[7]*a[14]-a[5]*a[2]*a[15]+a[5]*a[3]*a[14]+a[13]*a[2]*a[7]-a[13]*a[3]*a[6];
  inv[6] = -a[0]*a[6]*a[15]+a[0]*a[7]*a[14]+a[4]*a[2]*a[15]-a[4]*a[3]*a[14]-a[12]*a[2]*a[7]+a[12]*a[3]*a[6];
  inv[10] = a[0]*a[5]*a[15]-a[0]*a[7]*a[13]-a[4]*a[1]*a[15]+a[4]*a[3]*a[13]+a[12]*a[1]*a[7]-a[12]*a[3]*a[5];
  inv[14] = -a[0]*a[5]*a[14]+a[0]*a[6]*a[13]+a[4]*a[1]*a[14]-a[4]*a[2]*a[13]-a[12]*a[1]*a[6]+a[12]*a[2]*a[5];
  inv[3] = -a[1]*a[6]*a[11]+a[1]*a[7]*a[10]+a[5]*a[2]*a[11]-a[5]*a[3]*a[10]-a[9]*a[2]*a[7]+a[9]*a[3]*a[6];
  inv[7] = a[0]*a[6]*a[11]-a[0]*a[7]*a[10]-a[4]*a[2]*a[11]+a[4]*a[3]*a[10]+a[8]*a[2]*a[7]-a[8]*a[3]*a[6];
  inv[11] = -a[0]*a[5]*a[11]+a[0]*a[7]*a[9]+a[4]*a[1]*a[11]-a[4]*a[3]*a[9]-a[8]*a[1]*a[7]+a[8]*a[3]*a[5];
  inv[15] = a[0]*a[5]*a[10]-a[0]*a[6]*a[9]-a[4]*a[1]*a[10]+a[4]*a[2]*a[9]+a[8]*a[1]*a[6]-a[8]*a[2]*a[5];
  const det = a[0]*inv[0]+a[1]*inv[4]+a[2]*inv[8]+a[3]*inv[12]; return inv.map(v => v / det);
}
export function mat4Mul(a, b) { const o = new Array(16).fill(0);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) for (let k = 0; k < 4; k++) o[c*4+r] += a[k*4+r] * b[c*4+k]; return o; }
export function carryMatrix(Mnew, Mold, k = 0.85) { // blend between identity and the full body frame motion
  const D = mat4Mul(Mnew, mat4Inv(Mold)); const I = [1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]; return D.map((v, i) => I[i] + (v - I[i]) * k);
}

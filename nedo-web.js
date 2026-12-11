// NeDO (Neural Deformable Optimizer) cloth solver on WebGPU.
// Port of github.com/zhojyu/nedo (Apache 2.0): learned optimizer for the implicit Euler incremental potential.
// Body = capsules (from camera pose); self contact is not handled in this version.

const WG = 64, MAXCAPS = 24;

export function weightsFromJSON(j) {
  const bin = typeof atob === 'function' ? Uint8Array.from(atob(j.data), c => c.charCodeAt(0)) : new Uint8Array(Buffer.from(j.data, 'base64'));
  return { meta: j.meta, data: new Float32Array(bin.buffer, bin.byteOffset, bin.byteLength / 4) };
}

// ---- mesh preparation (rest geometry, same as nedo/model.py) ----
export function prepareMesh(rest, faces, opts = {}) {
  const N = rest.length / 3, F = faces.length / 3;
  const density = opts.density ?? 0.2, edgeKe = opts.edgeKe ?? 1e-3;
  const v = i => [rest[i * 3], rest[i * 3 + 1], rest[i * 3 + 2]];
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]], dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const nrm = a => { const l = Math.hypot(...a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
  const dmi = new Float32Array(F * 4), area = new Float32Array(F), mass = new Float32Array(N);
  const edgeMap = new Map();
  for (let f = 0; f < F; f++) {
    const i = faces[f * 3], j = faces[f * 3 + 1], k = faces[f * 3 + 2];
    const e1 = sub(v(j), v(i)), e2 = sub(v(k), v(i)), cr = cross(e1, e2);
    const A = 0.5 * Math.hypot(...cr); area[f] = A;
    const b0 = nrm(e1), b1 = nrm(cross(nrm(cr), b0));
    const m00 = dot(b0, e1), m01 = dot(b0, e2), m10 = dot(b1, e1), m11 = dot(b1, e2);
    const det = m00 * m11 - m01 * m10;
    // inverse [[m11,-m01],[-m10,m00]]/det ; stored as d00,d10,d01,d11
    dmi.set([m11 / det, -m10 / det, -m01 / det, m00 / det], f * 4);
    for (const c of [i, j, k]) mass[c] += A / 3 * density;
    for (const [a, b] of [[i, j], [j, k], [k, i]]) {
      const key = a < b ? a * N + b : b * N + a;
      if (!edgeMap.has(key)) edgeMap.set(key, []);
      edgeMap.get(key).push(f);
    }
  }
  const edges = [], hinges = [], bw = [];
  for (const [key, fs] of edgeMap) {
    const a = Math.floor(key / N), b = key % N; edges.push(a, b);
    if (fs.length === 2) {
      const opp = fs.map(f => [faces[f * 3], faces[f * 3 + 1], faces[f * 3 + 2]].find(x => x !== a && x !== b));
      hinges.push(opp[0], opp[1], a, b); bw.push(edgeKe * Math.hypot(...sub(v(b), v(a))));
    }
  }
  const H = bw.length;
  // vertex -> (face corner | hinge slot) gather lists
  const lists = Array.from({ length: N }, () => []);
  for (let f = 0; f < F; f++) for (let c = 0; c < 3; c++) lists[faces[f * 3 + c]].push((f << 3) | c);
  for (let h = 0; h < H; h++) for (let s = 0; s < 4; s++) lists[hinges[h * 4 + s]].push((h << 3) | (4 + s));
  const adjOff = new Uint32Array(N + 1); lists.forEach((l, i) => adjOff[i + 1] = adjOff[i] + l.length);
  const adj = new Uint32Array(adjOff[N]); lists.forEach((l, i) => adj.set(l, adjOff[i]));
  // graph neighbours (self + mesh edges)
  const nb = Array.from({ length: N }, (_, i) => [i]);
  for (let e = 0; e < edges.length; e += 2) { nb[edges[e]].push(edges[e + 1]); nb[edges[e + 1]].push(edges[e]); }
  const nbOff = new Uint32Array(N + 1); nb.forEach((l, i) => nbOff[i + 1] = nbOff[i] + l.length);
  const nbr = new Uint32Array(nbOff[N]); nb.forEach((l, i) => nbr.set(l, nbOff[i]));
  return { N, F, H, faces: Uint32Array.from(faces), dmi, area, mass, hinges: Uint32Array.from(hinges), bw: Float32Array.from(bw), adjOff, adj, nbOff, nbr, edges: Uint32Array.from(edges) };
}

// ---- WGSL ----
function shader(meta, o) {
  const off = k => meta[k][0];
  return /* wgsl */`
struct Params { n:u32, ncaps:u32, pad0:u32, pad1:u32, dt:f32, maxstep:f32, gravity:f32, mu:f32, bulk:f32, slope:f32, br:f32, bk:f32, fric:f32, feps:f32, maxlog:f32, pad2:f32, carry:mat4x4f };
struct Cap { a0:vec4f, b0:vec4f, a1:vec4f, b1:vec4f };
struct Caps { c: array<Cap, ${MAXCAPS}> };
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<uniform> CP: Caps;
@group(0) @binding(2) var<storage, read_write> SV: array<vec4f>;   // per-vertex state, 10 slots of N
@group(0) @binding(3) var<storage, read_write> NB: array<f32>;     // stats[8] then H, N1, O (N*96 each)
@group(0) @binding(4) var<storage, read> SF: array<f32>;           // weights, mass, dmi, area, bw
@group(0) @binding(5) var<storage, read> SU: array<u32>;           // faces, hinges, adjOff, adj, nbOff, nbr
// state slots
fn ix(slot:u32, i:u32)->u32 { return slot*P.n + i; }
const POS=0u; const VEL=1u; const PVEL=2u; const CAND=3u; const INERT=4u; const GRAD=5u; const LASTG=6u; const LASTU=7u; const DIR=8u; const PINT=9u; const ATT=10u; const DELTA=11u;
fn sv(slot:u32, i:u32)->vec4f { return SV[ix(slot,i)]; }
fn svw(slot:u32, i:u32, v:vec4f) { SV[ix(slot,i)] = v; }
fn stats(k:u32)->f32 { return NB[k]; }
fn Hix(i:u32)->u32 { return 8u + i; }
fn N1ix(i:u32)->u32 { return 8u + P.n*96u + i; }
fn Oix(i:u32)->u32 { return 8u + 2u*P.n*96u + i; }
fn Wt(k:u32)->f32 { return SF[k]; }
fn mass(i:u32)->f32 { return SF[${o.mass}u + i]; }
fn dmi(f:u32)->vec4f { let b = ${o.dmi}u + f*4u; return vec4f(SF[b],SF[b+1u],SF[b+2u],SF[b+3u]); }
fn area(f:u32)->f32 { return SF[${o.area}u + f]; }
fn bw(h:u32)->f32 { return SF[${o.bw}u + h]; }
fn faces(k:u32)->u32 { return SU[${o.faces}u + k]; }
fn hinges(k:u32)->u32 { return SU[${o.hinges}u + k]; }
fn adjOff(k:u32)->u32 { return SU[${o.adjOff}u + k]; }
fn adj(k:u32)->u32 { return SU[${o.adj}u + k]; }
fn nbOff(k:u32)->u32 { return SU[${o.nbOff}u + k]; }
fn nbr(k:u32)->u32 { return SU[${o.nbr}u + k]; }
fn caps(c:u32)->Cap { return CP.c[c]; }

fn pinned(i:u32)->bool { return sv(PINT,i).w > 0.5; }
fn silu(x:f32)->f32 { return x / (1.0 + exp(clamp(-x, -80.0, 80.0))); }
fn erf_(x:f32)->f32 { let s = sign(x); let a = abs(x); let t = 1.0/(1.0+0.3275911*a);
  let y = 1.0 - (((((1.061405429*t - 1.453152027)*t) + 1.421413741)*t - 0.284496736)*t + 0.254829592)*t*exp(-a*a); return s*y; }
fn gelu(x:f32)->f32 { return 0.5*x*(1.0+erf_(x*0.70710678)); }
fn th(x:f32)->f32 { let y = clamp(x, -15.0, 15.0); let e = exp(2.0*y); return (e - 1.0)/(e + 1.0); } // safe tanh (built-in can give NaN on some GPUs)
fn th3(v:vec3f)->vec3f { return vec3f(th(v.x), th(v.y), th(v.z)); }
fn fin(x:f32)->bool { return x == x && abs(x) < 1e30; }
fn sclip(x:vec3f)->vec3f { return 10.0*th3(x/10.0); }

// nearest capsule: returns surface point (xyz) and outward normal, plus surface motion this step
struct Hit { p:vec3f, n:vec3f, d:vec3f, gap:f32 };
fn nearest(x:vec3f)->Hit {
  var h:Hit; h.gap = 1e9;
  for (var c=0u; c<P.ncaps; c++) {
    let C = caps(c); let a = C.a1.xyz; let ab = C.b1.xyz - a; let r = C.a1.w;
    let t = clamp(dot(x-a,ab)/max(dot(ab,ab),1e-12), 0.0, 1.0);
    let q = a + ab*t; let d = x - q; let l = length(d); let n = select(vec3f(0.0,0.0,1.0), d/l, l>1e-9);
    if (l - r < h.gap) { h.gap = l - r; h.p = q + n*r; h.n = n; h.d = q - (C.a0.xyz + (C.b0.xyz - C.a0.xyz)*t); }
  }
  return h;
}
fn projectOut(x:vec3f)->vec3f {
  var p = x;
  for (var c=0u; c<P.ncaps; c++) {
    let C = caps(c); let a = C.a1.xyz; let ab = C.b1.xyz - a; let r = C.a1.w + P.br*0.5;
    let t = clamp(dot(p-a,ab)/max(dot(ab,ab),1e-12), 0.0, 1.0); let q = a + ab*t; let d = p - q; let l = length(d);
    if (l < r) { p = q + select(vec3f(0.0,0.0,1.0), d/l, l>1e-9)*r; }
  }
  return p;
}

@compute @workgroup_size(${WG}) fn carry(@builtin(global_invocation_id) g:vec3u) {
  let i = g.x; if (i >= P.n) { return; }
  let p = sv(POS,i).xyz + sv(DELTA,i).xyz; svw(POS,i,vec4f(p,0.0));
}

@compute @workgroup_size(${WG}) fn predict(@builtin(global_invocation_id) g:vec3u) {
  let i = g.x; if (i >= P.n) { return; }
  let v = sv(VEL,i).xyz; let x = sv(POS,i).xyz;
  var ine = x + P.dt*v; var tgt = ine;
  let dy = clamp((sv(PVEL,i).y - v.y)*P.dt, 0.0, P.gravity*P.dt*P.dt); tgt.y -= dy;
  if (pinned(i)) { ine = sv(PINT,i).xyz; tgt = ine; } else { tgt = projectOut(tgt); }
  svw(INERT,i,vec4f(ine,0.0)); svw(CAND,i,vec4f(tgt,0.0));
}

fn stretchG(f:u32, x:vec3f, corner:u32)->vec3f {
  let i = faces(f*3u); let j = faces(f*3u+1u); let k = faces(f*3u+2u);
  let a = sv(CAND,j).xyz - sv(CAND,i).xyz; let b = sv(CAND,k).xyz - sv(CAND,i).xyz; let D = dmi(f);
  let f0 = a*D.x + b*D.y; let f1 = a*D.z + b*D.w; let cr = cross(f0,f1); let det = dot(cr,cr);
  let ratio = sqrt(max(det,1e-20)); var der = (P.bulk*(ratio-1.0) - P.mu)/(2.0*ratio); if (det < 1e-20) { der = P.slope; }
  let A = area(f); let p0 = A*(P.mu*f0 + 2.0*der*cross(f1,cr)); let p1 = A*(P.mu*f1 + 2.0*der*cross(cr,f0));
  let g1 = p0*D.x + p1*D.z; let g2 = p0*D.y + p1*D.w;
  if (corner == 0u) { return -g1-g2; } if (corner == 1u) { return g1; } return g2;
}
fn nd(n:vec3f, l:f32, g:vec3f)->vec3f { return (g - n*dot(n,g))/l; }
fn bendG(h:u32, slot:u32)->vec3f {
  let x0 = sv(CAND,hinges(h*4u)).xyz; let x1 = sv(CAND,hinges(h*4u+1u)).xyz; let x2 = sv(CAND,hinges(h*4u+2u)).xyz; let x3 = sv(CAND,hinges(h*4u+3u)).xyz;
  let a = x2-x0; let b = x3-x0; let c = x3-x1; let d = x2-x1;
  let fi = cross(a,b); let se = cross(c,d); let e = x3-x2; let al = length(fi); let bl = length(se); let el = length(e);
  if (al < 1e-6 || bl < 1e-6 || el < 1e-6) { return vec3f(0.0); }
  let n1 = fi/al; let n2 = se/bl; let t = e/el; let cr = cross(n1,n2); let cs = dot(n1,n2); let sn = dot(t,cr);
  let ang = atan2(sn,cs); let sc = bw(h)*ang/(cs*cs+sn*sn); let dc = -sn*sc; let ds = cs*sc;
  let G1 = nd(n1,al,dc*n2 + ds*cross(n2,t)); let G2 = nd(n2,bl,dc*n1 + ds*cross(t,n1)); let GE = nd(t,el,ds*cr);
  let ga = cross(b,G1); let gb = cross(G1,a); let gc = cross(d,G2); let gd = cross(G2,c);
  if (slot == 0u) { return -ga-gb; } if (slot == 1u) { return -gc-gd; } if (slot == 2u) { return ga+gd-GE; } return gb+gc+GE;
}

@compute @workgroup_size(${WG}) fn gradient(@builtin(global_invocation_id) g:vec3u) {
  let i = g.x; if (i >= P.n) { return; }
  if (pinned(i)) { svw(GRAD,i,vec4f(0.0)); return; }
  let x = sv(CAND,i).xyz; let m = mass(i);
  var tot = m*(x - sv(INERT,i).xyz)/(P.dt*P.dt); tot.y += P.gravity*m;
  let at = sv(ATT,i); tot += at.w*m*P.pad2*(x - at.xyz); // soft attachment to the skinned garment
  if (P.ncaps > 0u) {
    let h = nearest(x); let gap = dot(x - h.p, h.n); let pen = max(P.br - gap, 0.0); let load = P.bk*(pen/P.br)*pen;
    if (load > 0.0) {
      tot -= load*h.n;
      let rel = x - sv(POS,i).xyz - h.d; let tn = rel - dot(rel,h.n)*h.n; let dist = length(tn); let eps = P.feps*P.dt;
      let ratio = min(dist/eps, 1.0); var der = load*P.fric; if (dist < eps) { der = load*P.fric*ratio*(2.0-ratio); }
      if (dist > 0.0) { var fg = der*tn/dist; fg -= dot(fg,h.n)*h.n; tot += fg; }
    }
  }
  for (var k = adjOff(i); k < adjOff(i+1u); k++) {
    let e = adj(k); let code = e & 7u; let idx = e >> 3u;
    if (code < 4u) { tot += stretchG(idx, x, code); } else { tot += bendG(idx, code - 4u); }
  }
  svw(GRAD,i,vec4f(tot, 0.0));
}

var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256) fn reduce(@builtin(local_invocation_index) l:u32) {
  var pk = 0.0; var cnt = 0.0;
  for (var i = l; i < P.n; i += 256u) { let v = abs(sv(GRAD,i).xyz); pk = max(pk, max(v.x, max(v.y, v.z))); if (!pinned(i)) { cnt += 3.0; } }
  red[l] = pk; workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) { if (l < s) { red[l] = max(red[l], red[l+s]); } workgroupBarrier(); }
  var peak = red[0]; if (peak <= 0.0) { peak = 1.0; } workgroupBarrier();
  var sq = 0.0; for (var i = l; i < P.n; i += 256u) { let v = sv(GRAD,i).xyz/peak; sq += dot(v,v); }
  red[l] = sq; workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) { if (l < s) { red[l] += red[l+s]; } workgroupBarrier(); }
  let tot = red[0]; workgroupBarrier();
  red[l] = cnt; workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) { if (l < s) { red[l] += red[l+s]; } workgroupBarrier(); }
  if (l == 0u) { let c = max(red[0], 1.0); NB[0] = max(peak*sqrt(max(tot/c, 1e-38)), 1e-38); }
}

fn layernorm(v:ptr<function, array<f32,96>>, wo:u32, bo:u32) {
  var m = 0.0; for (var k=0u;k<96u;k++){ m += (*v)[k]; } m /= 96.0;
  var s = 0.0; for (var k=0u;k<96u;k++){ let d=(*v)[k]-m; s += d*d; } let inv = inverseSqrt(s/96.0 + 1e-5);
  for (var k=0u;k<96u;k++){ (*v)[k] = ((*v)[k]-m)*inv*Wt(wo+k) + Wt(bo+k); }
}

@compute @workgroup_size(${WG}) fn encode(@builtin(global_invocation_id) g:vec3u) {
  let i = g.x; if (i >= P.n) { return; }
  let rms = select(1.0, NB[0], fin(NB[0]) && NB[0] > 0.0); let us = exp(clamp(vec3f(NB[1], NB[2], NB[3]), vec3f(-20.0), vec3f(5.0)));
  var f: array<f32,9>;
  let a = sclip(sv(GRAD,i).xyz/rms); let b = sclip(sv(LASTG,i).xyz/rms); let c = sclip(sv(LASTU,i).xyz/us);
  f[0]=a.x; f[1]=a.y; f[2]=a.z; f[3]=b.x; f[4]=b.y; f[5]=b.z; f[6]=c.x; f[7]=c.y; f[8]=c.z;
  var e: array<f32,96>;
  for (var j=0u;j<96u;j++){ var s = Wt(${off('input_encoder.0.bias')}u+j); for (var k=0u;k<9u;k++){ s += Wt(${off('input_encoder.0.weight')}u+j*9u+k)*f[k]; } e[j] = silu(s); }
  var h: array<f32,96>;
  for (var j=0u;j<96u;j++){ var s = Wt(${off('input_encoder.2.bias')}u+j); for (var k=0u;k<96u;k++){ s += Wt(${off('input_encoder.2.weight')}u+j*96u+k)*e[k]; } h[j] = s; NB[Hix(i*96u+j)] = s; }
  layernorm(&h, ${off('blocks.0.norm1.weight')}u, ${off('blocks.0.norm1.bias')}u);
  for (var j=0u;j<96u;j++){ NB[N1ix(i*96u+j)] = h[j]; }
}

@compute @workgroup_size(${WG}) fn block(@builtin(global_invocation_id) g:vec3u) {
  let i = g.x; if (i >= P.n) { return; }
  var m: array<f32,96>; let o0 = nbOff(i); let o1 = nbOff(i+1u); let inv = 1.0/f32(o1-o0);
  for (var k=o0;k<o1;k++){ let q = nbr(k)*96u; for (var j=0u;j<96u;j++){ m[j] += NB[N1ix(q+j)]; } }
  var h: array<f32,96>;
  for (var j=0u;j<96u;j++){ var s = Wt(${off('blocks.0.projection.bias')}u+j); for (var k=0u;k<96u;k++){ s += Wt(${off('blocks.0.projection.weight')}u+j*96u+k)*m[k]*inv; } h[j] = NB[Hix(i*96u+j)] + s; }
  var t = h; layernorm(&t, ${off('blocks.0.norm2.weight')}u, ${off('blocks.0.norm2.bias')}u);
  var o: array<f32,96>;
  for (var j=0u;j<384u;j++){
    var s = Wt(${off('blocks.0.mlp.0.bias')}u+j); for (var k=0u;k<96u;k++){ s += Wt(${off('blocks.0.mlp.0.weight')}u+j*96u+k)*t[k]; }
    let gs = gelu(s); for (var k=0u;k<96u;k++){ o[k] += Wt(${off('blocks.0.mlp.2.weight')}u+k*384u+j)*gs; }
  }
  for (var k=0u;k<96u;k++){ h[k] += o[k] + Wt(${off('blocks.0.mlp.2.bias')}u+k); }
  layernorm(&h, ${off('output_norm.weight')}u, ${off('output_norm.bias')}u);
  for (var k=0u;k<96u;k++){ NB[Oix(i*96u+k)] = h[k]; }
  var d: array<f32,96>;
  for (var j=0u;j<96u;j++){ var s = Wt(${off('direction_head.0.bias')}u+j); for (var k=0u;k<96u;k++){ s += Wt(${off('direction_head.0.weight')}u+j*96u+k)*h[k]; } d[j] = silu(s); }
  var r = vec3f(0.0);
  for (var c=0u;c<3u;c++){ var s = Wt(${off('direction_head.2.bias')}u+c); for (var k=0u;k<96u;k++){ s += Wt(${off('direction_head.2.weight')}u+c*96u+k)*d[k]; } r[c] = th(s); }
  svw(DIR,i,vec4f(r, 0.0));
}

var<workgroup> pool: array<f32, 96>;
var<workgroup> hid: array<f32, 96>;
@compute @workgroup_size(96) fn scale(@builtin(local_invocation_index) l:u32) {
  var s = 0.0; for (var i=0u;i<P.n;i++){ s += NB[Oix(i*96u+l)]; } pool[l] = s/f32(P.n); workgroupBarrier();
  var a = Wt(${off('scale_head.0.bias')}u+l); for (var k=0u;k<96u;k++){ a += Wt(${off('scale_head.0.weight')}u+l*96u+k)*pool[k]; } hid[l] = silu(a); workgroupBarrier();
  if (l < 3u) {
    var b = Wt(${off('scale_head.2.bias')}u+l); for (var k=0u;k<96u;k++){ b += Wt(${off('scale_head.2.weight')}u+l*96u+k)*hid[k]; }
    let ctl = 2.0*th(b/2.0) - 1.0; var ls = max(NB[1u+l] + ctl, -20.0); if (!fin(ls)) { ls = -9.0; }
    NB[4u+l] = ls; NB[1u+l] = min(ls, P.maxlog);
  }
}

@compute @workgroup_size(${WG}) fn apply(@builtin(global_invocation_id) g:vec3u) {
  let i = g.x; if (i >= P.n) { return; }
  let c = sv(CAND,i).xyz; var p: vec3f;
  if (pinned(i)) { p = sv(PINT,i).xyz; }
  else {
    let u = exp(vec3f(NB[4], NB[5], NB[6]))*sv(DIR,i).xyz; let l = length(u);
    p = c + u*min(1.0, P.maxstep/max(l,1e-12)); p = projectOut(p);
    if (!(fin(p.x) && fin(p.y) && fin(p.z))) { p = c; }
  }
  svw(LASTU,i,vec4f(p - c, 0.0)); svw(LASTG,i,sv(GRAD,i)); svw(CAND,i,vec4f(p, 0.0));
}

@compute @workgroup_size(${WG}) fn finish(@builtin(global_invocation_id) g:vec3u) {
  let i = g.x; if (i >= P.n) { return; }
  svw(PVEL,i,sv(VEL,i)); svw(VEL,i,vec4f((sv(CAND,i).xyz - sv(POS,i).xyz)/P.dt, 0.0)); svw(POS,i,sv(CAND,i));
}`;
}

export class NeDO {
  static async create(device, mesh, weights, rest, opts = {}) { const s = new NeDO(); await s.init(device, mesh, weights, rest, opts); return s; }
  async init(device, mesh, W, rest, opts) {
    this.dev = device; this.mesh = mesh; const N = mesh.N; this.N = N;
    this.dt = opts.dt ?? 1 / 300; this.iterations = opts.iterations ?? 5; this.maxstep = opts.maxstep ?? 0.0085;
    const S = GPUBufferUsage.STORAGE, CD = GPUBufferUsage.COPY_DST, CS = GPUBufferUsage.COPY_SRC;
    const buf = (data, usage = S | CD) => { const b = device.createBuffer({ size: Math.max(16, Math.ceil(data.byteLength / 16) * 16), usage, mappedAtCreation: true });
      new data.constructor(b.getMappedRange(0, data.byteLength)).set(data); b.unmap(); return b; };
    // packed static float data
    const o = {}; let n = W.data.length; const parts = [W.data];
    const addF = (k, arr) => { o[k] = n; parts.push(arr); n += arr.length; };
    addF('mass', mesh.mass); addF('dmi', mesh.dmi); addF('area', mesh.area); addF('bw', mesh.bw.length ? mesh.bw : new Float32Array(1));
    const SFd = new Float32Array(n); { let p = 0; for (const a of parts) { SFd.set(a, p); p += a.length; } }
    let m = 0; const uparts = [];
    const addU = (k, arr) => { o[k] = m; uparts.push(arr); m += arr.length; };
    addU('faces', mesh.faces); addU('hinges', mesh.hinges.length ? mesh.hinges : new Uint32Array(4));
    addU('adjOff', mesh.adjOff); addU('adj', mesh.adj); addU('nbOff', mesh.nbOff); addU('nbr', mesh.nbr);
    const SUd = new Uint32Array(m); { let p = 0; for (const a of uparts) { SUd.set(a, p); p += a.length; } }
    const sv = new Float32Array(N * 4 * 12); for (let i = 0; i < N; i++) sv.set([rest[i * 3], rest[i * 3 + 1], rest[i * 3 + 2], 0], i * 4);
    const nb = new Float32Array(8 + N * 96 * 3); nb.set([1, Math.log(1e-4), Math.log(1e-4), Math.log(1e-4)]);
    this.b = { SV: buf(sv, S | CD | CS), NB: buf(nb, S | CD | CS), SF: buf(SFd), SU: buf(SUd) };
    this.params = device.createBuffer({ size: 128, usage: GPUBufferUsage.UNIFORM | CD });
    this.capsBuf = device.createBuffer({ size: MAXCAPS * 64, usage: GPUBufferUsage.UNIFORM | CD });
    const mod = device.createShaderModule({ code: shader(W.meta, o) });
    const info = await mod.getCompilationInfo?.(); if (info) for (const mm of info.messages) if (mm.type === 'error') throw new Error('WGSL: ' + mm.message + ' line ' + mm.lineNum);
    const layout = device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
      { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }, { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } }, { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } }] });
    const pl = device.createPipelineLayout({ bindGroupLayouts: [layout] });
    this.bg = device.createBindGroup({ layout, entries: [this.params, this.capsBuf, this.b.SV, this.b.NB, this.b.SF, this.b.SU].map((x, k) => ({ binding: k, resource: { buffer: x } })) });
    this.pipe = {};
    for (const e of ['carry', 'predict', 'gradient', 'reduce', 'encode', 'block', 'scale', 'apply', 'finish'])
      this.pipe[e] = device.createComputePipeline({ layout: pl, compute: { module: mod, entryPoint: e } });
    this.ncaps = 0; this.pinData = new Float32Array(N * 4);
  }
  slot(k) { return ['pos', 'vel', 'pvel', 'cand', 'inert', 'grad', 'lastG', 'lastU', 'dir', 'pinT', 'att', 'delta'].indexOf(k); }
  writeSlot(k, arr4) { this.dev.queue.writeBuffer(this.b.SV, this.slot(k) * this.N * 16, arr4); }
  setAttach(targets, weights) { const a = new Float32Array(this.N * 4); for (let i = 0; i < this.N; i++) a.set([targets[i * 3], targets[i * 3 + 1], targets[i * 3 + 2], weights[i]], i * 4); this.writeSlot('att', a); }
  setDelta(d) { const a = new Float32Array(this.N * 4); for (let i = 0; i < this.N; i++) a.set([d[i * 3], d[i * 3 + 1], d[i * 3 + 2], 0], i * 4); this.writeSlot('delta', a); }
  setPins(indices, targets) { // targets: Float32Array len*3
    this.pinData.fill(0); indices.forEach((v, k) => this.pinData.set([targets[k * 3], targets[k * 3 + 1], targets[k * 3 + 2], 1], v * 4));
    this.dev.queue.writeBuffer(this.b.SV, this.slot('pinT') * this.N * 16, this.pinData);
  }
  setPositions(p) { const a = new Float32Array(this.N * 4); for (let i = 0; i < this.N; i++) a.set([p[i * 3], p[i * 3 + 1], p[i * 3 + 2], 0], i * 4);
    for (const k of ['pos', 'cand']) this.dev.queue.writeBuffer(this.b.SV, this.slot(k) * this.N * 16, a);
    const z = new Float32Array(this.N * 4); for (const k of ['vel', 'pvel', 'lastG', 'lastU']) this.dev.queue.writeBuffer(this.b.SV, this.slot(k) * this.N * 16, z);
    this.dev.queue.writeBuffer(this.b.NB, 0, new Float32Array([1, Math.log(1e-4), Math.log(1e-4), Math.log(1e-4)])); }
  setCapsules(list) { // [{a0,b0,a1,b1,r}] arrays of 3
    const d = new Float32Array(MAXCAPS * 16); this.ncaps = Math.min(list.length, MAXCAPS);
    list.slice(0, MAXCAPS).forEach((c, k) => d.set([...c.a0, c.r, ...c.b0, c.r, ...c.a1, c.r, ...c.b1, c.r], k * 16));
    this.dev.queue.writeBuffer(this.capsBuf, 0, d);
  }
  writeParams(carry) {
    const u = new ArrayBuffer(128), dv = new DataView(u);
    (carry || [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]).forEach((v, k) => dv.setFloat32(64 + k * 4, v, true));
    dv.setUint32(0, this.N, true); dv.setUint32(4, this.ncaps, true);
    const MU = 10, KA = 20, BULK = KA + MU, SLOPE = (BULK * (1e-10 - 1) - MU) / 2e-10;
    [this.dt, this.maxstep, 9.81, MU, BULK, SLOPE, 0.002, 1000, 0.6, 0.01, Math.log(0.5 * 0.85 * 0.02), this.attachK ?? 400].forEach((v, k) => dv.setFloat32(16 + k * 4, v, true));
    this.dev.queue.writeBuffer(this.params, 0, u);
  }
  encodeStep(enc, carry) {
    const n = Math.ceil(this.N / WG), pass = enc.beginComputePass();
    pass.setBindGroup(0, this.bg);
    const run = (e, x) => { pass.setPipeline(this.pipe[e]); pass.dispatchWorkgroups(x); };
    if (carry) run('carry', n);
    run('predict', n);
    for (let it = 0; it < this.iterations; it++) { run('gradient', n); run('reduce', 1); run('encode', n); run('block', n); run('scale', 1); run('apply', n); }
    run('finish', n); pass.end();
  }
  step(carry) { this.writeParams(); const enc = this.dev.createCommandEncoder(); this.encodeStep(enc, !!carry); this.dev.queue.submit([enc.finish()]); }
  async read(name = 'pos') {
    let src, off, size;
    if (name === 'stats') { src = this.b.NB; off = 0; size = 32; } else { src = this.b.SV; off = this.slot(name) * this.N * 16; size = this.N * 16; }
    const rb = this.dev.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = this.dev.createCommandEncoder(); enc.copyBufferToBuffer(src, off, rb, 0, size); this.dev.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ); const out = new Float32Array(rb.getMappedRange().slice(0)); rb.unmap(); rb.destroy(); return out;
  }
}

// Antenna Analyzer — web UI. Talks to the Python server described in API.md.
import * as THREE from 'three';
import { OrbitControls } from './vendor/OrbitControls.js';

const $ = (id) => document.getElementById(id);
const COMPONENTS = [
  { key: 'total', label: 'Total', css: '--c-total' },
  { key: 'theta', label: 'Vertical (θ)', css: '--c-theta' },
  { key: 'phi', label: 'Horizontal (φ)', css: '--c-phi' },
  { key: 'rhcp', label: 'RHCP', css: '--c-rhcp' },
  { key: 'lhcp', label: 'LHCP', css: '--c-lhcp' },
];
const BACKEND_LABEL = { numpy: 'CPU (numpy)', mlx: 'GPU (MLX · Metal)' };
// gain colour map, low → high
const CMAP = ['#161a3a', '#23408f', '#1c7fb0', '#1fae8e', '#8fd04a', '#f2d23c', '#f08a2c', '#d8392b'];

const state = {
  presets: [], presetId: null, paramsById: {}, result: null, sweep: null, sweepFor: null,
  comp: 'total', scale: '40', opacity: 0.7, modelScale: 0.45, res: '2', backend: 'auto',
  opts: { showPattern: true, showMesh: true, showAntenna: true, currentColor: true, showAxes: true, showRings: true, autoRotate: false, showCurrents: true, animateFlow: true },
  job: null,
  cuts: ['az', 'el'], allComps: false, theme: 'dark', reqId: 0, busy: 0,
};

// ───────────────────────────────────────────────────────────── helpers
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const fmt = (v, d = 1) => (v == null || !isFinite(v)) ? '—' : v.toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const CMAP_RGB = CMAP.map((h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16) / 255));
function cmap(t) {
  const x = clamp(t, 0, 1) * (CMAP_RGB.length - 1);
  const i = Math.min(CMAP_RGB.length - 2, Math.floor(x)), f = x - i;
  const a = CMAP_RGB[i], b = CMAP_RGB[i + 1];
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
}
const toLinear = (v) => (v < 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4));
const cmapCss = (t) => { const c = cmap(t); return `rgb(${c.map((v) => Math.round(v * 255)).join(',')})`; };
function decodeF32(b64) {
  const bin = atob(b64), bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Float32Array(bytes.buffer);
}
function save() {
  try {
    localStorage.setItem('antenAnaliz', JSON.stringify({
      presetId: state.presetId, theme: state.theme, comp: state.comp, scale: state.scale, opacity: state.opacity,
      modelScale: state.modelScale, res: state.res, opts: state.opts,
    }));
  } catch { /* storage unavailable */ }
}
function load() {
  try {
    const s = JSON.parse(localStorage.getItem('antenAnaliz') || '{}');
    for (const k of ['presetId', 'theme', 'comp', 'scale', 'opacity', 'modelScale', 'res']) if (s[k] != null) state[k] = s[k];
    Object.assign(state.opts, s.opts || {});
  } catch { /* ignore */ }
}
function banner(html) { const b = $('banner'); b.hidden = !html; b.innerHTML = html || ''; }
function setBusy(delta, text) {
  state.busy = Math.max(0, state.busy + delta);
  const p = $('status');
  p.classList.toggle('busy', state.busy > 0);
  if (state.busy > 0) p.textContent = text || 'Computing…';
}
async function api(path, body) {
  let res;
  try {
    res = await fetch(path, body ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) } : undefined);
  } catch {
    throw new Error('Cannot reach the server. Run <code>./run.sh</code> in the project folder.');
  }
  const data = await res.json().catch(() => ({ ok: false, error: 'Invalid response' }));
  if (!res.ok || data.ok === false) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}
function download(name, text, type = 'text/plain') {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([text], { type }));
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}
const preset = () => state.presets.find((p) => p.id === state.presetId);
const params = () => state.paramsById[state.presetId];

// ───────────────────────────────────────────────────────────── 3D scene
const view = {};
function initScene() {
  const canvas = $('gl');
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(36, 1, 0.01, 100);
  camera.up.set(0, 0, 1);
  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.09;
  controls.minDistance = 0.6;
  controls.maxDistance = 14;
  scene.add(new THREE.AmbientLight(0xffffff, 1.75));
  const key = new THREE.DirectionalLight(0xffffff, 1.9);
  camera.add(key);
  key.position.set(-0.4, 0.8, 1);
  scene.add(camera);

  const g = { pattern: new THREE.Group(), antenna: new THREE.Group(), axes: new THREE.Group(), rings: new THREE.Group(), peak: new THREE.Group() };
  Object.values(g).forEach((x) => scene.add(x));
  Object.assign(view, { renderer, scene, camera, controls, g, raycaster: new THREE.Raycaster(), mesh: null, gridKey: '' });
  setView('iso');
  new ResizeObserver(resizeScene).observe($('viewport'));
  resizeScene();
  canvas.addEventListener('pointermove', onHover);
  canvas.addEventListener('pointerleave', () => { $('hover').hidden = true; });
  let last = performance.now();
  renderer.setAnimationLoop(() => {
    const now = performance.now();
    if (view.cu && state.opts.showCurrents && state.opts.animateFlow) {
      view.cuPhase = (view.cuPhase + (now - last) / 1000 * Math.PI) % (2 * Math.PI);   // 0.5 cycle per second
      updateCurrents();
    }
    last = now;
    controls.autoRotate = state.opts.autoRotate;
    controls.autoRotateSpeed = 1.2;
    controls.update();
    renderer.render(scene, camera);
  });
}
function resizeScene() {
  const el = $('viewport');
  const w = el.clientWidth, h = el.clientHeight;
  if (!w || !h) return;
  view.renderer.setSize(w, h, false);
  view.camera.aspect = w / h;
  view.camera.updateProjectionMatrix();
}
function setView(name) {
  const d = 4.1;
  const pos = { iso: [d * 0.62, -d * 0.62, d * 0.44], top: [0, -0.001, d], side: [0, -d, 0], front: [d, 0, 0] }[name];
  view.camera.position.set(...pos);
  view.controls.target.set(0, 0, 0);
  view.controls.update();
}
function disposeGroup(group) {
  group.traverse((o) => {
    if (o.geometry) o.geometry.dispose();
    if (o.material) { if (o.material.map) o.material.map.dispose(); o.material.dispose(); }
  });
  group.clear();
}
function label(text, color, size = 0.11) {
  const c = document.createElement('canvas');
  const ctx = c.getContext('2d');
  ctx.font = '600 44px -apple-system, Helvetica, Arial, sans-serif';
  c.width = Math.ceil(ctx.measureText(text).width) + 16;
  c.height = 60;
  ctx.font = '600 44px -apple-system, Helvetica, Arial, sans-serif';
  ctx.fillStyle = color;
  ctx.textBaseline = 'middle';
  ctx.fillText(text, 8, 31);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, depthTest: false, transparent: true }));
  s.scale.set(size * c.width / c.height, size, 1);
  s.renderOrder = 10;
  return s;
}
function line(points, color, opacity = 1, closed = false) {
  const geo = new THREE.BufferGeometry().setFromPoints(points.map((p) => new THREE.Vector3(...p)));
  const mat = new THREE.LineBasicMaterial({ color, transparent: opacity < 1, opacity });
  return closed ? new THREE.LineLoop(geo, mat) : new THREE.Line(geo, mat);
}
function buildStatic() {
  const { g } = view;
  disposeGroup(g.axes);
  disposeGroup(g.rings);
  const axes = [['X', [1, 0, 0], '#e2574c'], ['Y', [0, 1, 0], '#58b368'], ['Z', [0, 0, 1], '#4f8fe0']];
  for (const [name, d, col] of axes) {
    g.axes.add(line([[0, 0, 0], d.map((v) => v * 1.32)], col, 0.9));
    const l = label(name, col);
    l.position.set(...d.map((v) => v * 1.42));
    g.axes.add(l);
  }
  const ringCol = css('--grid');
  const circle = (r, fn) => Array.from({ length: 120 }, (_, i) => fn(r * Math.cos(i * Math.PI / 60), r * Math.sin(i * Math.PI / 60)));
  for (const r of [0.5, 1]) {
    g.rings.add(line(circle(r, (a, b) => [a, b, 0]), ringCol, 0.9, true));
    g.rings.add(line(circle(r, (a, b) => [a, 0, b]), ringCol, 0.55, true));
    g.rings.add(line(circle(r, (a, b) => [0, a, b]), ringCol, 0.55, true));
  }
  view.scene.background = new THREE.Color(css('--view-bg'));
}

// radius (0..1) and colour parameter (0..1) for a gain value
function mapGain(db, peak) {
  const range = state.scale === 'lin' ? 40 : +state.scale;
  const t = clamp((db - (peak - range)) / range, 0, 1);
  const r = state.scale === 'lin' ? Math.pow(10, Math.min(0, db - peak) / 10) : t;
  return [r, t];
}
function ensureMesh(nt, np) {
  const keyStr = `${nt}x${np}`;
  if (view.gridKey === keyStr) return;
  disposeGroup(view.g.pattern);
  const n = nt * np;
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(n * 3), 3));
  geo.setAttribute('color', new THREE.BufferAttribute(new Float32Array(n * 3), 3));
  const idx = new Uint32Array((nt - 1) * (np - 1) * 6);
  let k = 0;
  for (let it = 0; it < nt - 1; it++) for (let ip = 0; ip < np - 1; ip++) {
    const a = it * np + ip, b = a + 1, c = a + np, d = c + 1;
    idx[k++] = a; idx[k++] = c; idx[k++] = b; idx[k++] = b; idx[k++] = c; idx[k++] = d;
  }
  geo.setIndex(new THREE.BufferAttribute(idx, 1));
  const mat = new THREE.MeshLambertMaterial({ vertexColors: true, side: THREE.DoubleSide, transparent: true, opacity: state.opacity });
  const mesh = new THREE.Mesh(geo, mat);
  // latitude / longitude lines every 15° sharing the same vertices
  const stepT = Math.max(1, Math.round((nt - 1) / 12)), stepP = Math.max(1, Math.round((np - 1) / 24));
  const li = [];
  for (let it = stepT; it < nt - 1; it += stepT) for (let ip = 0; ip < np - 1; ip++) li.push(it * np + ip, it * np + ip + 1);
  for (let ip = 0; ip < np - 1; ip += stepP) for (let it = 0; it < nt - 1; it++) li.push(it * np + ip, (it + 1) * np + ip);
  const lgeo = new THREE.BufferGeometry();
  lgeo.setAttribute('position', geo.getAttribute('position'));
  lgeo.setIndex(li);
  const lines = new THREE.LineSegments(lgeo, new THREE.LineBasicMaterial({ color: 0x000000, transparent: true, opacity: 0.22 }));
  view.g.pattern.add(mesh, lines);
  Object.assign(view, { mesh, meshLines: lines, gridKey: keyStr });
}
function updatePattern() {
  const r = state.result;
  if (!r) return;
  const { n_theta: nt, n_phi: np, theta_deg: th, phi_deg: ph } = r.pattern;
  ensureMesh(nt, np);
  const data = r.data[state.comp], peak = r.peak;
  const pos = view.mesh.geometry.getAttribute('position'), col = view.mesh.geometry.getAttribute('color');
  const D = Math.PI / 180;
  for (let it = 0; it < nt; it++) {
    const st = Math.sin(th[it] * D), ct = Math.cos(th[it] * D);
    for (let ip = 0; ip < np; ip++) {
      const i = it * np + ip;
      const [rad, t] = mapGain(data[i], peak);
      pos.setXYZ(i, rad * st * Math.cos(ph[ip] * D), rad * st * Math.sin(ph[ip] * D), rad * ct);
      const c = cmap(t);
      col.setXYZ(i, toLinear(c[0]), toLinear(c[1]), toLinear(c[2]));   // renderer works in linear colour
    }
  }
  pos.needsUpdate = true;
  col.needsUpdate = true;
  view.mesh.geometry.computeVertexNormals();
  view.mesh.geometry.computeBoundingSphere();
  view.meshLines.geometry.computeBoundingSphere();
  applyViewOptions();
  drawColorbar();
  buildPeakMarker();
}
function buildPeakMarker() {
  const { g } = view;
  disposeGroup(g.peak);
  const m = state.result.metrics, D = Math.PI / 180;
  const dir = [Math.sin(m.peak_theta * D) * Math.cos(m.peak_phi * D), Math.sin(m.peak_theta * D) * Math.sin(m.peak_phi * D), Math.cos(m.peak_theta * D)];
  const col = css('--accent');
  g.peak.add(line([[0, 0, 0], dir.map((v) => v * 1.16)], col, 0.95));
  const dot = new THREE.Mesh(new THREE.SphereGeometry(0.016, 12, 8), new THREE.MeshBasicMaterial({ color: col }));
  dot.position.set(...dir.map((v) => v * 1.16));
  const l = label(`${fmt(m.gain_dbi, 1)} dBi`, col, 0.1);
  l.position.set(...dir.map((v) => v * 1.3));
  g.peak.add(dot, l);
}
function buildAntenna() {
  const { g } = view;
  disposeGroup(g.antenna);
  view.cu = null;
  const geo = state.result.geometry;
  const s = state.modelScale / Math.max(geo.extent, 1e-9);
  if (geo.copper && state.result.currents) buildCopper(geo, s);
  const segs = [];
  for (const w of geo.wires) for (let i = 0; i < w.points.length - 1; i++) {
    segs.push({ a: w.points[i], b: w.points[i + 1], r: w.radius, c: (w.current[i] + w.current[i + 1]) / 2, passive: !!w.passive });
  }
  if (segs.length) {
    const cyl = new THREE.CylinderGeometry(1, 1, 1, 10, 1, false);
    const inst = new THREE.InstancedMesh(cyl, new THREE.MeshLambertMaterial(), segs.length);
    const m = new THREE.Matrix4(), q = new THREE.Quaternion(), up = new THREE.Vector3(0, 1, 0), c = new THREE.Color();
    segs.forEach((sg, i) => {
      const a = new THREE.Vector3(...sg.a).multiplyScalar(s), b = new THREE.Vector3(...sg.b).multiplyScalar(s);
      const d = b.clone().sub(a), len = d.length();
      q.setFromUnitVectors(up, d.normalize());
      const rad = Math.max(sg.r * s, 0.0075);
      m.compose(a.add(b).multiplyScalar(0.5), q, new THREE.Vector3(rad, len * 1.02, rad));
      inst.setMatrixAt(i, m);
      if (sg.passive) c.set('#7d848e');
      else if (state.opts.currentColor) c.setRGB(...cmap(0.12 + 0.88 * sg.c), THREE.SRGBColorSpace);
      else c.set('#c8ccd2');
      inst.setColorAt(i, c);
    });
    inst.instanceColor.needsUpdate = true;
    g.antenna.add(inst);
  }
  let lift = 0;
  if (geo.patches.length) lift = Math.max(geo.patches[0].center[2] * s, 0.006);
  for (const p of geo.patches) {
    const box = new THREE.Mesh(new THREE.BoxGeometry(p.size[0] * s, p.size[1] * s, 0.003), new THREE.MeshLambertMaterial({ color: '#c9853a' }));
    box.position.set(p.center[0] * s, p.center[1] * s, lift);
    g.antenna.add(box);
  }
  if (geo.ground) {
    const [gx, gy] = geo.ground.size.map((v) => v * s);
    const plane = new THREE.Mesh(new THREE.PlaneGeometry(gx, gy), new THREE.MeshBasicMaterial({ color: '#5f7f96', transparent: true, opacity: 0.3, side: THREE.DoubleSide, depthWrite: false }));
    g.antenna.add(plane);
    const pts = [], n = 8;
    for (let i = 0; i <= n; i++) {
      const u = -0.5 + i / n;
      pts.push(new THREE.Vector3(u * gx, -gy / 2, 0), new THREE.Vector3(u * gx, gy / 2, 0), new THREE.Vector3(-gx / 2, u * gy, 0), new THREE.Vector3(gx / 2, u * gy, 0));
    }
    g.antenna.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color: '#8fb0c8', transparent: true, opacity: 0.6 })));
  }
  if (geo.board && geo.board.length) {
    const pts = [];
    for (const poly of geo.board) for (let i = 0; i < poly.length - 1; i++) {
      pts.push(new THREE.Vector3(poly[i][0] * s, poly[i][1] * s, -0.002), new THREE.Vector3(poly[i + 1][0] * s, poly[i + 1][1] * s, -0.002));
    }
    g.antenna.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color: '#5fae6e' })));
  }
  for (const f of geo.feeds) {
    const dot = new THREE.Mesh(new THREE.SphereGeometry(0.017, 14, 10), new THREE.MeshBasicMaterial({ color: '#ff3d6e' }));
    dot.position.set(f[0] * s, f[1] * s, geo.patches.length ? lift + 0.004 : f[2] * s);
    g.antenna.add(dot);
  }
}
function applyViewOptions() {
  const { g } = view, o = state.opts;
  if (view.mesh) {
    view.mesh.visible = o.showPattern;
    view.meshLines.visible = o.showPattern && o.showMesh;
    view.mesh.material.opacity = state.opacity;
    view.mesh.material.transparent = state.opacity < 0.999;
    view.mesh.material.depthWrite = state.opacity > 0.6;
    view.mesh.material.needsUpdate = true;
  }
  g.antenna.visible = o.showAntenna;
  g.axes.visible = o.showAxes;
  g.rings.visible = o.showRings;
  g.peak.visible = o.showPattern;
}
function drawColorbar() {
  const c = $('cbar'), dpr = window.devicePixelRatio || 1;
  c.width = 60 * dpr; c.height = 240 * dpr;
  const ctx = c.getContext('2d');
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, 60, 240);
  if (!state.result) return;
  const currentsMode = !!(state.result.currents && state.opts.showCurrents && !state.opts.showPattern);
  const range = currentsMode ? 30 : (state.scale === 'lin' ? 40 : +state.scale);
  const peak = currentsMode ? 0 : state.result.peak;
  const x = 44, y0 = 16, h = 208;
  for (let i = 0; i < h; i++) { ctx.fillStyle = cmapCss(1 - i / (h - 1)); ctx.fillRect(x, y0 + i, 10, 1.5); }
  ctx.fillStyle = css('--muted');
  ctx.font = `11px ${css('--mono')}`;
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (let d = 0; d <= range; d += 10) ctx.fillText(fmt(peak - d, 1), x - 5, y0 + (d / range) * (h - 1));
  ctx.textBaseline = 'alphabetic';
  ctx.fillText(currentsMode ? '|J|' : 'dBi', x + 10, 10);
}
function onHover(ev) {
  const hv = $('hover');
  if (!view.mesh || !state.result || !state.opts.showPattern) { hv.hidden = true; return; }
  const rect = ev.target.getBoundingClientRect();
  const ndc = new THREE.Vector2(((ev.clientX - rect.left) / rect.width) * 2 - 1, -((ev.clientY - rect.top) / rect.height) * 2 + 1);
  view.raycaster.setFromCamera(ndc, view.camera);
  const hit = view.raycaster.intersectObject(view.mesh, false)[0];
  if (!hit || hit.point.length() < 1e-4) { hv.hidden = true; return; }
  const p = hit.point.clone().normalize();
  const th = Math.acos(clamp(p.z, -1, 1)) * 180 / Math.PI;
  const ph = (Math.atan2(p.y, p.x) * 180 / Math.PI + 360) % 360;
  const pat = state.result.pattern, stepT = pat.theta_deg[1], stepP = pat.phi_deg[1];
  const it = clamp(Math.round(th / stepT), 0, pat.n_theta - 1), ip = clamp(Math.round(ph / stepP), 0, pat.n_phi - 1);
  hv.hidden = false;
  hv.style.left = `${ev.clientX - rect.left}px`;
  hv.style.top = `${ev.clientY - rect.top}px`;
  hv.textContent = `θ ${fmt(th, 0)}°  φ ${fmt(ph, 0)}°  ${fmt(state.result.data[state.comp][it * pat.n_phi + ip], 2)} dBi`;
}

// ───────────────────────────────────────────────────────────── 2D canvas helpers
function prep(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}
function niceTicks(lo, hi, n = 5) {
  const span = hi - lo || 1, raw = span / n, mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw);
  const t = [];
  for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + step * 1e-6; v += step) t.push(+v.toFixed(10));
  return t;
}
function tickFmt(v) { const d = Math.abs(v) >= 100 || Number.isInteger(v) ? 0 : (Math.abs(v) >= 10 ? 1 : 2); return fmt(v, d); }

// ───────────────────────────────────────────────────────────── polar cuts
const CUT_DEFS = [
  { id: 'az', label: 'Azimuth · XY plane (θ = 90°)' },
  { id: 'azpk', label: 'Azimuth · cone at peak elevation' },
  { id: 'xz', label: 'Elevation · XZ plane (φ = 0° / 180°)' },
  { id: 'yz', label: 'Elevation · YZ plane (φ = 90° / 270°)' },
  { id: 'el', label: 'Elevation · through the peak direction' },
];
// returns {ang:[deg], vals:{comp:[dBi]}, elev:boolean, note}
function sliceCut(id) {
  const r = state.result, pat = r.pattern, nt = pat.n_theta, np = pat.n_phi, stepT = pat.theta_deg[1], stepP = pat.phi_deg[1];
  const keys = COMPONENTS.map((c) => c.key), vals = Object.fromEntries(keys.map((k) => [k, []])), ang = [];
  if (id === 'az' || id === 'azpk') {
    const thDeg = id === 'az' ? 90 : r.metrics.peak_theta;
    const it = clamp(Math.round(thDeg / stepT), 0, nt - 1);
    for (let ip = 0; ip < np; ip++) { ang.push(pat.phi_deg[ip]); keys.forEach((k) => vals[k].push(r.data[k][it * np + ip])); }
    return { ang, vals, elev: false, note: `θ = ${fmt(pat.theta_deg[it], 0)}°` };
  }
  const phDeg = id === 'xz' ? 0 : id === 'yz' ? 90 : r.metrics.peak_phi;
  const ip0 = Math.round(phDeg / stepP) % (np - 1), ip1 = (ip0 + Math.round(180 / stepP)) % (np - 1);
  for (let it = 0; it < nt; it++) { ang.push(pat.theta_deg[it]); keys.forEach((k) => vals[k].push(r.data[k][it * np + ip0])); }
  for (let it = nt - 2; it >= 0; it--) { ang.push(360 - pat.theta_deg[it]); keys.forEach((k) => vals[k].push(r.data[k][it * np + ip1])); }
  return { ang, vals, elev: true, note: `φ = ${fmt(pat.phi_deg[ip0], 0)}° / ${fmt(pat.phi_deg[ip1], 0)}°` };
}
function beamEdges(ang, v) {
  const n = v.length - 1;                       // last sample duplicates the first
  let im = 0;
  for (let i = 1; i < n; i++) if (v[i] > v[im]) im = i;
  const lim = v[im] - 3, out = [];
  for (const step of [1, -1]) {
    let i = im, cnt = 0;
    while (cnt < n && v[(i + step + n) % n] >= lim) { i = (i + step + n) % n; cnt++; }
    if (cnt >= n) return null;
    const j = (i + step + n) % n, f = (v[i] - lim) / Math.max(v[i] - v[j], 1e-9);
    let d = ang[j] - ang[i];
    if (d > 180) d -= 360; if (d < -180) d += 360;
    out.push(ang[i] + f * d);
  }
  let width = out[0] - out[1];
  width = ((width % 360) + 360) % 360;
  return { edges: out, width, peakAng: ang[im] };
}
function drawPolar(idx) {
  const canvas = $(`polar${idx}`), { ctx, w, h } = prep(canvas);
  if (!state.result || !w || !h) return;
  const cut = sliceCut(state.cuts[idx]);
  const range = state.scale === 'lin' ? 40 : +state.scale;
  const top = Math.ceil(state.result.peak / 5) * 5, bottom = top - Math.ceil(range / 10) * 10;
  const cx = w / 2, cy = h / 2 + 2, R = Math.min(w, h) / 2 - 22;
  // screen angle: azimuth → 0° right, CCW; elevation → 0° up, clockwise
  const toXY = (aDeg, rad) => {
    const a = aDeg * Math.PI / 180;
    return cut.elev ? [cx + rad * Math.sin(a), cy - rad * Math.cos(a)] : [cx + rad * Math.cos(a), cy - rad * Math.sin(a)];
  };
  const rOf = (db) => R * clamp((db - bottom) / (top - bottom), 0, 1);
  ctx.lineWidth = 1;
  ctx.font = `10.5px ${css('--mono')}`;
  ctx.strokeStyle = css('--grid');
  ctx.fillStyle = css('--faint');
  for (let db = top; db >= bottom; db -= 10) {
    ctx.beginPath(); ctx.arc(cx, cy, Math.max(rOf(db), 0.5), 0, Math.PI * 2); ctx.stroke();
    if (db > bottom) { ctx.textAlign = 'left'; ctx.textBaseline = 'bottom'; ctx.fillText(`${db}`, cx + 3, cy - rOf(db) - 1); }
  }
  ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
  for (let a = 0; a < 360; a += 30) {
    const [x1, y1] = toXY(a, R), [x2, y2] = toXY(a, R + 12);
    ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(x1, y1); ctx.stroke();
    ctx.fillText(`${cut.elev && a > 180 ? a - 360 : a}°`, x2, y2);
  }
  const comps = state.allComps ? COMPONENTS : COMPONENTS.filter((c) => c.key === state.comp);
  for (const c of comps) {
    ctx.beginPath();
    cut.ang.forEach((a, i) => { const [x, y] = toXY(a, rOf(cut.vals[c.key][i])); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
    ctx.closePath();
    ctx.strokeStyle = css(c.css);
    ctx.lineWidth = c.key === state.comp ? 2 : 1.2;
    ctx.globalAlpha = c.key === state.comp ? 1 : 0.75;
    ctx.stroke();
    ctx.globalAlpha = 1;
  }
  const bw = beamEdges(cut.ang, cut.vals[state.comp]);
  let info = cut.note;
  if (bw) {
    ctx.setLineDash([4, 4]); ctx.strokeStyle = css('--accent'); ctx.lineWidth = 1;
    for (const e of bw.edges) { const [x, y] = toXY(e, R); ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(x, y); ctx.stroke(); }
    ctx.setLineDash([]);
    info += ` · HPBW ${fmt(bw.width, 1)}°`;
  }
  const hov = canvas._hover;
  if (hov != null) {
    const v = cut.vals[state.comp][hov], [x, y] = toXY(cut.ang[hov], rOf(v));
    ctx.fillStyle = css('--accent'); ctx.beginPath(); ctx.arc(x, y, 3.5, 0, Math.PI * 2); ctx.fill();
    const a = cut.elev && cut.ang[hov] > 180 ? cut.ang[hov] - 360 : cut.ang[hov];
    info = `${cut.elev ? 'θ' : 'φ'} ${fmt(a, 0)}° → ${fmt(v, 2)} dBi`;
  }
  $(`cutInfo${idx}`).textContent = info;
  canvas._geom = { cx, cy, cut };
}
function polarHover(idx, ev) {
  const canvas = $(`polar${idx}`), g = canvas._geom;
  if (!g) return;
  const rect = canvas.getBoundingClientRect(), dx = ev.clientX - rect.left - g.cx, dy = ev.clientY - rect.top - g.cy;
  let a = (g.cut.elev ? Math.atan2(dx, -dy) : Math.atan2(-dy, dx)) * 180 / Math.PI;
  a = (a + 360) % 360;
  let best = 0, bd = 1e9;
  g.cut.ang.forEach((v, i) => { const d = Math.abs(((v - a + 540) % 360) - 180); if (d < bd) { bd = d; best = i; } });
  canvas._hover = best;
  drawPolar(idx);
}
function drawCuts() {
  drawPolar(0); drawPolar(1);
  const comps = state.allComps ? COMPONENTS : COMPONENTS.filter((c) => c.key === state.comp);
  $('cutLegend').innerHTML = comps.map((c) => `<span><i style="background:${css(c.css)}"></i>${c.label}</span>`).join('');
}

// ───────────────────────────────────────────────────────────── charts (sweep)
function drawChart(canvas, cfg) {
  const { ctx, w, h } = prep(canvas);
  if (!w || !h) return;
  const m = { l: 44, r: cfg.right ? 44 : 12, t: 22, b: 24 }, pw = w - m.l - m.r, ph = h - m.t - m.b;
  const xs = cfg.x, x0 = xs[0], x1 = xs[xs.length - 1];
  const X = (v) => m.l + ((v - x0) / (x1 - x0 || 1)) * pw;
  const mkY = (ax) => {
    if (ax.log) { const a = Math.log10(ax.min), b = Math.log10(ax.max); return (v) => m.t + ph - ((Math.log10(clamp(v, ax.min, ax.max)) - a) / (b - a)) * ph; }
    return (v) => m.t + ph - ((clamp(v, ax.min, ax.max) - ax.min) / (ax.max - ax.min || 1)) * ph;
  };
  const YL = mkY(cfg.left), YR = cfg.right ? mkY(cfg.right) : null;
  ctx.font = `10.5px ${css('--mono')}`;
  ctx.lineWidth = 1;
  ctx.strokeStyle = css('--grid');
  ctx.fillStyle = css('--faint');
  ctx.textBaseline = 'middle';
  ctx.textAlign = 'right';
  for (const t of cfg.left.ticks) { const y = YL(t); ctx.beginPath(); ctx.moveTo(m.l, y); ctx.lineTo(m.l + pw, y); ctx.stroke(); ctx.fillText(tickFmt(t), m.l - 5, y); }
  if (cfg.right) { ctx.textAlign = 'left'; for (const t of cfg.right.ticks) ctx.fillText(tickFmt(t), m.l + pw + 5, YR(t)); }
  ctx.textAlign = 'center'; ctx.textBaseline = 'top';
  for (const t of niceTicks(x0, x1, 5)) { const x = X(t); ctx.beginPath(); ctx.moveTo(x, m.t); ctx.lineTo(x, m.t + ph); ctx.stroke(); ctx.fillText(tickFmt(t), x, m.t + ph + 5); }
  ctx.strokeStyle = css('--line2'); ctx.strokeRect(m.l, m.t, pw, ph);
  for (const hl of cfg.hlines || []) {
    ctx.setLineDash([4, 4]); ctx.strokeStyle = css(hl.css || '--muted'); ctx.beginPath(); ctx.moveTo(m.l, YL(hl.y)); ctx.lineTo(m.l + pw, YL(hl.y)); ctx.stroke(); ctx.setLineDash([]);
  }
  if (cfg.markX != null && cfg.markX >= x0 && cfg.markX <= x1) {
    ctx.setLineDash([2, 3]); ctx.strokeStyle = css('--accent'); ctx.beginPath(); ctx.moveTo(X(cfg.markX), m.t); ctx.lineTo(X(cfg.markX), m.t + ph); ctx.stroke(); ctx.setLineDash([]);
  }
  ctx.save(); ctx.beginPath(); ctx.rect(m.l, m.t, pw, ph); ctx.clip();
  for (const s of cfg.series) {
    const Y = s.axis === 'r' ? YR : YL;
    ctx.beginPath(); let pen = false;
    s.y.forEach((v, i) => { if (v == null) { pen = false; return; } const x = X(xs[i]), y = Y(v); pen ? ctx.lineTo(x, y) : ctx.moveTo(x, y); pen = true; });
    ctx.strokeStyle = css(s.css); ctx.lineWidth = 1.8; ctx.stroke();
  }
  ctx.restore();
  // legend / title
  ctx.textAlign = 'left'; ctx.textBaseline = 'middle'; ctx.font = `11px ${css('--sans')}`;
  let lx = m.l;
  const hov = canvas._hover;
  for (const s of cfg.series) {
    const txt = hov != null && s.y[hov] != null ? `${s.name} ${fmt(s.y[hov], 2)}` : s.name;
    ctx.fillStyle = css(s.css); ctx.fillRect(lx, 9, 10, 3);
    ctx.fillStyle = css('--muted'); ctx.fillText(txt, lx + 14, 11);
    lx += ctx.measureText(txt).width + 28;
  }
  if (hov != null) {
    const x = X(xs[hov]);
    ctx.strokeStyle = css('--muted'); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x, m.t); ctx.lineTo(x, m.t + ph); ctx.stroke();
    ctx.textAlign = 'right'; ctx.fillStyle = css('--text'); ctx.font = `10.5px ${css('--mono')}`;
    ctx.fillText(`${fmt(xs[hov], 1)} MHz`, w - 6, 11);
  }
  canvas._plot = { X0: m.l, pw, xs };
}
function axis(vals, opts = {}) {
  const v = vals.filter((x) => x != null && isFinite(x));
  let lo = v.length ? Math.min(...v) : 0, hi = v.length ? Math.max(...v) : 1;
  if (opts.min != null) lo = opts.min;
  if (hi - lo < 0.2) { const mid = (hi + lo) / 2; lo = opts.min != null ? lo : mid - 0.1; hi = lo + 0.2; }
  const rough = niceTicks(lo, hi, 5), step = (rough[1] - rough[0]) || 1;
  const min = Math.floor(lo / step + 1e-9) * step, max = Math.ceil(hi / step - 1e-9) * step;
  const ticks = [];
  for (let t = min; t <= max + step * 1e-6; t += step) ticks.push(+t.toFixed(10));
  return { min, max, ticks };
}
function drawSmith(canvas, sw, markIdx) {
  const { ctx, w, h } = prep(canvas);
  if (!w || !h) return;
  const cx = w / 2, cy = h / 2 + 4, R = Math.min(w, h) / 2 - 14;
  ctx.lineWidth = 1; ctx.strokeStyle = css('--grid');
  ctx.save(); ctx.beginPath(); ctx.arc(cx, cy, R, 0, Math.PI * 2); ctx.clip();
  for (const r of [0, 0.2, 0.5, 1, 2, 5]) { ctx.beginPath(); ctx.arc(cx + R * r / (1 + r), cy, R / (1 + r), 0, Math.PI * 2); ctx.stroke(); }
  for (const x of [0.2, 0.5, 1, 2, 5]) for (const sgn of [1, -1]) { ctx.beginPath(); ctx.arc(cx + R, cy - sgn * R / x, R / x, 0, Math.PI * 2); ctx.stroke(); }
  ctx.beginPath(); ctx.moveTo(cx - R, cy); ctx.lineTo(cx + R, cy); ctx.stroke();
  ctx.restore();
  ctx.strokeStyle = css('--line2'); ctx.beginPath(); ctx.arc(cx, cy, R, 0, Math.PI * 2); ctx.stroke();
  // SWR = 2 circle
  ctx.setLineDash([4, 4]); ctx.strokeStyle = css('--ok'); ctx.beginPath(); ctx.arc(cx, cy, R / 3, 0, Math.PI * 2); ctx.stroke(); ctx.setLineDash([]);
  ctx.font = `11px ${css('--sans')}`; ctx.fillStyle = css('--muted'); ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
  ctx.fillText('Smith (50 Ω)', 4, 10);
  if (!sw) return;
  const pt = (i) => {
    const zr = sw.r[i] / 50, zi = sw.x[i] / 50, den = (zr + 1) ** 2 + zi ** 2;
    return [cx + R * ((zr * zr - 1 + zi * zi) / den), cy - R * (2 * zi / den)];
  };
  ctx.beginPath();
  sw.freq_mhz.forEach((_, i) => { const [x, y] = pt(i); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
  ctx.strokeStyle = css('--c-theta'); ctx.lineWidth = 1.8; ctx.stroke();
  const dot = (i, colour, rad) => { const [x, y] = pt(i); ctx.fillStyle = colour; ctx.beginPath(); ctx.arc(x, y, rad, 0, Math.PI * 2); ctx.fill(); };
  dot(0, css('--muted'), 3);
  if (markIdx != null) dot(markIdx, css('--accent'), 4.5);
  if (canvas._hover != null) {
    dot(canvas._hover, css('--text'), 3.5);
    ctx.fillStyle = css('--text'); ctx.textAlign = 'right'; ctx.font = `10.5px ${css('--mono')}`;
    const i = canvas._hover;
    ctx.fillText(`${fmt(sw.r[i], 1)} ${sw.x[i] < 0 ? '−' : '+'} j${fmt(Math.abs(sw.x[i]), 1)} Ω`, w - 4, 10);
  }
}
const SWEEP_CANVASES = ['chSwr', 'chZ', 'chGain', 'chSmith'];
function drawSweep() {
  const sw = state.sweep;
  if (!sw) { SWEEP_CANVASES.forEach((id) => prep($(id))); drawSmith($('chSmith'), null); return; }
  const f0 = params().freq_mhz;
  let mi = 0;
  sw.freq_mhz.forEach((f, i) => { if (Math.abs(f - f0) < Math.abs(sw.freq_mhz[mi] - f0)) mi = i; });
  const inRange = f0 >= sw.freq_mhz[0] && f0 <= sw.freq_mhz[sw.freq_mhz.length - 1];
  drawChart($('chSwr'), { x: sw.freq_mhz, markX: f0, left: { min: 1, max: 10, log: true, ticks: [1, 1.5, 2, 3, 5, 10] },
    series: [{ name: 'SWR', css: '--c-theta', y: sw.swr }], hlines: [{ y: 2, css: '--ok' }] });
  drawChart($('chZ'), { x: sw.freq_mhz, markX: f0, left: axis([...sw.r, ...sw.x].map((v) => clamp(v, -1000, 1000))),
    series: [{ name: 'R (Ω)', css: '--c-phi', y: sw.r }, { name: 'X (Ω)', css: '--c-lhcp', y: sw.x }], hlines: [{ y: 0 }] });
  const hasFb = sw.front_back_db.some((v) => v != null);
  drawChart($('chGain'), { x: sw.freq_mhz, markX: f0, left: axis(sw.gain_dbi), right: hasFb ? axis(sw.front_back_db, { min: 0 }) : null,
    series: [{ name: 'Gain (dBi)', css: '--c-rhcp', y: sw.gain_dbi }].concat(hasFb ? [{ name: 'F/B (dB, right)', css: '--c-total', y: sw.front_back_db, axis: 'r' }] : []) });
  drawSmith($('chSmith'), sw, inRange ? mi : null);
}
function sweepHover(ev) {
  const sw = state.sweep, c = ev.currentTarget;
  if (!sw) return;
  let idx = null;
  if (ev.type !== 'pointerleave' && c._plot) {
    const rect = c.getBoundingClientRect(), fx = (ev.clientX - rect.left - c._plot.X0) / c._plot.pw;
    idx = clamp(Math.round(fx * (sw.freq_mhz.length - 1)), 0, sw.freq_mhz.length - 1);
  }
  SWEEP_CANVASES.forEach((id) => { $(id)._hover = idx; });
  drawSweep();
}

// ───────────────────────────────────────────────────────────── panels
function renderPresets() {
  const el = $('presetList');
  el.innerHTML = '';
  let group = null;
  for (const p of state.presets) {
    if (p.group !== group) { group = p.group; const g = document.createElement('div'); g.className = 'group'; g.textContent = group; el.append(g); }
    const b = document.createElement('button');
    b.textContent = p.name;
    b.classList.toggle('on', p.id === state.presetId);
    b.addEventListener('click', () => selectPreset(p.id));
    el.append(b);
  }
}
function renderForm() {
  const p = preset(), form = $('paramForm'), vals = params();
  $('presetDesc').textContent = p.description;
  form.innerHTML = '';
  for (const f of p.schema) {
    const lab = document.createElement('label'), sp = document.createElement('span');
    sp.textContent = f.label;
    lab.append(sp);
    if (f.options) {
      const sel = document.createElement('select');
      for (const o of f.options) sel.add(new Option(o.label, o.value));
      sel.value = vals[f.key];
      sel.addEventListener('change', () => { vals[f.key] = sel.value; scheduleAnalyze(); });
      lab.append(sel);
    } else {
      const box = document.createElement('div'), inp = document.createElement('input');
      box.className = 'field';
      Object.assign(inp, { type: 'number', min: f.min, max: f.max, step: f.step, value: vals[f.key] });
      inp.addEventListener('input', () => { const v = parseFloat(inp.value); if (isFinite(v)) { vals[f.key] = v; scheduleAnalyze(); } });
      box.append(inp);
      if (f.unit) { const u = document.createElement('em'); u.textContent = f.unit; box.append(u); }
      lab.append(box);
    }
    form.append(lab);
  }
}
function metricCard(labelText, value, unit = '', cls = '', tone = '') {
  return `<div class="metric ${cls}"><small>${labelText}</small><b class="${tone}">${value}${unit && value !== '—' ? `<em>${unit}</em>` : ''}</b></div>`;
}
function renderMetrics() {
  const m = state.result.metrics, i = state.result.info;
  const swrTone = m.swr <= 1.5 ? 'ok' : m.swr <= 2 ? 'warn' : 'bad';
  const z = m.z_real == null ? '—' : `${fmt(m.z_real, 1)} ${m.z_imag < 0 ? '−' : '+'} j${fmt(Math.abs(m.z_imag), 1)}`;
  const bw = (v) => (v == null ? '—' : v >= 359.5 ? '360' : fmt(v, 1));
  $('metrics').innerHTML = [
    metricCard('Gain', fmt(m.gain_dbi, 2), 'dBi', 'hero'),
    metricCard('Directivity', fmt(m.directivity_dbi, 2), 'dBi'),
    metricCard('Radiation efficiency', fmt(m.efficiency * 100, 1), '%'),
    metricCard('Peak direction θ / φ', `${fmt(m.peak_theta, 0)}° / ${fmt(m.peak_phi, 0)}°`),
    metricCard('HPBW · E-plane', bw(m.hpbw_e_deg), '°'),
    metricCard('HPBW · H-plane', bw(m.hpbw_h_deg), '°'),
    metricCard('Front-to-back ratio', fmt(m.front_back_db, 1), 'dB'),
    metricCard('Highest side lobe', fmt(m.sidelobe_db, 1), 'dB'),
    metricCard('Polarization', m.polarization, '', 'wide'),
    metricCard('Axial ratio', m.axial_ratio_db >= 39.9 ? '> 40' : fmt(m.axial_ratio_db, 2), 'dB'),
    metricCard('SWR (50 Ω)', fmt(m.swr, 2), '', '', swrTone),
    metricCard('Input impedance', z, 'Ω', 'wide'),
    metricCard('Return loss', fmt(m.return_loss_db, 1), 'dB'),
    metricCard('Power balance', m.power_balance == null ? '—' : fmt(m.power_balance, 4)),
  ].join('');
  const t = i.timings_ms, rows = [
    ['Model', i.name], ['Solver', i.solver], ['Frequency', `${fmt(i.freq_mhz, 1)} MHz`], ['Wavelength', `${fmt(i.wavelength_mm, 1)} mm`],
    i.cells ? ['Cells / time steps', `${(i.cells / 1e6).toFixed(2)} M / ${i.steps.toLocaleString('en-US')}`]
      : ['Segments / unknowns', i.segments ? `${i.segments} / ${i.unknowns}` : '—'],
    ['Directions', (i.directions || 0).toLocaleString('en-US')], ['Backend', BACKEND_LABEL[i.backend] || i.backend],
    ...(i.cells ? [['Run time', `${(t.total / 60000).toFixed(1)} min`]] : [['Matrix fill', t.fill != null ? `${fmt(t.fill, 1)} ms` : '—'], ['Solve', t.solve != null ? `${fmt(t.solve, 2)} ms` : '—']]),
    ...(i.cells ? [] : [['Far field', `${fmt(t.farfield, 1)} ms`], ['Total', `${fmt(t.total, 1)} ms`]]),
  ];
  $('info').innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join('');
  $('notes').innerHTML = i.notes.map((n) => `<li class="${n.startsWith('Warning') ? 'warn' : ''}">${n}</li>`).join('');
  $('viewTitle').innerHTML = `<b>${i.name}</b> · ${fmt(i.freq_mhz, 1)} MHz · λ ${fmt(i.wavelength_mm, 1)} mm`;
  $('status').textContent = i.cells
    ? `Full-wave · ${(i.cells / 1e6).toFixed(1)} M cells · ${(t.total / 60000).toFixed(1)} min run (cached)`
    : `${fmt(t.total, 0)} ms · ${BACKEND_LABEL[i.backend] || i.backend}`;
}

// ───────────────────────────────────────────────────────────── actions
let debounce = null;
function scheduleAnalyze() { clearTimeout(debounce); debounce = setTimeout(analyze, 350); }
async function analyze() {
  clearTimeout(debounce);
  const p = preset();
  if (!p) return;
  const id = ++state.reqId;
  setBusy(1);
  try {
    const r = await api('/api/analyze', { type: p.type, params: params(), resolution_deg: +state.res, backend: state.backend });
    if (id !== state.reqId) return;                       // a newer request is in flight
    if (r.pending) { watchJob(r.key, id); return; }
    hideJob();
    r.data = Object.fromEntries(Object.entries(r.pattern.components).map(([k, v]) => [k, decodeF32(v)]));
    r.peak = r.metrics.gain_dbi;
    const first = !state.result || state.result.presetId !== p.id;
    r.presetId = p.id;
    state.result = r;
    if (first) defaultCuts();
    banner('');
    updatePattern();
    buildAntenna();
    renderMetrics();
    drawCuts();
    if (r.sweep) {
      state.sweep = r.sweep;
      $('sweepInfo').textContent = r.sweep.note || '';
    }
    if (state.sweep) drawSweep();
    if (!document.body.dataset.ready) {
      applyUrlView();
      document.body.dataset.ready = '1';
      if (URLP.get('static') === '1') {            // headless screenshots: draw once, stop the loop
        setTimeout(() => {
          view.controls.update();
          updateCurrents();
          drawCuts(); if (state.sweep) drawSweep();
          view.renderer.setAnimationLoop(null);
          resizeScene();
          view.renderer.render(view.scene, view.camera);
          const img = new Image();                 // headless capture does not composite WebGL
          img.src = $('gl').toDataURL('image/png');
          img.style.cssText = 'position:absolute;inset:0;width:100%;height:100%;pointer-events:none';
          $('viewport').insertBefore(img, $('hover'));
          document.body.dataset.shot = String(img.src.length);
        }, 300);
      }
    }
  } catch (e) {
    if (id === state.reqId) { banner(e.message); $('status').textContent = 'Error'; }
  } finally {
    setBusy(-1);
    if (!state.busy && state.result && id === state.reqId) renderMetrics();
  }
}
// ───────────────────────────────────────────────────────────── full-wave jobs
function hideJob() { $('jobBox').hidden = true; state.job = null; }
async function watchJob(key, reqId) {
  state.job = key;
  const box = $('jobBox');
  box.hidden = false;
  $('jobText').textContent = 'Starting the full-wave simulation…';
  $('jobBar').style.width = '2%';
  while (state.job === key && reqId === state.reqId) {
    let st;
    try { st = await api(`/api/job?key=${encodeURIComponent(key)}`); } catch (e) { banner(e.message); break; }
    if (st.state === 'done') { hideJob(); analyze(); return; }
    if (st.state === 'error') { hideJob(); banner(`Simulation failed: ${st.error}`); return; }
    if (st.state === 'cancelled') { hideJob(); $('status').textContent = 'Cancelled'; return; }
    const pr = st.progress || {};
    if (st.state === 'queued') {
      $('jobText').textContent = `Waiting for the GPU (position ${st.queue_position} in the queue)…`;
    } else {
      // progress = how far the field has decayed towards the -45 dB stop level
      const dec = Math.min(1, Math.max(0, -(pr.decay_db || 0) / 45));
      const stepFrac = pr.max ? pr.step / pr.max : 0;
      const frac = Math.max(0.03, Math.min(0.99, 0.15 * Math.min(1, stepFrac * 8) + 0.85 * dec));
      const el = st.elapsed || pr.elapsed || 0;
      const eta = frac > 0.08 ? el / frac - el : null;
      const mmss = (t) => `${Math.floor(t / 60)}:${String(Math.round(t % 60)).padStart(2, '0')}`;
      $('jobBar').style.width = `${(frac * 100).toFixed(1)}%`;
      $('jobText').textContent = `Full-wave FDTD on the GPU · step ${(pr.step || 0).toLocaleString('en-US')} · field ${pr.decay_db ?? 0} dB · ${mmss(el)} elapsed` + (eta ? ` · ~${mmss(eta)} left` : '');
    }
    $('status').textContent = 'Simulating…';
    await new Promise((res) => setTimeout(res, 1500));
  }
}

// ───────────────────────────────────────────────────────────── surface currents
const COPPER = { top: '#c9853a', bottom: '#9a6a34' };
function buildCopper(geo, s) {
  const g = view.g.antenna;
  const cur = state.result.currents;
  view.cu = [];
  view.cuPhase = view.cuPhase || 0;
  let gmax = 0;
  for (const L of cur.layers) gmax = Math.max(gmax, L.max);
  geo.copper.forEach((layer, li) => {
    const cells = decodeF32(layer.cells);
    const n = layer.n;
    const J = cur.layers[li];
    const jxr = decodeF32(J.jx_re), jxi = decodeF32(J.jx_im), jyr = decodeF32(J.jy_re), jyi = decodeF32(J.jy_im);
    const mesh = new THREE.InstancedMesh(new THREE.PlaneGeometry(1, 1), new THREE.MeshBasicMaterial({ side: THREE.DoubleSide }), n);
    const m = new THREE.Matrix4();
    const zoff = layer.z * s + (layer.name === 'top' ? 0.002 : -0.002);
    for (let i = 0; i < n; i++) {
      m.makeScale(cells[4 * i + 2] * s * 1.02, cells[4 * i + 3] * s * 1.02, 1);
      m.setPosition(cells[4 * i] * s, cells[4 * i + 1] * s, zoff);
      mesh.setMatrixAt(i, m);
      mesh.setColorAt(i, new THREE.Color(COPPER[layer.name] || COPPER.top));
    }
    g.add(mesh);
    // arrows on a coarse lattice
    const pick = [];
    const spacing = geo.extent * 0.045;
    const seen = new Set();
    for (let i = 0; i < n; i++) {
      const key = `${Math.round(cells[4 * i] / spacing)},${Math.round(cells[4 * i + 1] / spacing)}`;
      if (!seen.has(key)) { seen.add(key); pick.push(i); }
    }
    const cone = new THREE.ConeGeometry(0.5, 1, 6);
    cone.rotateZ(-Math.PI / 2);                     // point along +x
    const arrows = new THREE.InstancedMesh(cone, new THREE.MeshBasicMaterial({ color: layer.name === 'top' ? '#ffffff' : '#bfe3ff' }), pick.length);
    g.add(arrows);
    view.cu.push({ mesh, arrows, pick, cells, n, jxr, jxi, jyr, jyi, gmax, z: zoff + (layer.name === 'top' ? 0.004 : -0.004), name: layer.name, s, spacing });
  });
  updateCurrents();
}
function updateCurrents() {
  if (!view.cu) return;
  const on = state.opts.showCurrents, anim = state.opts.animateFlow;
  const ph = view.cuPhase || 0, c = Math.cos(ph), sn = Math.sin(ph);
  const col = new THREE.Color(), m = new THREE.Matrix4(), q = new THREE.Quaternion(), zAxis = new THREE.Vector3(0, 0, 1);
  for (const L of view.cu) {
    const range = 30, ref = L.gmax || 1;
    for (let i = 0; i < L.n; i++) {
      if (!on) { col.set(COPPER[L.name] || COPPER.top); L.mesh.setColorAt(i, col); continue; }
      let mag;
      if (anim) {
        const x = L.jxr[i] * c - L.jxi[i] * sn, y = L.jyr[i] * c - L.jyi[i] * sn;
        mag = Math.hypot(x, y);
      } else {
        mag = Math.sqrt(L.jxr[i] ** 2 + L.jxi[i] ** 2 + L.jyr[i] ** 2 + L.jyi[i] ** 2);
      }
      const t = Math.max(0, 1 + 20 * Math.log10(Math.max(mag, 1e-30) / ref) / range);
      col.setRGB(...cmap(t), THREE.SRGBColorSpace);
      L.mesh.setColorAt(i, col);
    }
    L.mesh.instanceColor.needsUpdate = true;
    L.arrows.visible = on;
    if (!on) continue;
    L.pick.forEach((i, a) => {
      const x = anim ? L.jxr[i] * c - L.jxi[i] * sn : L.jxr[i];
      const y = anim ? L.jyr[i] * c - L.jyi[i] * sn : L.jyr[i];
      const mag = Math.hypot(x, y);
      const k = Math.sqrt(Math.min(1, mag / ref));
      const len = L.spacing * L.s * 0.9 * k;
      q.setFromAxisAngle(zAxis, Math.atan2(y, x));
      m.compose(new THREE.Vector3(L.cells[4 * i] * L.s, L.cells[4 * i + 1] * L.s, L.z), q,
        new THREE.Vector3(Math.max(len, 1e-6), Math.max(len * 0.45, 1e-6), Math.max(len * 0.45, 1e-6)));
      L.arrows.setMatrixAt(a, m);
    });
    L.arrows.instanceMatrix.needsUpdate = true;
  }
}

function defaultCuts() {
  const m = state.result.metrics, pole = m.peak_theta < 12 || m.peak_theta > 168;
  state.cuts = pole ? ['xz', 'yz'] : ['az', 'el'];
  $('cutSel0').value = state.cuts[0];
  $('cutSel1').value = state.cuts[1];
}
function selectPreset(id) {
  state.presetId = id;
  const p = preset();
  if (!state.paramsById[id]) state.paramsById[id] = structuredClone(p.params);
  state.sweep = null;
  hideJob();
  const fw = p.type.startsWith('fdtd_');
  $('sweepBtn').disabled = fw;
  $('sweepBtn').title = fw ? 'Full-wave results include the frequency sweep automatically.' : '';
  $('swStart').value = p.sweep.start_mhz; $('swStop').value = p.sweep.stop_mhz; $('swPts').value = p.sweep.points;
  $('sweepInfo').textContent = '';
  renderPresets(); renderForm(); drawSweep(); save();
  analyze();
}
async function importDesign(file) {
  if (!file) return;
  setBusy(1, 'Importing…');
  try {
    const content = await file.text();
    const r = await api('/api/import', { name: file.name, content });
    const i = state.presets.findIndex((p) => p.id === r.preset.id);
    if (i >= 0) state.presets[i] = r.preset; else state.presets.push(r.preset);
    delete state.paramsById[r.preset.id];
    state.result = null;
    banner('');
    selectPreset(r.preset.id);
  } catch (e) { banner(e.message); } finally {
    setBusy(-1);
    $('importFile').value = '';
  }
}
async function runSweep() {
  const p = preset(), btn = $('sweepBtn');
  btn.disabled = true;
  setBusy(1, 'Sweeping frequency…');
  try {
    const sw = await api('/api/sweep', { type: p.type, params: params(), start_mhz: +$('swStart').value, stop_mhz: +$('swStop').value, points: +$('swPts').value });
    state.sweep = sw;
    let best = 0;
    sw.swr.forEach((v, i) => { if (v < sw.swr[best]) best = i; });
    const ok = sw.freq_mhz.filter((_, i) => sw.swr[i] <= 2);
    $('sweepInfo').textContent = `${sw.freq_mhz.length} points · ${fmt(sw.time_ms, 0)} ms · lowest SWR ${fmt(sw.swr[best], 2)} @ ${fmt(sw.freq_mhz[best], 1)} MHz` +
      (ok.length ? ` · SWR ≤ 2: ${fmt(ok[0], 1)}–${fmt(ok[ok.length - 1], 1)} MHz` : '');
    banner('');
    drawSweep();
  } catch (e) { banner(e.message); } finally {
    btn.disabled = false; setBusy(-1);
    if (state.result) renderMetrics();
  }
}
async function runBench() {
  const p = preset(), btn = $('benchBtn'), out = $('benchOut');
  btn.disabled = true;
  setBusy(1, 'Benchmarking…');
  try {
    const b = await api('/api/benchmark', { type: p.type, params: params(), resolution_deg: +state.res });
    const max = Math.max(...b.results.map((r) => r.farfield_ms));
    const cpu = b.results.find((r) => r.backend === 'numpy'), gpu = b.results.find((r) => r.backend === 'mlx');
    out.innerHTML = `<div>${b.directions.toLocaleString('en-US')} directions × ${b.sources.toLocaleString('en-US')} current samples</div>` +
      b.results.map((r) => `<div class="bar"><span>${BACKEND_LABEL[r.backend] || r.backend}</span><div><i style="width:${(r.farfield_ms / max) * 100}%"></i></div><span>${fmt(r.farfield_ms, 1)} ms</span></div>`).join('') +
      (cpu && gpu ? `<div>GPU speed-up: ${fmt(cpu.farfield_ms / gpu.farfield_ms, 1)}×</div>` : '') + (b.note ? `<div>${b.note}</div>` : '');
  } catch (e) { banner(e.message); } finally {
    btn.disabled = false; setBusy(-1);
    if (state.result) renderMetrics();
  }
}
function exportCsv() {
  const r = state.result;
  if (!r) return;
  const pat = r.pattern, rows = ['theta_deg,phi_deg,total_dbi,theta_dbi,phi_dbi,rhcp_dbi,lhcp_dbi'];
  for (let it = 0; it < pat.n_theta; it++) for (let ip = 0; ip < pat.n_phi; ip++) {
    const i = it * pat.n_phi + ip;
    rows.push([pat.theta_deg[it], pat.phi_deg[ip], ...COMPONENTS.map((c) => r.data[c.key][i].toFixed(3))].join(','));
  }
  download(`${state.presetId}_pattern.csv`, rows.join('\n'), 'text/csv');
}
function exportSweepCsv() {
  const s = state.sweep;
  if (!s) { banner('Run a sweep in the “Frequency sweep” tab first.'); return; }
  const rows = ['freq_mhz,r_ohm,x_ohm,swr,return_loss_db,gain_dbi,front_back_db'];
  s.freq_mhz.forEach((f, i) => rows.push([f, s.r[i], s.x[i], s.swr[i], s.return_loss_db[i], s.gain_dbi[i], s.front_back_db[i] ?? ''].join(',')));
  download(`${state.presetId}_sweep.csv`, rows.join('\n'), 'text/csv');
}
function setTheme(t) {
  state.theme = t;
  document.documentElement.dataset.theme = t;
  buildStatic();
  if (state.result) { buildPeakMarker(); drawColorbar(); drawCuts(); drawSweep(); }
  save();
}
function segButtons(id, attr, current, onPick) {
  const el = $(id);
  const mark = (v) => el.querySelectorAll('button').forEach((b) => b.classList.toggle('on', b.dataset[attr] === v));
  el.addEventListener('click', (ev) => { const b = ev.target.closest('button'); if (!b) return; mark(b.dataset[attr]); onPick(b.dataset[attr]); });
  if (current != null) mark(current);
}
function bindUi() {
  segButtons('compSeg', 'comp', state.comp, (v) => { state.comp = v; updatePattern(); drawCuts(); save(); });
  segButtons('viewSeg', 'view', null, (v) => { setView(v); $('viewSeg').querySelectorAll('button').forEach((b) => b.classList.remove('on')); });
  segButtons('tabNav', 'tab', 'cuts', (v) => {
    for (const t of ['cuts', 'sweep', 'speed', 'data']) $(`tab-${t}`).hidden = t !== v;
    if (v === 'cuts') drawCuts();
    if (v === 'sweep') drawSweep();
  });
  $('scaleSel').value = state.scale;
  $('scaleSel').addEventListener('change', (e) => { state.scale = e.target.value; updatePattern(); drawCuts(); save(); });
  $('opacityRng').value = state.opacity;
  $('opacityRng').addEventListener('input', (e) => { state.opacity = +e.target.value; applyViewOptions(); save(); });
  $('modelRng').value = state.modelScale;
  $('modelRng').addEventListener('input', (e) => { state.modelScale = +e.target.value; if (state.result) buildAntenna(); save(); });
  $('resSel').value = state.res;
  $('resSel').addEventListener('change', (e) => { state.res = e.target.value; save(); analyze(); });
  $('backendSel').addEventListener('change', (e) => { state.backend = e.target.value; analyze(); });
  $('runBtn').addEventListener('click', analyze);
  $('resetBtn').addEventListener('click', () => { state.paramsById[state.presetId] = structuredClone(preset().params); renderForm(); analyze(); });
  $('paramForm').addEventListener('submit', (e) => { e.preventDefault(); analyze(); });
  $('toggles').querySelectorAll('input').forEach((cb) => {
    cb.checked = state.opts[cb.dataset.opt];
    cb.addEventListener('change', () => {
      state.opts[cb.dataset.opt] = cb.checked;
      if (cb.dataset.opt === 'currentColor' && state.result) buildAntenna();
      if (cb.dataset.opt === 'showCurrents' || cb.dataset.opt === 'animateFlow') updateCurrents();
      if (['showCurrents', 'showPattern'].includes(cb.dataset.opt)) drawColorbar();
      applyViewOptions(); save();
    });
  });
  $('pngBtn').addEventListener('click', () => {
    view.renderer.render(view.scene, view.camera);
    const a = document.createElement('a');
    a.href = $('gl').toDataURL('image/png'); a.download = `${state.presetId}_pattern.png`; a.click();
  });
  $('themeBtn').addEventListener('click', () => setTheme(state.theme === 'dark' ? 'light' : 'dark'));
  [0, 1].forEach((i) => {
    const sel = $(`cutSel${i}`);
    for (const c of CUT_DEFS) sel.add(new Option(c.label, c.id));
    sel.value = state.cuts[i];
    sel.addEventListener('change', () => { state.cuts[i] = sel.value; $(`polar${i}`)._hover = null; drawPolar(i); });
    const cv = $(`polar${i}`);
    cv.addEventListener('pointermove', (ev) => polarHover(i, ev));
    cv.addEventListener('pointerleave', () => { cv._hover = null; drawPolar(i); });
    new ResizeObserver(() => drawPolar(i)).observe(cv);
  });
  $('allComps').addEventListener('change', (e) => { state.allComps = e.target.checked; drawCuts(); });
  $('sweepBtn').addEventListener('click', runSweep);
  $('jobCancel').addEventListener('click', async () => {
    const key = state.job;
    if (!key) return;
    try { await api('/api/job/cancel', { key }); } catch (e) { banner(e.message); }
    hideJob();
    $('status').textContent = 'Cancelled';
  });
  $('importBtn').addEventListener('click', () => $('importFile').click());
  $('importFile').addEventListener('change', (e) => importDesign(e.target.files[0]));
  $('benchBtn').addEventListener('click', runBench);
  $('csvBtn').addEventListener('click', exportCsv);
  $('sweepCsvBtn').addEventListener('click', exportSweepCsv);
  $('jsonBtn').addEventListener('click', () => {
    if (state.result) download(`${state.presetId}_metrics.json`, JSON.stringify({ info: state.result.info, params: params(), metrics: state.result.metrics }, null, 2), 'application/json');
  });
  SWEEP_CANVASES.forEach((id) => {
    const c = $(id);
    c.addEventListener('pointermove', sweepHover);
    c.addEventListener('pointerleave', sweepHover);
    new ResizeObserver(() => { if (!$('tab-sweep').hidden) drawSweep(); }).observe(c);
  });
}

// URL parameters (shareable views, README screenshots):
// ?preset=<id>&view=iso|top|side|front&pattern=0|1&currents=0|1&anim=0|1&model=<0.1..2.5>
//  &opacity=<0.15..1>&scale=20|30|40|lin&tab=cuts|sweep|speed|data&theme=dark|light&res=<deg>
const URLP = new URLSearchParams(location.search);
function applyUrlParams() {
  const b = (k) => URLP.get(k) === '1';
  if (URLP.has('preset')) state.presetId = URLP.get('preset');
  if (URLP.has('pattern')) state.opts.showPattern = b('pattern');
  if (URLP.has('currents')) state.opts.showCurrents = b('currents');
  if (URLP.has('anim')) state.opts.animateFlow = b('anim');
  if (URLP.has('model')) state.modelScale = +URLP.get('model');
  if (URLP.has('opacity')) state.opacity = +URLP.get('opacity');
  if (URLP.has('scale')) state.scale = URLP.get('scale');
  if (URLP.has('res')) state.res = URLP.get('res');
  if (URLP.has('theme')) state.theme = URLP.get('theme');
}
function applyUrlView() {
  if (URLP.has('view')) document.querySelector(`#viewSeg [data-view="${URLP.get('view')}"]`)?.click();
  if (URLP.has('tab')) document.querySelector(`#tabNav [data-tab="${URLP.get('tab')}"]`)?.click();
}

async function main() {
  load();
  applyUrlParams();
  document.documentElement.dataset.theme = state.theme;
  initScene();
  buildStatic();
  bindUi();
  try {
    const p = await api('/api/presets');
    state.presets = p.presets;
    const sel = $('backendSel');
    sel.add(new Option(`Auto (${BACKEND_LABEL[p.default_backend] || p.default_backend})`, 'auto'));
    for (const b of p.backends) sel.add(new Option(BACKEND_LABEL[b] || b, b));
    if (!state.presets.some((x) => x.id === state.presetId)) state.presetId = state.presets[0].id;
    selectPreset(state.presetId);
  } catch (e) {
    banner(e.message);
    $('status').textContent = 'No server';
  }
}
main();

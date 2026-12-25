/* Inférence YOLO dans le navigateur. Reproduit le pré- et post-traitement d'ultralytics
   (letterbox, NMS par classe, masques) et les perturbations de src/robustness.py. */
importScripts('vendor/ort.wasm.min.js');
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = new URL('vendor/', self.location.href).href;

const WASM_BYTES = 14848852;
const sessions = {};
let wasm = null, last = null;

async function download(url, onBytes) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url} : HTTP ${res.status}`);
  const reader = res.body.getReader(), parts = [];
  let n = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); n += value.length; onBytes(n);
  }
  const out = new Uint8Array(n);
  let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}

async function load(key, model) {
  if (sessions[key]) return;
  const got = { wasm: 0, model: 0 }, total = model.bytes + (wasm ? 0 : WASM_BYTES);
  const tell = () => postMessage({ type: 'progress', value: Math.min(1, (got.wasm + got.model) / total) });
  const [w, m] = await Promise.all([
    wasm || download('vendor/ort-wasm-simd-threaded.wasm', n => { got.wasm = n; tell(); }),
    download('model/' + model.file, n => { got.model = n; tell(); }),
  ]);
  if (!wasm) { wasm = w; ort.env.wasm.wasmBinary = w.buffer; }
  sessions[key] = await ort.InferenceSession.create(m, { executionProviders: ['wasm'] });
}

/* --- images RVBA ------------------------------------------------------- */
function resize(src, w, h, W, H) {            // équivalent de cv2.INTER_LINEAR
  const out = new Uint8ClampedArray(W * H * 4), sx = w / W, sy = h / H;
  for (let y = 0; y < H; y++) {
    const fy = Math.min(h - 1, Math.max(0, (y + .5) * sy - .5)), y0 = fy | 0, y1 = Math.min(h - 1, y0 + 1), b = fy - y0;
    for (let x = 0; x < W; x++) {
      const fx = Math.min(w - 1, Math.max(0, (x + .5) * sx - .5)), x0 = fx | 0, x1 = Math.min(w - 1, x0 + 1), a = fx - x0;
      const i = (y0 * w + x0) * 4, j = (y0 * w + x1) * 4, k = (y1 * w + x0) * 4, l = (y1 * w + x1) * 4, o = (y * W + x) * 4;
      for (let c = 0; c < 3; c++)
        out[o + c] = (src[i + c] * (1 - a) + src[j + c] * a) * (1 - b) + (src[k + c] * (1 - a) + src[l + c] * a) * b;
      out[o + 3] = 255;
    }
  }
  return out;
}

function shrinkArea(src, w, h, W, H) {        // équivalent de cv2.INTER_AREA
  const out = new Uint8ClampedArray(W * H * 4), sx = w / W, sy = h / H;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const xa = x * sx, xb = Math.min(w, xa + sx), ya = y * sy, yb = Math.min(h, ya + sy);
    let r = 0, g = 0, b = 0, s = 0;
    for (let v = ya | 0; v < yb; v++) for (let u = xa | 0; u < xb; u++) {
      const p = (Math.min(yb, v + 1) - Math.max(ya, v)) * (Math.min(xb, u + 1) - Math.max(xa, u)), i = (v * w + u) * 4;
      r += src[i] * p; g += src[i + 1] * p; b += src[i + 2] * p; s += p;
    }
    const o = (y * W + x) * 4;
    out[o] = r / s; out[o + 1] = g / s; out[o + 2] = b / s; out[o + 3] = 255;
  }
  return out;
}

function gaussianBlur(src, w, h, sigma) {
  const r = Math.round(sigma * 3), k = [];
  let s = 0;
  for (let i = -r; i <= r; i++) { const v = Math.exp(-i * i / (2 * sigma * sigma)); k.push(v); s += v; }
  const tmp = new Float32Array(w * h * 3), out = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) for (let i = -r; i <= r; i++) {
    const u = Math.min(w - 1, Math.max(0, x + i)), p = k[i + r] / s, a = (y * w + u) * 4, o = (y * w + x) * 3;
    tmp[o] += src[a] * p; tmp[o + 1] += src[a + 1] * p; tmp[o + 2] += src[a + 2] * p;
  }
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let R = 0, G = 0, B = 0;
    for (let i = -r; i <= r; i++) {
      const v = Math.min(h - 1, Math.max(0, y + i)), p = k[i + r] / s, a = (v * w + x) * 3;
      R += tmp[a] * p; G += tmp[a + 1] * p; B += tmp[a + 2] * p;
    }
    const o = (y * w + x) * 4;
    out[o] = R; out[o + 1] = G; out[o + 2] = B; out[o + 3] = 255;
  }
  return out;
}

const mapPixels = (src, f) => { const o = new Uint8ClampedArray(src); for (let i = 0; i < o.length; i++) if (i % 4 < 3) o[i] = f(src[i]); return o; };

function degrade(src, w, h, name) {           // mêmes niveaux « sévères » que src/robustness.py
  switch (name) {
    case 'low_light': return mapPixels(src, v => Math.floor(Math.pow(v / 255, 1.7) * .3 * 255));
    case 'overexposure': return mapPixels(src, v => Math.floor(v * 2 + 20));
    case 'gaussian_blur': return gaussianBlur(src, w, h, 3.5);
    case 'gaussian_noise': return mapPixels(src, v => v + 35 * Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random()));
    case 'downscale': { const W = Math.floor(w * .25), H = Math.floor(h * .25); return resize(shrinkArea(src, w, h, W, H), W, H, w, h); }
    default: return src;
  }
}

/* --- modèle ------------------------------------------------------------ */
const pyRound = v => { const f = Math.floor(v), d = v - f; return d === .5 ? f + (f % 2) : Math.round(v); };

async function run(key, model, rgba, w, h, condition) {
  const px = degrade(rgba, w, h, condition), S = model.imgsz;
  const gain = Math.min(S / h, S / w), nw = pyRound(w * gain), nh = pyRound(h * gain);
  const dw = ((S - nw) % 32) / 2, dh = ((S - nh) % 32) / 2;
  const left = Math.round(dw - .1), top = Math.round(dh - .1);
  const W = nw + left + Math.round(dw + .1), H = nh + top + Math.round(dh + .1);
  const small = nw === w && nh === h ? px : resize(px, w, h, nw, nh), n = W * H;
  const x = new Float32Array(3 * n).fill(114 / 255);
  for (let j = 0; j < nh; j++) for (let i = 0; i < nw; i++) {
    const a = (j * nw + i) * 4, o = (j + top) * W + i + left;
    x[o] = small[a] / 255; x[o + n] = small[a + 1] / 255; x[o + 2 * n] = small[a + 2] / 255;
  }
  const s = sessions[key], t = performance.now();
  const res = await s.run({ [s.inputNames[0]]: new ort.Tensor('float32', x, [1, 3, H, W]) });
  last = { model, w, h, gain, left, top, ms: performance.now() - t,
    det: res[s.outputNames[0]], proto: s.outputNames[1] ? res[s.outputNames[1]] : null };
  return px;
}

function decode(conf, iouMax) {
  const { model, w, h, gain, left, top, det, proto } = last;
  const [, , N] = det.dims, d = det.data, nc = model.names.length;
  let c = [];
  for (let i = 0; i < N; i++) {
    let best = 0, cls = 0;
    for (let k = 0; k < nc; k++) { const v = d[(4 + k) * N + i]; if (v > best) { best = v; cls = k; } }
    if (best <= conf) continue;
    const cx = d[i], cy = d[N + i], bw = d[2 * N + i], bh = d[3 * N + i];
    c.push({ i, cls, score: best, r: [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2] });
  }
  c.sort((a, b) => b.score - a.score);
  const area = r => (r[2] - r[0]) * (r[3] - r[1]);
  const iou = (a, b) => {
    const I = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])) * Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
    return I / (area(a) + area(b) - I + 1e-7);
  };
  const keep = [];
  for (const q of c) if (keep.length < 300 && !keep.some(k => k.cls === q.cls && iou(k.r, q.r) > iouMax)) keep.push(q);

  const covered = proto ? new Uint8Array(w * h) : null;
  const out = keep.map(q => {
    const clip = (v, m) => Math.min(m, Math.max(0, v));
    const box = [clip((q.r[0] - left) / gain, w), clip((q.r[1] - top) / gain, h), clip((q.r[2] - left) / gain, w), clip((q.r[3] - top) / gain, h)];
    const r = { name: model.names[q.cls], score: q.score, box };
    if (proto) r.mask = maskOf(q, box, covered);
    return r;
  });
  return { dets: out, covered: covered ? covered.reduce((a, b) => a + b, 0) / (w * h) : null };
}

function maskOf(q, box, covered) {            // coefficients × prototypes, agrandis à la taille de la photo
  const { w, h, det, proto, model } = last;
  const [, P, mh, mw] = proto.dims, N = det.dims[2], nc = model.names.length, d = det.data, p = proto.data;
  const low = new Float32Array(mh * mw);
  for (let k = 0; k < P; k++) {
    const a = d[(4 + nc + k) * N + q.i], o = k * mh * mw;
    for (let i = 0; i < low.length; i++) low[i] += a * p[o + i];
  }
  const g = Math.min(mh / h, mw / w), px = (mw - w * g) / 2, py = (mh - h * g) / 2;
  const L = Math.round(px - .1), T = Math.round(py - .1), R = mw - Math.round(px + .1), B = mh - Math.round(py + .1), cw = R - L, ch = B - T;
  const x0 = Math.ceil(box[0]), y0 = Math.ceil(box[1]), W = Math.max(0, Math.ceil(box[2]) - x0), H = Math.max(0, Math.ceil(box[3]) - y0);
  const data = new Uint8Array(W * H);
  for (let y = 0; y < H; y++) {
    const fy = Math.min(ch - 1, Math.max(0, (y + y0 + .5) * ch / h - .5)), ya = fy | 0, yb = Math.min(ch - 1, ya + 1), b = fy - ya;
    for (let x = 0; x < W; x++) {
      const fx = Math.min(cw - 1, Math.max(0, (x + x0 + .5) * cw / w - .5)), xa = fx | 0, xb = Math.min(cw - 1, xa + 1), a = fx - xa;
      const at = (u, v) => low[(v + T) * mw + u + L];
      if ((at(xa, ya) * (1 - a) + at(xb, ya) * a) * (1 - b) + (at(xa, yb) * (1 - a) + at(xb, yb) * a) * b > 0) {
        data[y * W + x] = 1; covered[(y + y0) * w + x + x0] = 1;
      }
    }
  }
  return { x: x0, y: y0, w: W, h: H, data };
}

let queue = Promise.resolve();
onmessage = ({ data: m }) => {
  queue = queue.then(async () => {
    let image = null;
    if (m.type === 'run') {
      await load(m.key, m.model);
      postMessage({ type: 'running', id: m.id });
      image = await run(m.key, m.model, m.rgba, m.w, m.h, m.condition);
    }
    if (!last) return;
    postMessage({ type: 'result', id: m.id, w: last.w, h: last.h, ms: last.ms, image, ...decode(m.conf, m.iou) });
  }).catch(e => postMessage({ type: 'error', id: m.id, message: String(e && e.message || e) }));
};

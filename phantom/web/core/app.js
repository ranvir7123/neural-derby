// PHANTOM core: camera, on-device models, render loop, UI chrome, mode switching.
import {
  FilesetResolver, ImageSegmenter, GestureRecognizer, ObjectDetector, InteractiveSegmenterLegacy,
} from '../vendor/mediapipe/vision_bundle.mjs';

const W = 1280, H = 720;      // output canvas
const IW = 640, IH = 360;     // model input for hands / detection
const MW = 256, MH = 144;     // segmentation input + mask size
const ACCENT = '#7cf2ff';
const MODE_IDS = ['cloak', 'clones', 'echo', 'particles', 'xray', 'thief'];

const $ = (id) => document.getElementById(id);
function makeCanvas(w, h, opts) {
  const canvas = document.createElement('canvas');
  canvas.width = w; canvas.height = h;
  return { canvas, ctx: canvas.getContext('2d', opts) };
}

// ---------- canvases ----------
const out = $('out');
const octx = out.getContext('2d');
const cam = makeCanvas(W, H);
const work = makeCanvas(IW, IH, { willReadFrequently: false });
const segIn = makeCanvas(MW, MH);
const maskSmall = makeCanvas(MW, MH);
const mask = makeCanvas(W, H);
const person = makeCanvas(W, H);
const plate = makeCanvas(W, H);
const plateTmp = makeCanvas(W, H);
const dil = makeCanvas(MW / 2, MH / 2);
const maskImg = maskSmall.ctx.createImageData(MW, MH);
const maskData = new Float32Array(MW * MH);
const GW = 64, GH = 36;
const seen = new Float32Array(GW * GH);

// ---------- state ----------
const S = {
  video: null, stream: null, cams: [], camIndex: 0,
  models: {}, delegate: {},
  modes: [], active: null, activeIdx: -1,
  t0: performance.now(), last: performance.now(), frameNo: 0, fps: 0,
  ms: { seg: 0, hand: 0, det: 0 },
  hands: [], objects: [], tracks: [], nextTrackId: 1,
  personArea: 0, personBox: null, plateCoverage: 0, plateInit: false,
  gest: [{ pending: 'None', count: 0, fired: 'None' }, { pending: 'None', count: 0, fired: 'None' }],
  pinchState: [false, false], lastModeGesture: 0, lastTs: {},
  showInside: false, errors: new Set(),
};

// ---------- api for effects ----------
let toastTimer = 0;
const api = {
  accent: ACCENT,
  makeCanvas: (w, h) => makeCanvas(w, h),
  toast(text, ms = 1800) {
    const el = $('toast');
    el.textContent = text; el.classList.add('on');
    clearTimeout(toastTimer); toastTimer = setTimeout(() => el.classList.remove('on'), ms);
  },
  flash(color = '#fff') {
    const el = $('flash');
    el.style.transition = 'none'; el.style.background = color; el.style.opacity = '1';
    requestAnimationFrame(() => { el.style.transition = 'opacity .6s ease-out'; el.style.opacity = '0'; });
  },
  capturePlate() {
    plate.ctx.drawImage(cam.canvas, 0, 0);
    seen.fill(1); S.plateCoverage = 1;
  },
  async cutout(x, y) {
    const seg = S.models.interactive;
    if (!seg) return null;
    const snap = makeCanvas(IW, IH);
    snap.ctx.drawImage(cam.canvas, 0, 0, IW, IH);
    let res;
    try {
      res = seg.segment(snap.canvas, { keypoint: { x: x / W, y: y / H } });
    } catch (e) { console.error('cutout failed', e); return null; }
    const cm = res.confidenceMasks && res.confidenceMasks[0];
    if (!cm) { res.close && res.close(); return null; }
    const data = cm.getAsFloat32Array();
    const mw = cm.width, mh = cm.height;
    res.close && res.close();
    const small = makeCanvas(mw, mh);
    const img = small.ctx.createImageData(mw, mh);
    let x0 = mw, y0 = mh, x1 = -1, y1 = -1;
    for (let i = 0; i < mw * mh; i++) {
      const v = data[i];
      const a = v < 0.35 ? 0 : v > 0.65 ? 255 : ((v - 0.35) / 0.3) * 255;
      const p = i * 4;
      img.data[p] = img.data[p + 1] = img.data[p + 2] = 255; img.data[p + 3] = a;
      if (v > 0.5) {
        const px = i % mw, py = (i / mw) | 0;
        if (px < x0) x0 = px; if (px > x1) x1 = px; if (py < y0) y0 = py; if (py > y1) y1 = py;
      }
    }
    if (x1 < 0) return null;
    small.ctx.putImageData(img, 0, 0);
    const c = makeCanvas(W, H);
    c.ctx.drawImage(cam.canvas, 0, 0);
    c.ctx.globalCompositeOperation = 'destination-in';
    c.ctx.drawImage(small.canvas, 0, 0, W, H);
    c.ctx.globalCompositeOperation = 'source-over';
    const sx = W / mw, sy = H / mh;
    return { canvas: c.canvas, box: { x: x0 * sx, y: y0 * sy, w: (x1 - x0 + 1) * sx, h: (y1 - y0 + 1) * sy } };
  },
};

// ---------- loading ----------
const MODELS = [
  { key: 'seg', label: 'Person segmenter', file: 'selfie_segmenter.tflite' },
  { key: 'hands', label: 'Gesture recognizer', file: 'gesture_recognizer.task' },
  { key: 'det', label: 'Object detector', file: new URLSearchParams(location.search).get('det') === 'int8' ? 'efficientdet_lite0.tflite' : 'efficientdet_lite0_f32.tflite' },
  { key: 'interactive', label: 'Magic-touch segmenter', file: 'magic_touch.tflite' },
];

function loadRow(label) {
  const row = document.createElement('div');
  row.className = 'ld';
  row.innerHTML = `<span>${label}</span><span class="st">0%</span><div class="bar"><i></i></div>`;
  $('load-list').appendChild(row);
  return {
    set(p, text) { row.querySelector('i').style.width = `${Math.round(p * 100)}%`; row.querySelector('.st').textContent = text ?? `${Math.round(p * 100)}%`; },
    done(text) { row.classList.add('done'); this.set(1, text); },
    fail(text) { row.classList.add('err'); row.querySelector('.st').textContent = text; },
  };
}

async function fetchBytes(url, onProgress) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: ${res.status}`);
  const total = +res.headers.get('content-length') || 0;
  const reader = res.body.getReader();
  const chunks = []; let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value); got += value.length;
    if (total) onProgress(got / total);
  }
  const buf = new Uint8Array(got); let o = 0;
  for (const c of chunks) { buf.set(c, o); o += c.length; }
  return buf;
}

async function create(Task, buf, opts, order = ['GPU', 'CPU']) {
  const forced = new URLSearchParams(location.search).get(`${Task.name}`);
  if (forced) order = [forced, ...order.filter((d) => d !== forced)];
  for (const delegate of order) {
    try {
      const m = await Task.createFromOptions(S.fileset, { baseOptions: { modelAssetBuffer: buf, delegate }, ...opts });
      return { m, delegate };
    } catch (e) { console.warn(Task.name, delegate, 'failed', e); }
  }
  throw new Error('no delegate worked');
}

async function loadModels() {
  const rt = loadRow('Vision runtime (WebAssembly)');
  S.fileset = await FilesetResolver.forVisionTasks(new URL('../vendor/mediapipe/wasm', import.meta.url).href);
  rt.done('ready');
  for (const spec of MODELS) {
    const row = loadRow(spec.label);
    try {
      const buf = await fetchBytes(`models/${spec.file}`, (p) => row.set(p * 0.9));
      row.set(0.92, 'compiling');
      let r;
      if (spec.key === 'seg') r = await create(ImageSegmenter, buf, { runningMode: 'VIDEO', outputCategoryMask: false, outputConfidenceMasks: true });
      if (spec.key === 'hands') r = await create(GestureRecognizer, buf, { runningMode: 'VIDEO', numHands: 2, minHandDetectionConfidence: 0.5, minHandPresenceConfidence: 0.5, minTrackingConfidence: 0.5 });
      if (spec.key === 'det') r = await create(ObjectDetector, buf, { runningMode: 'VIDEO', scoreThreshold: 0.38, maxResults: 10 });
      if (spec.key === 'interactive') r = await create(InteractiveSegmenterLegacy, buf, { outputCategoryMask: false, outputConfidenceMasks: true });
      S.models[spec.key] = r.m; S.delegate[spec.key] = r.delegate;
      row.done(r.delegate);
    } catch (e) {
      console.error(spec.label, e); row.fail('failed');
    }
  }
}

async function loadModes() {
  for (const id of MODE_IDS) {
    try {
      const mod = await import(`../effects/${id}.js`);
      if (mod.default && mod.default.render) S.modes.push(mod.default);
    } catch (e) { console.warn('effect missing/broken:', id, e); }
  }
  const dock = $('dock');
  dock.innerHTML = '';
  S.modes.forEach((m, i) => {
    const b = document.createElement('button');
    b.innerHTML = `<kbd>${i + 1}</kbd>${m.name}`;
    b.onclick = () => setMode(i);
    dock.appendChild(b);
  });
}

// ---------- camera ----------
async function startCamera(deviceId) {
  if (S.stream) S.stream.getTracks().forEach((t) => t.stop());
  const video = S.video || document.createElement('video');
  video.muted = true; video.playsInline = true;
  const testSrc = new URLSearchParams(location.search).get('src');
  if (testSrc) { // rehearsal / testing: play a video file instead of the webcam
    video.src = testSrc; video.loop = true;
    await video.play(); S.video = video; return;
  }
  const constraints = { video: { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } }, audio: false };
  if (deviceId) constraints.video.deviceId = { exact: deviceId };
  S.stream = await navigator.mediaDevices.getUserMedia(constraints);
  video.srcObject = S.stream;
  await video.play();
  S.video = video;
  const label = S.stream.getVideoTracks()[0].label || '';
  if (!S.cams.length) {
    S.cams = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === 'videoinput');
    // Avoid the infrared (Windows Hello) camera if it was picked by default.
    if (/\bIR\b/i.test(label)) {
      const rgb = S.cams.find((d) => !/\bIR\b/i.test(d.label));
      if (rgb) return startCamera(rgb.deviceId);
    }
  }
  S.camIndex = Math.max(0, S.cams.findIndex((d) => d.label === label));
}

function drawCam() {
  const v = S.video;
  const vw = v.videoWidth, vh = v.videoHeight;
  if (!vw) return false;
  // cover-crop to 16:9 and mirror
  let sw = vw, sh = vw * 9 / 16;
  if (sh > vh) { sh = vh; sw = vh * 16 / 9; }
  const sx = (vw - sw) / 2, sy = (vh - sh) / 2;
  const c = cam.ctx;
  c.save(); c.translate(W, 0); c.scale(-1, 1);
  c.drawImage(v, sx, sy, sw, sh, 0, 0, W, H);
  c.restore();
  return true;
}

// ---------- per-frame perception ----------
function ts(key, now) {
  const prev = S.lastTs[key] || 0;
  const t = now <= prev ? prev + 1 : now;
  S.lastTs[key] = t;
  return t;
}
const ema = (a, b, k = 0.15) => a + (b - a) * k;

function runSegmentation(now) {
  const m = S.models.seg;
  if (!m) return;
  segIn.ctx.drawImage(cam.canvas, 0, 0, MW, MH);
  const t0 = performance.now();
  const res = m.segmentForVideo(segIn.canvas, ts('seg', now));
  const cm = res.confidenceMasks && res.confidenceMasks[0];
  if (cm) {
    const d = cm.getAsFloat32Array();
    const n = Math.min(d.length, maskData.length);
    let area = 0, x0 = MW, y0 = MH, x1 = -1, y1 = -1;
    const px = maskImg.data;
    for (let i = 0; i < n; i++) {
      const v = maskData[i] * 0.35 + d[i] * 0.65;
      maskData[i] = v;
      const a = v < 0.3 ? 0 : v > 0.7 ? 255 : ((v - 0.3) / 0.4) * 255;
      const p = i * 4;
      px[p] = px[p + 1] = px[p + 2] = 255; px[p + 3] = a;
      if (v > 0.5) {
        area++;
        const x = i % MW, y = (i / MW) | 0;
        if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
      }
    }
    S.personArea = area / (MW * MH);
    S.personBox = x1 >= 0 && S.personArea > 0.005
      ? { x: x0 * W / MW, y: y0 * H / MH, w: (x1 - x0 + 1) * W / MW, h: (y1 - y0 + 1) * H / MH } : null;
  }
  res.close && res.close();
  S.ms.seg = ema(S.ms.seg, performance.now() - t0);

  maskSmall.ctx.putImageData(maskImg, 0, 0);
  mask.ctx.clearRect(0, 0, W, H);
  mask.ctx.imageSmoothingQuality = 'high';
  mask.ctx.drawImage(maskSmall.canvas, 0, 0, W, H);

  const p = person.ctx;
  p.globalCompositeOperation = 'source-over';
  p.clearRect(0, 0, W, H);
  p.drawImage(cam.canvas, 0, 0);
  p.globalCompositeOperation = 'destination-in';
  p.drawImage(mask.canvas, 0, 0);
  p.globalCompositeOperation = 'source-over';
}

function updatePlate() {
  if (!S.plateInit) { plate.ctx.drawImage(cam.canvas, 0, 0); S.plateInit = true; }
  if (S.frameNo % 2) return;
  // dilate the person mask so we never learn the person's edges into the background
  const d = dil.ctx;
  d.clearRect(0, 0, dil.canvas.width, dil.canvas.height);
  d.filter = 'blur(3px)';
  for (let i = 0; i < 4; i++) d.drawImage(maskSmall.canvas, 0, 0, dil.canvas.width, dil.canvas.height);
  d.filter = 'none';
  const t = plateTmp.ctx;
  t.globalCompositeOperation = 'source-over';
  t.clearRect(0, 0, W, H);
  t.drawImage(cam.canvas, 0, 0);
  t.globalCompositeOperation = 'destination-out';
  t.drawImage(dil.canvas, 0, 0, W, H);
  t.globalCompositeOperation = 'source-over';
  plate.ctx.globalAlpha = S.personArea < 0.01 ? 0.35 : 0.12;
  plate.ctx.drawImage(plateTmp.canvas, 0, 0);
  plate.ctx.globalAlpha = 1;
  // coverage: grid cells that have been seen without a person
  let covered = 0;
  const cx = MW / GW, cy = MH / GH;
  for (let gy = 0; gy < GH; gy++) {
    for (let gx = 0; gx < GW; gx++) {
      let mx = 0;
      for (let yy = 0; yy < cy; yy++) {
        const row = ((gy * cy + yy) | 0) * MW;
        for (let xx = 0; xx < cx; xx++) { const v = maskData[row + ((gx * cx + xx) | 0)]; if (v > mx) mx = v; }
      }
      const k = gy * GW + gx;
      if (mx < 0.15) seen[k] = Math.min(1, seen[k] + 0.12);
      if (seen[k] > 0.9) covered++;
    }
  }
  S.plateCoverage = covered / (GW * GH);
}

function runHands(now, needed) {
  const m = S.models.hands;
  if (!m) return;
  if (!needed && S.frameNo % 3) return;
  const t0 = performance.now();
  const r = m.recognizeForVideo(work.canvas, ts('hands', now));
  S.ms.hand = ema(S.ms.hand, performance.now() - t0);
  const hands = [];
  (r.landmarks || []).forEach((lm, i) => {
    const pts = lm.map((p) => ({ x: p.x * W, y: p.y * H, z: p.z }));
    const g = (r.gestures && r.gestures[i] && r.gestures[i][0]) || { categoryName: 'None', score: 0 };
    const hd = (r.handedness && r.handedness[i] && r.handedness[i][0]) || { categoryName: '' };
    const size = Math.hypot(pts[0].x - pts[9].x, pts[0].y - pts[9].y) || 1;
    const pd = Math.hypot(pts[4].x - pts[8].x, pts[4].y - pts[8].y) / size;
    const was = S.pinchState[i] || false;
    const pinch = was ? pd < 0.45 : pd < 0.28;
    S.pinchState[i] = pinch;
    hands.push({
      pts, gesture: g.categoryName || 'None', gscore: g.score || 0, handed: hd.categoryName,
      pinch, pinchX: (pts[4].x + pts[8].x) / 2, pinchY: (pts[4].y + pts[8].y) / 2,
      palmX: (pts[0].x + pts[9].x) / 2, palmY: (pts[0].y + pts[9].y) / 2,
    });
  });
  for (let i = hands.length; i < 2; i++) S.pinchState[i] = false;
  S.hands = hands;
}

function iou(a, b) {
  const x0 = Math.max(a.x, b.x), y0 = Math.max(a.y, b.y);
  const x1 = Math.min(a.x + a.w, b.x + b.w), y1 = Math.min(a.y + a.h, b.y + b.h);
  const i = Math.max(0, x1 - x0) * Math.max(0, y1 - y0);
  return i / (a.w * a.h + b.w * b.h - i || 1);
}

function runDetection(now, needed) {
  const m = S.models.det;
  if (!m || !needed) { S.objects = []; S.tracks = []; return; }
  if (S.frameNo % 3) return; // keep previous result between runs (boxes are smoothed by the effects)
  const t0 = performance.now();
  const r = m.detectForVideo(work.canvas, ts('det', now));
  S.ms.det = ema(S.ms.det, performance.now() - t0);
  const sx = W / IW, sy = H / IH;
  const dets = (r.detections || []).map((d) => {
    const b = d.boundingBox; const c = d.categories[0];
    return { label: c.categoryName, score: c.score, x: b.originX * sx, y: b.originY * sy, w: b.width * sx, h: b.height * sy };
  });
  // simple IoU tracker for stable ids
  const used = new Set();
  for (const d of dets) {
    let best = null, bv = 0.2;
    for (const tr of S.tracks) {
      if (used.has(tr) || tr.label !== d.label) continue;
      const v = iou(tr, d); if (v > bv) { bv = v; best = tr; }
    }
    if (best) { used.add(best); d.id = best.id; } else d.id = S.nextTrackId++;
  }
  S.tracks = dets.map((d) => ({ ...d }));
  S.objects = dets;
}

// ---------- gestures → events ----------
function dispatchGestures(f) {
  S.hands.forEach((h, i) => {
    const g = S.gest[i];
    if (h.gesture === g.pending) g.count++; else { g.pending = h.gesture; g.count = 1; }
    if (g.count === 3 && g.pending !== g.fired) {
      g.fired = g.pending;
      if (g.fired === 'None') return;
      if (g.fired === 'ILoveYou') {
        if (f.t - S.lastModeGesture > 1.5) { S.lastModeGesture = f.t; setMode((S.activeIdx + 1) % S.modes.length); }
        return;
      }
      safe('gesture', () => S.active.gesture && S.active.gesture(g.fired, h, f));
    }
  });
  for (let i = S.hands.length; i < 2; i++) { S.gest[i].pending = 'None'; S.gest[i].fired = 'None'; S.gest[i].count = 0; }
}

function safe(what, fn) {
  try { fn(); } catch (e) {
    const key = `${S.active && S.active.id}:${what}:${e.message}`;
    if (!S.errors.has(key)) { S.errors.add(key); console.error(key, e); }
    return e;
  }
  return null;
}

// ---------- modes ----------
let titleTimer = 0;
function setMode(i) {
  if (!S.modes.length) return;
  i = ((i % S.modes.length) + S.modes.length) % S.modes.length;
  if (S.active) safe('exit', () => S.active.exit && S.active.exit());
  S.activeIdx = i; S.active = S.modes[i];
  safe('enter', () => S.active.enter && S.active.enter(api));
  [...$('dock').children].forEach((b, k) => b.classList.toggle('on', k === i));
  const m = S.active;
  $('tc-concept').textContent = m.concept || '';
  $('tc-name').textContent = m.name;
  $('tc-tag').textContent = m.tagline || '';
  const tc = $('title-card');
  tc.classList.remove('on'); void tc.offsetWidth; tc.classList.add('on');
  clearTimeout(titleTimer); titleTimer = setTimeout(() => tc.classList.remove('on'), 2400);
  $('concept-chip').innerHTML = `<b>Concept</b>${m.concept || ''}`;
  $('legend').innerHTML = (m.controls || []).map((c) => {
    const k = c.gesture ? GESTURE_ICON[c.gesture] || c.gesture : c.key;
    return `<div>${c.label}<span>${k}</span></div>`;
  }).join('') + `<div>Next mode<span>🤟 / →</span></div>`;
}
const GESTURE_ICON = {
  Open_Palm: '✋ palm', Closed_Fist: '✊ fist', Victory: '✌ peace', Thumb_Up: '👍 thumb',
  Pointing_Up: '☝ point', ILoveYou: '🤟', pinch: '🤏 pinch', Thumb_Down: '👎',
};

// ---------- "what the AI sees" view ----------
const taps = {
  cam: $('tap-cam').getContext('2d'), mask: $('tap-mask').getContext('2d'),
  hand: $('tap-hand').getContext('2d'), det: $('tap-det').getContext('2d'),
};
const BONES = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];
function drawTaps() {
  const tw = 160, th = 90, k = tw / W;
  taps.cam.drawImage(work.canvas, 0, 0, tw, th);
  const m = taps.mask;
  m.fillStyle = '#000'; m.fillRect(0, 0, tw, th);
  m.drawImage(maskSmall.canvas, 0, 0, tw, th);
  m.globalCompositeOperation = 'source-atop'; m.fillStyle = ACCENT; m.fillRect(0, 0, tw, th);
  m.globalCompositeOperation = 'source-over';
  const h = taps.hand;
  h.fillStyle = '#000'; h.fillRect(0, 0, tw, th);
  h.strokeStyle = ACCENT; h.lineWidth = 1; h.fillStyle = '#fff';
  for (const hand of S.hands) {
    h.beginPath();
    for (const [a, b] of BONES) { h.moveTo(hand.pts[a].x * k, hand.pts[a].y * k); h.lineTo(hand.pts[b].x * k, hand.pts[b].y * k); }
    h.stroke();
    for (const p of hand.pts) h.fillRect(p.x * k - 1, p.y * k - 1, 2, 2);
    h.font = '9px Consolas'; h.fillText(hand.gesture, hand.pts[0].x * k + 4, hand.pts[0].y * k + 10);
  }
  const d = taps.det;
  d.filter = 'grayscale(1) brightness(.5)'; d.drawImage(work.canvas, 0, 0, tw, th); d.filter = 'none';
  d.strokeStyle = ACCENT; d.fillStyle = ACCENT; d.font = '8px Consolas';
  for (const o of S.objects) { d.strokeRect(o.x * k, o.y * k, o.w * k, o.h * k); d.fillText(o.label, o.x * k + 2, o.y * k + 8); }
  if (!S.objects.length) { d.fillStyle = 'rgba(255,255,255,.4)'; d.fillText(S.active && S.active.needs && S.active.needs.objects ? 'no objects' : 'off in this mode', 6, 84); }
}

// ---------- main loop ----------
function loop(now) {
  requestAnimationFrame(loop);
  if (!S.video || S.video.readyState < 2 || !S.active) return;
  if (!drawCam()) return;
  S.frameNo++;
  const dt = Math.min(0.1, (now - S.last) / 1000); S.last = now;
  S.fps = ema(S.fps || 30, dt > 0 ? 1 / dt : 30, 0.08);
  work.ctx.drawImage(cam.canvas, 0, 0, IW, IH);
  const needs = S.active.needs || {};
  runSegmentation(now);
  updatePlate();
  runHands(now, needs.hands !== false);
  runDetection(now, !!needs.objects);

  const f = {
    t: (now - S.t0) / 1000, dt, W, H, ctx: octx,
    cam: cam.canvas, person: person.canvas, mask: mask.canvas, maskData, mw: MW, mh: MH,
    plate: plate.canvas, plateCoverage: S.plateCoverage, personArea: S.personArea, personBox: S.personBox,
    objects: S.objects, hands: S.hands, fps: S.fps,
  };
  dispatchGestures(f);
  octx.save();
  const err = safe('render', () => S.active.render(f));
  octx.restore();
  if (err) { octx.globalAlpha = 1; octx.globalCompositeOperation = 'source-over'; octx.filter = 'none'; octx.drawImage(cam.canvas, 0, 0); }
  S.lastFrame = f;

  if (S.frameNo % 10 === 0) {
    $('lab-fps').textContent = S.fps.toFixed(0);
    $('lab-seg').textContent = `${S.ms.seg.toFixed(1)} ms`;
    $('lab-hand').textContent = S.hands.length || needs.hands !== false ? `${S.ms.hand.toFixed(1)} ms` : 'idle';
    $('lab-det').textContent = needs.objects ? `${S.ms.det.toFixed(1)} ms` : 'idle';
    $('lab-dev').textContent = `${[...new Set(Object.values(S.delegate))].join(' + ') || '–'} · this laptop`;
  }
  if (S.showInside && S.frameNo % 2 === 0) drawTaps();
}

// ---------- input ----------
function canvasPoint(e) {
  const r = out.getBoundingClientRect();
  return { x: (e.clientX - r.left) / r.width * W, y: (e.clientY - r.top) / r.height * H };
}
let dragging = false;
out.addEventListener('pointerdown', (e) => { dragging = true; const p = canvasPoint(e); S.active && safe('pointer', () => S.active.pointer && S.active.pointer('down', p.x, p.y, S.lastFrame)); });
window.addEventListener('pointermove', (e) => { if (!dragging) return; const p = canvasPoint(e); S.active && safe('pointer', () => S.active.pointer && S.active.pointer('move', p.x, p.y, S.lastFrame)); });
window.addEventListener('pointerup', (e) => { if (!dragging) return; dragging = false; const p = canvasPoint(e); S.active && safe('pointer', () => S.active.pointer && S.active.pointer('up', p.x, p.y, S.lastFrame)); });

window.addEventListener('keydown', async (e) => {
  if (!S.active) return;
  const c = e.code;
  if (/^Digit[1-9]$/.test(c)) { const n = +c.slice(5) - 1; if (n < S.modes.length) setMode(n); return; }
  if (c === 'ArrowRight') return setMode(S.activeIdx + 1);
  if (c === 'ArrowLeft') return setMode(S.activeIdx - 1);
  if (c === 'KeyH') return document.body.classList.toggle('hide-ui');
  if (c === 'KeyI') { S.showInside = !S.showInside; document.body.classList.toggle('show-inside', S.showInside); return; }
  if (c === 'KeyF') { if (!document.fullscreenElement) document.documentElement.requestFullscreen(); else document.exitFullscreen(); return; }
  if (c === 'KeyV' && S.cams.length > 1) {
    S.camIndex = (S.camIndex + 1) % S.cams.length;
    await startCamera(S.cams[S.camIndex].deviceId); api.toast(S.cams[S.camIndex].label || 'Camera'); return;
  }
  if (c === 'Space') e.preventDefault();
  safe('key', () => S.active.key && S.active.key(c, S.lastFrame));
});

// ---------- boot ----------
(async function boot() {
  const btn = $('start');
  try {
    await Promise.all([loadModels(), loadModes()]);
    btn.disabled = false; btn.textContent = 'Enter the mirror';
  } catch (e) {
    console.error(e); btn.textContent = 'Load failed — see console';
  }
  btn.onclick = async () => {
    btn.disabled = true; btn.textContent = 'Opening camera…';
    try {
      await startCamera();
      setMode(0);
      $('splash').classList.add('gone');
      requestAnimationFrame(loop);
    } catch (e) {
      console.error(e); btn.disabled = false; btn.textContent = 'Camera blocked — click to retry';
    }
  };
})();

window.PHANTOM = { S, api }; // for debugging in the console

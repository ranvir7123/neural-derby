// Drishti: an on-device vision assistant for blind and low-vision people.
// Detection (EfficientDet-Lite2) names objects and estimates where and how far they are.
// Segmentation (DeepLab v3) labels every pixel to check the walking path.
// A low-light correction step brightens dark frames before both models see them.
import { FilesetResolver, ObjectDetector, ImageSegmenter } from './vendor/mediapipe/vision_bundle.mjs';

const W = 1280, H = 720;   // view canvas
const IW = 640, IH = 360;  // detector input: sharp enough that a phone or bottle across a table is still several pixels wide
const SW = 320, SH = 180;  // segmenter input
const FOCAL = 277 * IW / 320; // pixels, in detector-input space, for a ~60 degree horizontal field of view
const q = new URLSearchParams(location.search);
const msParam = (k, d) => { const v = Number(q.get(k)); return Number.isFinite(v) && v >= 50 && v <= 2000 ? v : d; };
const DET_EVERY = msParam('det_ms', 140), SEG_EVERY = msParam('seg_ms', 260); // milliseconds between model runs
const $ = (id) => document.getElementById(id);

function makeCanvas(w, h, read = false) {
  const c = document.createElement('canvas'); c.width = w; c.height = h;
  return { c, x: c.getContext('2d', { willReadFrequently: read }) };
}

// ---------- vocabulary ----------
const NAME = { 'cell phone': 'phone', 'dining table': 'table', diningtable: 'table', 'potted plant': 'plant', pottedplant: 'plant', tv: 'screen', tvmonitor: 'screen', couch: 'sofa', motorbike: 'motorbike', aeroplane: 'aeroplane' };
const nameOf = (l) => NAME[l] || l;
// typical real [height, width] in metres, used to turn box size into distance
const SIZE = {
  person: [1.7, 0.5], chair: [0.9, 0.5], bottle: [0.25, 0.08], cup: [0.1, 0.08], laptop: [0.25, 0.33], tv: [0.6, 1.0],
  'cell phone': [0.15, 0.075], book: [0.22, 0.16], backpack: [0.45, 0.32], 'dining table': [0.75, 1.2], couch: [0.85, 1.8],
  'potted plant': [0.5, 0.4], bicycle: [1.0, 1.7], car: [1.5, 1.8], dog: [0.5, 0.7], cat: [0.3, 0.45], bench: [0.8, 1.4],
  suitcase: [0.6, 0.4], umbrella: [0.9, 0.9], handbag: [0.3, 0.35], keyboard: [0.03, 0.45], mouse: [0.04, 0.06],
  remote: [0.18, 0.05], clock: [0.3, 0.3], vase: [0.3, 0.15], bowl: [0.08, 0.16], 'wine glass': [0.2, 0.08], bed: [0.6, 1.6],
  toilet: [0.75, 0.4], sink: [0.2, 0.5], refrigerator: [1.7, 0.7], microwave: [0.3, 0.5], motorcycle: [1.1, 1.0],
  bus: [3, 2.5], truck: [3, 2.5], 'traffic light': [0.9, 0.35], 'stop sign': [0.75, 0.75], 'fire hydrant': [0.8, 0.3],
};
const TARGETS = ['bottle', 'cup', 'cell phone', 'chair', 'person', 'book', 'laptop', 'backpack'];

const plural = (n) => n === 'person' ? 'people' : /(s|sh|ch|x)$/.test(n) ? n + 'es' : n + 's';
const article = (n) => /^[aeiou]/.test(n) ? 'an' : 'a';
const listJoin = (a) => a.length < 2 ? a.join('') : a.slice(0, -1).join(', ') + ' and ' + a[a.length - 1];
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const ema = (a, b, k) => a == null ? b : a + (b - a) * k;

function clockOf(t) {
  const f = (t.box.x + t.box.w / 2) / IW;
  return f < 0.2 ? 10 : f < 0.4 ? 11 : f < 0.6 ? 12 : f < 0.8 ? 1 : 2;
}
const DIR = { 10: 'on your left, at 10 o\'clock', 11: 'slightly left, at 11 o\'clock', 12: 'straight ahead', 1: 'slightly right, at 1 o\'clock', 2: 'on your right, at 2 o\'clock' };
function distWords(d) {
  if (d == null) return '';
  if (d < 0.8) return 'within reach';
  if (d > 8) return 'far away';
  const r = Math.round(d * 2) / 2;
  return `about ${r} ${r === 1 ? 'metre' : 'metres'}`;
}
// same rounding as the spoken distance, so the label and the voice never disagree
const distShort = (d) => d == null ? '' : d < 0.8 ? 'in reach' : d > 8 ? 'far' : `${Math.round(d * 2) / 2} m`;

// ---------- state ----------
const S = {
  mode: 'explore', target: 'bottle', voiceOn: true, boostWanted: true, dark: false,
  boost: false, gain: 1, lift: 0, lum: { mean: 128, p5: 0, p95: 255 },
  tracks: [], tid: 0, frameNo: 0, fps: null, lastT: 0,
  detMs: null, segMs: null, delegate: {}, errors: [],
  lastSay: 0, recent: new Map(), blocked: false, pathB: 0, pathC: 0, blockName: '', pathFrac: 0, segReady: false,
  findLastSay: 0, findLost: 0, findSeen: false, lastBeep: 0,
  cmpRaw: null, cmpFix: null, ts: {},
  walk: false, aiView: false, int8: false, detMsBy: {}, modelBytes: {}, segShare: [],
};
window.DRISHTI = S;

const view = { c: $('view'), x: $('view').getContext('2d') };
const rawBig = makeCanvas(W, H);       // camera as captured (or simulated dark)
const inp = makeCanvas(IW, IH);        // what the detector sees (after correction)
const rawSmall = makeCanvas(IW, IH);   // uncorrected copy, for the raw-vs-boosted comparison
const half = makeCanvas(W / 2, H / 2);  // halving in two steps averages away some sensor grain
const segIn = makeCanvas(SW, SH);
const segOv = makeCanvas(SW, SH);      // path overlay, drawn over the view
const sample = makeCanvas(160, 90, true);
const map = { c: $('s-map'), x: $('s-map').getContext('2d') };
const mapSrc = makeCanvas(SW, SH);
const thumbRaw = $('l-raw').getContext('2d'), thumbFix = $('l-fix').getContext('2d');

// sensor-like noise for the simulated dark room
const noise = [0, 1, 2].map(() => {
  const n = makeCanvas(IW, IH); const img = n.x.createImageData(IW, IH);
  for (let i = 0; i < img.data.length; i += 4) { const v = Math.random() ** 2 * 60; img.data[i] = v; img.data[i + 1] = v * 0.95; img.data[i + 2] = v * 1.1; img.data[i + 3] = 255; }
  n.x.putImageData(img, 0, 0); return n.c;
});

function ts(key) {
  const now = Math.floor(performance.now());
  const t = Math.max(now, (S.ts[key] || 0) + 1); S.ts[key] = t; return t;
}

// AI view colours for the 21 DeepLab classes: one hue per kind, people in blue so they stand out from the yellow boxes
const CLASS_RGB = {
  person: [86, 168, 255], chair: [120, 200, 120], sofa: [176, 140, 220], couch: [176, 140, 220], 'dining table': [232, 150, 90], diningtable: [232, 150, 90],
  'potted plant': [70, 170, 110], pottedplant: [70, 170, 110], tv: [230, 110, 150], tvmonitor: [230, 110, 150], bottle: [240, 96, 80],
  cat: [214, 160, 200], dog: [200, 150, 110], bird: [150, 210, 200], horse: [180, 130, 90], sheep: [220, 220, 200], cow: [160, 120, 100],
  bicycle: [250, 190, 90], motorbike: [250, 160, 60], car: [120, 220, 230], bus: [255, 140, 100], train: [150, 150, 230], boat: [90, 140, 220], aeroplane: [170, 190, 255],
};
function classColours(labels) {
  return labels.map((l, i) => CLASS_RGB[l] || [100 + (i * 53) % 140, 100 + (i * 97) % 140, 100 + (i * 31) % 140]);
}
const rgbCss = (c) => `rgb(${c[0]},${c[1]},${c[2]})`;

// ---------- model loading ----------
const loadList = $('load');
// one row per model on the start screen: a title, and a detail line that shows progress, then where it runs
function loadRow(label) {
  const li = document.createElement('li'); li.className = 'wait';
  const t = document.createElement('span'), d = document.createElement('small');
  t.textContent = label; d.textContent = 'Waiting'; li.append(t, d); loadList.append(li);
  return {
    set: (p) => { d.textContent = `Downloading, ${Math.round(p * 100)}%`; },
    ok: (extra) => { li.className = 'ok'; d.textContent = extra || 'Ready'; },
    bad: (msg) => { li.className = 'bad'; d.textContent = msg; },
  };
}
const where = (key) => (S.delegate[key] === 'GPU' ? 'graphics chip' : 'processor');
const mb = (n) => `${(n / 1e6).toFixed(1)} MB`;
async function fetchBytes(url, onP) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`could not download (${res.status})`);
  const total = +res.headers.get('content-length') || 0;
  const reader = res.body.getReader(); const chunks = []; let got = 0;
  for (;;) {
    const { done, value } = await reader.read(); if (done) break;
    chunks.push(value); got += value.length; if (total) onP(got / total);
  }
  const out = new Uint8Array(got); let o = 0; for (const c of chunks) { out.set(c, o); o += c.length; }
  return out;
}
async function create(key, Task, buf, opts, defaultOrder = ['GPU', 'CPU']) {
  let order = defaultOrder;
  const forced = q.get(key); if (forced) order = [forced, ...order.filter((d) => d !== forced)];
  let last;
  for (const delegate of order) {
    try {
      const m = await Task.createFromOptions(S.fileset, { baseOptions: { modelAssetBuffer: buf, delegate }, ...opts });
      S.delegate[key] = delegate; return m;
    } catch (e) { last = e; console.warn(key, delegate, e); }
  }
  throw last;
}
async function loadModels() {
  const go = $('go');
  try {
    S.fileset = await FilesetResolver.forVisionTasks(new URL('./vendor/mediapipe/wasm', import.meta.url).href);
    const detOpts = { runningMode: 'VIDEO', scoreThreshold: MIN_SCORE, maxResults: 12 };
    const r1 = loadRow('Object detector, EfficientDet-Lite2');
    const r2 = loadRow('Scene segmenter, DeepLab v3');
    const r3 = loadRow('Object detector, 8-bit version');
    const r4 = loadRow('Recorded voice');
    const b1 = await fetchBytes('models/efficientdet_lite2_f16.tflite', r1.set);
    S.modelBytes.det = b1.length;
    S.det32 = await create('det', ObjectDetector, b1, detOpts);
    r1.ok(`${mb(b1.length)}, runs on the ${where('det')}`);
    const b2 = await fetchBytes('models/deeplab_v3.tflite', r2.set);
    S.seg = await create('seg', ImageSegmenter, b2, { runningMode: 'VIDEO', outputCategoryMask: true, outputConfidenceMasks: false });
    S.segLabels = S.seg.getLabels();
    r2.ok(`${mb(b2.length)}, runs on the ${where('seg')}`);
    S.segColour = classColours(S.segLabels);
    // the same detector stored as 8-bit integers: a third of the size. On the processor it stalled the page
    // (about 1 frame a second in our tests), so it runs on the graphics chip like the full model.
    try {
      const b3 = await fetchBytes('models/efficientdet_lite0_int8.tflite', r3.set);
      S.modelBytes.det8 = b3.length;
      S.det8 = await create('det8', ObjectDetector, b3, detOpts);
      r3.ok(`${mb(b3.length)}, runs on the ${where('det8')}`);
    } catch (e) { S.errors.push(String(e)); r3.bad('Not available, the full model is used'); $('t-int8').disabled = true; }
    const n = await loadClips(r4.set);
    if (n) r4.ok(`${n} phrases, played from this laptop`); else r4.bad('Not found, the built-in voice is used');
    go.disabled = false; go.textContent = 'Start camera and voice';
  } catch (e) {
    S.errors.push(String(e)); console.error(e);
    loadRow('Models').bad(`${e.message || e}. Reload the page to try again.`);
    go.textContent = 'Could not load the models';
  }
}

// ---------- camera ----------
async function startCamera(deviceId) {
  const video = S.video || document.createElement('video');
  video.muted = true; video.playsInline = true;
  // test mode plays a video file from this site's own test/ folder instead of the camera
  const testSrc = /^test\/[\w.-]+\.(mp4|webm)$/.test(q.get('src') || '') ? q.get('src') : null;
  if (testSrc) { video.src = testSrc; video.loop = true; await video.play(); S.video = video; S.camLabel = 'test video'; return; }
  if (S.stream) S.stream.getTracks().forEach((t) => t.stop());
  S.stream = await navigator.mediaDevices.getUserMedia({
    video: { width: { ideal: 1280 }, height: { ideal: 720 }, ...(deviceId ? { deviceId: { exact: deviceId } } : {}) }, audio: false,
  });
  const label = S.stream.getVideoTracks()[0]?.label || '';
  if (/\bIR\b/i.test(label)) { // infrared cameras give a grey image the models cannot use
    const cams = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === 'videoinput');
    const rgb = cams.find((d) => !/\bIR\b/i.test(d.label));
    if (rgb && rgb.deviceId !== deviceId) return startCamera(rgb.deviceId);
  }
  video.srcObject = S.stream; await video.play(); S.video = video; S.camLabel = label;
}

// ---------- audio ----------
function tone(freq, pan = 0, dur = 0.08, type = 'sine', vol = 0.22, when = 0) {
  const ac = S.ac; if (!ac) return;
  const t0 = ac.currentTime + when;
  const o = ac.createOscillator(), g = ac.createGain(), p = ac.createStereoPanner();
  o.type = type; o.frequency.value = freq; p.pan.value = clamp(pan, -1, 1);
  g.gain.setValueAtTime(0.0001, t0); g.gain.exponentialRampToValueAtTime(vol, t0 + 0.012); g.gain.exponentialRampToValueAtTime(0.0001, t0 + dur);
  o.connect(g).connect(p).connect(ac.destination); o.start(t0); o.stop(t0 + dur + 0.03);
}
const earconStop = () => { tone(392, 0, 0.16, 'triangle', 0.32); tone(262, 0, 0.22, 'triangle', 0.32, 0.17); };
const earconFound = () => { tone(660, 0, 0.12, 'sine', 0.22); tone(990, 0, 0.2, 'sine', 0.22, 0.12); };

function pickVoice() {
  const vs = speechSynthesis.getVoices();
  S.voice = vs.find((v) => v.lang === 'en-IN' && v.localService) || vs.find((v) => /^en/.test(v.lang) && v.localService) || vs.find((v) => /^en/.test(v.lang)) || null;
}
if ('speechSynthesis' in window) { pickVoice(); speechSynthesis.addEventListener('voiceschanged', pickVoice); }

// Recorded voice: phrase pieces recorded once with ElevenLabs and shipped in audio/, so speech works offline.
// A sentence is spoken with the recording only if every part of it is a recorded piece
// ("Person" + "straight ahead" + "about 2 metres"); otherwise the built-in voice says the whole sentence.
const CLIP_GAP = 0.05; // seconds of silence between joined pieces
const clipKey = (s) => s.toLowerCase().split(/\s+/).map((w) => w.replace(/^[^a-z0-9]+|[^a-z0-9]+$/g, '')).filter(Boolean).join(' ');
async function loadClips(onP) {
  S.clips = new Map(); S.clipMaxWords = 0;
  try {
    const res = await fetch('audio/clips.json'); if (!res.ok) return 0;
    const list = await res.json();
    S.ac = S.ac || new (window.AudioContext || window.webkitAudioContext)(); // stays paused until Start is pressed
    let done = 0;
    await Promise.all(list.map(async ({ text, file }) => {
      const r = await fetch(`audio/${file}`); if (!r.ok) return;
      const buf = await S.ac.decodeAudioData(await r.arrayBuffer());
      const k = clipKey(text); S.clips.set(k, buf); S.clipMaxWords = Math.max(S.clipMaxWords, k.split(' ').length);
      onP(++done / list.length);
    }));
  } catch (e) { S.errors.push('clips: ' + e); console.warn(e); }
  return S.clips.size;
}
function clipCover(text) {
  if (!S.clips || !S.clips.size) return null;
  const w = clipKey(text).split(' '), out = [];
  for (let i = 0; i < w.length;) {
    let hit = 0;
    for (let L = Math.min(S.clipMaxWords, w.length - i); L > 0; L--) {
      const b = S.clips.get(w.slice(i, i + L).join(' '));
      if (b) { out.push(b); hit = L; break; }
    }
    if (!hit) return null;
    i += hit;
  }
  return out;
}
function stopSpeech() {
  for (const s of S.clipSrc || []) { try { s.stop(); } catch {} }
  S.clipSrc = []; S.clipEnd = 0;
  if ('speechSynthesis' in window) speechSynthesis.cancel();
  speakingUntil(0);
}
const isSpeaking = () => (S.ac && S.clipEnd > S.ac.currentTime) || ('speechSynthesis' in window && (speechSynthesis.speaking || speechSynthesis.pending));
// the level meter on the yellow tile moves while something is being said
function speakingUntil(ms) {
  clearTimeout(S.meterT); const el = $('says');
  if (ms <= 0) { el.classList.remove('speaking'); return; }
  el.classList.add('speaking'); S.meterT = setTimeout(() => el.classList.remove('speaking'), ms);
}
function speak(text, interrupt) {
  if (!S.voiceOn) return true;
  if (isSpeaking() && !interrupt && performance.now() - S.lastSay < 8000) return false;
  stopSpeech();
  const pieces = clipCover(text);
  // kept for checking which sentences still fall back to the built-in voice (window.DRISHTI.voiceLog)
  (S.voiceLog = S.voiceLog || []).push([pieces && S.ac ? 'recorded' : 'built-in', text]); if (S.voiceLog.length > 50) S.voiceLog.shift();
  if (pieces && S.ac) {
    let t = S.ac.currentTime + 0.03; S.clipSrc = [];
    for (const b of pieces) {
      const s = S.ac.createBufferSource(); s.buffer = b; s.connect(S.ac.destination); s.start(t);
      S.clipSrc.push(s); t += b.duration + CLIP_GAP;
    }
    S.clipEnd = t; speakingUntil((t - S.ac.currentTime) * 1000); return true;
  }
  if (!('speechSynthesis' in window)) return true;
  const u = new SpeechSynthesisUtterance(text);
  if (S.voice) { u.voice = S.voice; u.lang = S.voice.lang; } else u.lang = 'en-IN';
  u.rate = 1.05;
  const id = S.speechId = (S.speechId || 0) + 1; // a cancelled sentence ends late; it must not stop the meter for the next one
  u.onstart = () => { if (id === S.speechId) speakingUntil(60000); };
  u.onend = u.onerror = () => { if (id === S.speechId) speakingUntil(0); };
  speechSynthesis.speak(u); return true;
}
// interrupt: cut off whatever is being said. alert: show as a warning.
function say(text, o = {}) {
  const now = performance.now();
  if (!o.interrupt && now - S.lastSay < 1800) return false;
  if (!speak(text, o.interrupt)) return false;
  S.lastSay = now;
  const el = $('says-now');
  if (S.prevSay) { // the log holds what was said before; the big line holds what is said now
    const li = document.createElement('li');
    const tm = document.createElement('time'); tm.textContent = S.prevSay.at;
    li.append(tm, S.prevSay.text);
    const log = $('says-log'); log.prepend(li); while (log.children.length > 2) log.lastChild.remove();
  }
  S.prevSay = { text, at: new Date().toTimeString().slice(0, 8) };
  el.textContent = text;
  el.classList.toggle('urgent', !!o.alert);
  el.classList.toggle('long', text.length > 64);
  el.classList.remove('flash'); void el.offsetWidth; el.classList.add('flash');
  return true;
}

// ---------- per-frame pipeline ----------
function drawCamera() {
  const v = S.video, vw = v.videoWidth, vh = v.videoHeight;
  let sx = 0, sy = 0, sw = vw, sh = vh;
  if (vw / vh > W / H) { sw = vh * W / H; sx = (vw - sw) / 2; } else { sh = vw * H / W; sy = (vh - sh) / 2; }
  // Canvas `filter` runs slowly here (about 9 fps), so both steps use blend modes, which stay on the graphics chip.
  const r = rawBig.x;
  r.drawImage(v, sx, sy, sw, sh, 0, 0, W, H);
  if (S.dark) { // dim to about 15%, drain some colour, add sensor-like grain
    r.globalCompositeOperation = 'saturation'; r.globalAlpha = 0.45; r.fillStyle = '#808080'; r.fillRect(0, 0, W, H);
    r.globalCompositeOperation = 'source-over'; r.globalAlpha = 0.85; r.fillStyle = '#000'; r.fillRect(0, 0, W, H);
    r.globalCompositeOperation = 'lighter'; r.globalAlpha = 0.2; r.drawImage(noise[S.frameNo % 3], 0, 0, W, H);
    r.globalCompositeOperation = 'source-over'; r.globalAlpha = 1;
  }
  const x = view.x;
  x.drawImage(rawBig.c, 0, 0);
  if (S.boost) { // screen the frame onto itself: out = 1 - (1 - in)^(k+1). Lifts shadows strongly, never blows out highlights.
    x.globalCompositeOperation = 'screen';
    let k = S.lift;
    while (k > 0) { x.globalAlpha = Math.min(1, k); x.drawImage(rawBig.c, 0, 0); k -= 1; }
    x.globalCompositeOperation = 'source-over'; x.globalAlpha = 1;
  }
  half.x.drawImage(view.c, 0, 0, W / 2, H / 2); inp.x.drawImage(half.c, 0, 0, IW, IH);
}

function sampleLight() {
  sample.x.drawImage(rawBig.c, 0, 0, 160, 90);
  const d = sample.x.getImageData(0, 0, 160, 90).data;
  const hist = new Uint32Array(256); let sum = 0; const n = d.length / 4;
  for (let i = 0; i < d.length; i += 4) { const l = (d[i] * 54 + d[i + 1] * 183 + d[i + 2] * 19) >> 8; hist[l]++; sum += l; }
  const pct = (p) => { let acc = 0; for (let i = 0; i < 256; i++) { acc += hist[i]; if (acc >= n * p) return i; } return 255; };
  const L = S.lum; L.mean = ema(L.mean, sum / n, 0.5); L.p5 = pct(0.05); L.p95 = pct(0.95);
  if (!S.boostWanted) S.boost = false;
  else if (L.mean < 95) S.boost = true;
  else if (L.mean > 112) S.boost = false;
  // gain needed to bring the average up to ~125; k screen passes give roughly (k+1)x in the shadows
  const g = clamp(125 / Math.max(L.mean, 1), 1, 6);
  S.gain = ema(S.gain, g, 0.35); S.lift = clamp(S.gain - 1, 0, 5);
}

function iou(a, b) {
  const x1 = Math.max(a.x, b.x), y1 = Math.max(a.y, b.y), x2 = Math.min(a.x + a.w, b.x + b.w), y2 = Math.min(a.y + a.h, b.y + b.h);
  const i = Math.max(0, x2 - x1) * Math.max(0, y2 - y1); return i / (a.w * a.h + b.w * b.h - i || 1);
}
function estimateDistance(t) {
  const s = SIZE[t.label]; if (!s) return null;
  const b = t.box, m = 2;
  const cutV = b.y < m || b.y + b.h > IH - m, cutH = b.x < m || b.x + b.w > IW - m;
  const dh = s[0] * FOCAL / b.h, dw = s[1] * FOCAL / b.w;
  const d = cutV && cutH ? Math.min(dh, dw) : cutV ? dw : dh;
  return clamp(d, 0.2, 30);
}
// small things people hold or look for are often detected with lower confidence, so they get a lower bar
const MIN_SCORE = 0.28;
const SMALL_THINGS = new Set(['cell phone', 'bottle', 'cup', 'wine glass', 'book', 'remote', 'scissors', 'toothbrush', 'knife', 'fork', 'spoon', 'mouse', 'keyboard', 'laptop', 'backpack', 'handbag', 'clock', 'vase']);
function readDetections(res) {
  return (res.detections || []).map((d) => {
    const c = d.categories[0], bb = d.boundingBox;
    return { label: c.categoryName, score: c.score, box: { x: bb.originX, y: bb.originY, w: bb.width, h: bb.height } };
  }).filter((d) => d.score >= (SMALL_THINGS.has(d.label) ? MIN_SCORE : 0.4) && d.box.w > 3 && d.box.h > 3);
}

function runDetection(now) {
  const det = S.int8 && S.det8 ? S.det8 : S.det32, key = det === S.det8 ? 'det8' : 'det';
  const t0 = performance.now();
  const dets = readDetections(det.detectForVideo(inp.c, ts(key)));
  S.detMs = ema(S.detMs, performance.now() - t0, 0.2);
  S.detMsBy[key] = ema(S.detMsBy[key], performance.now() - t0, 0.2);
  S.detRuns = (S.detRuns || 0) + 1;
  if (S.detRuns % 6 === 1) { // every 6th run: also detect on the uncorrected frame, to show what the boost adds
    thumbRaw.drawImage(rawBig.c, 0, 0, 96, 54); thumbFix.drawImage(inp.c, 0, 0, 96, 54);
    if (S.boost) {
      half.x.drawImage(rawBig.c, 0, 0, W / 2, H / 2); rawSmall.x.drawImage(half.c, 0, 0, IW, IH);
      S.cmpRaw = readDetections(det.detectForVideo(rawSmall.c, ts(key))).length; S.cmpFix = dets.length;
    } else { S.cmpRaw = S.cmpFix = null; }
  }
  updateTracks(dets, now);
  if (S.mode === 'explore') narrate(now); else findSpeech(now);
}

function updateTracks(dets, now) {
  const used = new Set();
  for (const t of S.tracks) {
    // match by overlap, or failing that by how close the centres are (fast movers barely overlap between runs)
    let best = -1, bi = 0.15;
    dets.forEach((d, i) => {
      if (used.has(i) || d.label !== t.label) return;
      const dx = (t.box.x + t.box.w / 2) - (d.box.x + d.box.w / 2), dy = (t.box.y + t.box.h / 2) - (d.box.y + d.box.h / 2);
      const near = 1 - Math.hypot(dx, dy) / Math.max(t.box.w, t.box.h, d.box.w, d.box.h);
      const v = Math.max(iou(t.box, d.box), near * 0.5);
      if (v > bi) { bi = v; best = i; }
    });
    t.hits.push(best >= 0); if (t.hits.length > 4) t.hits.shift();
    if (best >= 0) {
      used.add(best); const d = dets[best], k = 0.6;
      t.box = { x: ema(t.box.x, d.box.x, k), y: ema(t.box.y, d.box.y, k), w: ema(t.box.w, d.box.w, k), h: ema(t.box.h, d.box.h, k) };
      t.score = d.score; t.seen = now; t.miss = 0;
    } else t.miss++;
  }
  S.tracks = S.tracks.filter((t) => t.miss < 6);
  dets.forEach((d, i) => { if (!used.has(i)) S.tracks.push({ id: ++S.tid, label: d.label, box: d.box, score: d.score, hits: [true], seen: now, miss: 0, stable: false, announced: false }); });
  for (const t of S.tracks) {
    const n = t.hits.filter(Boolean).length;
    t.stable = n >= 2 || (t.stable && t.miss < 4);
    const d = estimateDistance(t); t.dist = d == null ? null : ema(t.dist, d, 0.4);
  }
}

function narrate(now) {
  if (now - S.lastSay < 1800) return;
  for (const [k, at] of S.recent) if (now - at > 10000) S.recent.delete(k);
  const cands = [];
  for (const t of S.tracks) {
    if (!t.stable || t.miss) continue;
    const key = `${t.label}@${clockOf(t)}`;
    if (t.announced && t.dist != null && t.spokenDist != null && t.dist < 2 && t.dist < t.spokenDist * 0.7) {
      cands.push({ t, key, text: `${cap(nameOf(t.label))} approaching, ${distWords(t.dist)}.`, pri: 0 });
    } else if (!t.announced) {
      if (S.recent.has(key)) { t.announced = true; t.spokenDist = t.dist; continue; }
      const dw = distWords(t.dist);
      cands.push({ t, key, text: `${cap(nameOf(t.label))}, ${DIR[clockOf(t)]}${dw ? ', ' + dw : ''}.`, pri: 1 });
    }
  }
  if (!cands.length) return;
  cands.sort((a, b) => a.pri - b.pri || (a.t.dist ?? 99) - (b.t.dist ?? 99));
  const c = cands[0];
  if (say(c.text)) { c.t.announced = true; c.t.spokenDist = c.t.dist; S.recent.set(c.key, now); }
}
const cap = (s) => s[0].toUpperCase() + s.slice(1);

function findTarget(now) {
  let best = null;
  for (const t of S.tracks) {
    if (t.label !== S.target || now - t.seen > 500) continue;
    if (t.hits.filter(Boolean).length < 2) continue;
    if (!best || t.box.w * t.box.h > best.box.w * best.box.h) best = t;
  }
  return best;
}
function findSpeech(now) {
  const t = findTarget(now), name = nameOf(S.target);
  if (t) {
    S.findLost = 0;
    const pan = ((t.box.x + t.box.w / 2) / IW) * 2 - 1;
    if (!S.findSeen) { S.findSeen = true; if (say(`${cap(name)} found, ${DIR[clockOf(t)]}.`, { interrupt: true })) S.findLastSay = now; return; }
    if (Math.abs(pan) < 0.18 && now - S.findLastSay > 5000) {
      const near = t.dist != null && t.dist < 0.8;
      if (say(near ? `${cap(name)} straight ahead, within reach.` : `${cap(name)} straight ahead${t.dist ? ', ' + distWords(t.dist) : ''}.`, { interrupt: true })) {
        S.findLastSay = now; if (near) earconFound();
      }
    }
  } else {
    if (!S.findLost) S.findLost = now;
    if (now - S.findLost > 1500) S.findSeen = false;
    if (now - S.findLost > 1500 && now - S.findLastSay > 6000) { if (say(`Looking for ${article(name)} ${name}. Turn slowly.`)) S.findLastSay = now; }
  }
}
function findBeeps(now) {
  if (S.mode !== 'find' || !S.ac) return;
  const t = findTarget(now); if (!t) return;
  const pan = ((t.box.x + t.box.w / 2) / IW) * 2 - 1;
  const centred = 1 - Math.min(1, Math.abs(pan));
  const interval = 900 - 770 * centred ** 1.6;
  if (now - S.lastBeep > interval) { tone(440 + 440 * centred, pan, 0.07, 'sine', 0.2); S.lastBeep = now; }
}

// walking path: a trapezoid at the bottom centre of the frame, like the floor just ahead of you
const ZONE = { top: 0.58, halfTop: 0.12, halfBottom: 0.27 };
let zoneMask = null;
function zoneFor(w, h) {
  if (zoneMask && zoneMask.w === w && zoneMask.h === h) return zoneMask;
  const m = new Uint8Array(w * h); let n = 0;
  for (let y = Math.ceil(ZONE.top * h); y < h; y++) {
    const f = (y - ZONE.top * h) / (h - ZONE.top * h), hw = (ZONE.halfTop + (ZONE.halfBottom - ZONE.halfTop) * f) * w;
    for (let x = Math.floor(w / 2 - hw); x < w / 2 + hw; x++) { m[y * w + x] = 1; n++; }
  }
  zoneMask = { w, h, m, n }; return zoneMask;
}

function runSegmentation(now) {
  segIn.x.drawImage(inp.c, 0, 0, SW, SH);
  const t0 = performance.now();
  const res = S.seg.segmentForVideo(segIn.c, ts('seg'));
  const mask = res.categoryMask;
  if (!mask) { res.close?.(); return; }
  const a = mask.getAsUint8Array(), w = mask.width, h = mask.height;
  S.segMs = ema(S.segMs, performance.now() - t0, 0.2);
  const z = zoneFor(w, h), nL = S.segLabels.length, col = S.segColour;
  if (segOv.c.width !== w || segOv.c.height !== h) { segOv.c.width = mapSrc.c.width = w; segOv.c.height = mapSrc.c.height = h; }
  const ov = segOv.x.createImageData(w, h), mp = mapSrc.x.createImageData(w, h);
  const inZone = new Uint32Array(nL), all = new Uint32Array(nL); let hit = 0;
  const ai = S.aiView, walk = S.walk;
  for (let i = 0; i < a.length; i++) {
    const c = a[i], o = i * 4;
    if (c > 0 && c < nL) {
      all[c]++;
      const inZ = z.m[i]; if (inZ) { hit++; inZone[c]++; }
      const rgb = col[c];
      mp.data[o] = rgb[0]; mp.data[o + 1] = rgb[1]; mp.data[o + 2] = rgb[2];
      if (ai) { ov.data[o] = rgb[0]; ov.data[o + 1] = rgb[1]; ov.data[o + 2] = rgb[2]; ov.data[o + 3] = 125; }
      else if (walk && inZ) { ov.data[o] = 255; ov.data[o + 1] = 210; ov.data[o + 2] = 31; ov.data[o + 3] = 125; }
    } else { mp.data[o] = 29; mp.data[o + 1] = 32; mp.data[o + 2] = 35; }
    mp.data[o + 3] = 255;
  }
  res.close();
  segOv.x.putImageData(ov, 0, 0); mapSrc.x.putImageData(mp, 0, 0);
  S.segShare = [];
  for (let c = 1; c < nL; c++) if (all[c] / a.length >= 0.005) S.segShare.push({ c, f: all[c] / a.length });
  S.segShare.sort((p, q2) => q2.f - p.f);
  drawMap();
  S.segReady = true;
  const frac = hit / z.n; S.pathFrac = frac;
  if (!walk) { S.blocked = false; S.pathB = S.pathC = 0; return; } // the path check only matters while walking
  let dom = 0; for (let c = 1; c < nL; c++) if (inZone[c] > inZone[dom]) dom = c;
  const domName = dom ? nameOf(S.segLabels[dom]) : 'something';
  if (frac > 0.3) { S.pathB++; S.pathC = 0; } else if (frac < 0.15) { S.pathC++; S.pathB = 0; } else { S.pathB = 0; S.pathC = 0; }
  if (!S.blocked && S.pathB >= 3) {
    S.blocked = true; S.blockName = domName;
    const what = dom ? `${cap(article(domName))} ${domName}` : 'Something';
    earconStop(); say(`Stop. ${what} is in your path.`, { interrupt: true, alert: true });
  } else if (S.blocked && S.pathC >= 3) {
    S.blocked = false; say('Path clear.', { interrupt: true });
  }
}

function drawMap() {
  const x = map.x, w = map.c.width, h = map.c.height;
  x.imageSmoothingEnabled = false; x.drawImage(mapSrc.c, 0, 0, w, h);
  if (!S.walk) return;
  zonePath(x, w, h); x.strokeStyle = S.blocked ? '#ff6b4a' : 'rgba(255,210,31,.8)'; x.lineWidth = 1.5; x.setLineDash([]); x.stroke();
}
function zonePath(x, w, h) {
  const yT = ZONE.top * h;
  x.beginPath();
  x.moveTo(w / 2 - ZONE.halfTop * w, yT); x.lineTo(w / 2 + ZONE.halfTop * w, yT);
  x.lineTo(w / 2 + ZONE.halfBottom * w, h); x.lineTo(w / 2 - ZONE.halfBottom * w, h); x.closePath();
}

function drawOverlays(now) {
  const x = view.x;
  // the canvas is drawn at 1280 wide but shown smaller; scale text up so it keeps the same size on screen
  const s = clamp(W / (view.c.clientWidth || W), 1, 1.8);
  const tagEl = $('view-tag');
  const tagR = tagEl.hidden ? null : { x: tagEl.offsetLeft * s, y: tagEl.offsetTop * s, w: tagEl.offsetWidth * s, h: tagEl.offsetHeight * s };
  if (S.segReady && (S.aiView || S.walk)) { x.imageSmoothingEnabled = true; x.drawImage(segOv.c, 0, 0, W, H); }
  if (S.segReady && S.walk) {
    zonePath(x, W, H);
    x.lineWidth = 3; x.setLineDash(S.blocked ? [] : [12, 10]);
    x.strokeStyle = S.blocked ? '#ff6b4a' : 'rgba(255,210,31,.7)'; x.stroke(); x.setLineDash([]);
    const label = S.blocked ? `Walking path blocked by ${S.blockName}` : 'Walking path clear';
    x.font = `700 ${Math.round(17 * s)}px Atkinson`; const tw = x.measureText(label).width + 22 * s, lh = 30 * s;
    const ly = H - lh - 14 * s; // inside the bottom of the zone, clear of object labels
    x.fillStyle = S.blocked ? '#ff6b4a' : 'rgba(27,26,16,.82)'; x.beginPath(); x.roundRect(W / 2 - tw / 2, ly, tw, lh, lh / 2); x.fill();
    x.fillStyle = S.blocked ? '#1b1a10' : '#ffd21f'; x.textAlign = 'center'; x.textBaseline = 'middle'; x.fillText(label, W / 2, ly + lh / 2 + s); x.textAlign = 'left';
  }
  const target = S.mode === 'find' ? findTarget(now) : null;
  if (S.mode === 'find') {
    x.strokeStyle = 'rgba(243,242,236,.35)'; x.lineWidth = 2; x.setLineDash([6, 10]);
    x.beginPath(); x.moveTo(W / 2, 0); x.lineTo(W / 2, H); x.stroke(); x.setLineDash([]);
  }
  const k = W / IW;
  for (const t of S.tracks) {
    if (t !== target && t.miss > 1) continue;
    const isT = t === target, faint = S.mode === 'find' && !isT;
    const bx = t.box.x * k, by = t.box.y * k, bw = t.box.w * k, bh = t.box.h * k;
    x.globalAlpha = faint ? 0.32 : t.stable ? 1 : 0.55;
    // a thin dark edge under the yellow keeps the box visible on bright, pale scenes
    x.beginPath(); x.roundRect(bx, by, bw, bh, 10);
    x.lineWidth = (isT ? 6 : 3) + 3; x.strokeStyle = 'rgba(20,22,24,.45)'; x.stroke();
    x.lineWidth = isT ? 6 : 3; x.strokeStyle = '#ffd21f'; x.stroke();
    if (isT) {
      x.strokeStyle = 'rgba(255,210,31,.8)'; x.lineWidth = 2;
      x.beginPath(); x.moveTo(W / 2, by + bh / 2); x.lineTo(bx + bw / 2, by + bh / 2); x.stroke();
    }
    // label: a yellow tile with dark ink, like the spoken-text tile, readable from the back of a room
    const name = cap(nameOf(t.label)), dist = distShort(t.dist);
    const f1 = `700 ${Math.round(18 * s)}px Atkinson`, f2 = `400 ${Math.round(16 * s)}px Atkinson`, pad = 11 * s;
    x.font = f1; const w1 = x.measureText(name).width;
    x.font = f2; const w2 = dist ? x.measureText(dist).width + 2 * pad : 0;
    const tw = w1 + w2 + 2 * pad, th = 30 * s, m = 5 * s;
    let ty = by - th - m; if (ty < m) ty = by + m;
    const tx = clamp(bx, m, W - tw - m);
    // never hide under the tag in the top-left corner
    if (tagR && tx < tagR.x + tagR.w + m && ty < tagR.y + tagR.h + m) ty = Math.max(ty, tagR.y + tagR.h + m);
    x.shadowColor = 'rgba(0,0,0,.35)'; x.shadowBlur = 10; x.shadowOffsetY = 3;
    x.fillStyle = '#ffd21f'; x.beginPath(); x.roundRect(tx, ty, tw, th, 7 * s); x.fill();
    x.shadowColor = 'transparent'; x.shadowBlur = 0; x.shadowOffsetY = 0;
    x.textBaseline = 'middle'; x.fillStyle = '#1b1a10';
    x.font = f1; x.fillText(name, tx + pad, ty + th / 2 + s);
    if (dist) {
      x.fillStyle = 'rgba(27,26,16,.3)'; x.fillRect(tx + pad + w1 + pad - s, ty + 8 * s, 1.5 * s, th - 16 * s);
      x.font = f2; x.fillStyle = '#4a3f05'; x.fillText(dist, tx + w1 + 3 * pad, ty + th / 2 + s);
    }
    x.globalAlpha = 1;
  }
}

// ---------- panels ----------
function updateLegend() {
  const lg = $('legend'); lg.hidden = !S.aiView || !S.segReady; if (lg.hidden) return;
  const ul = $('legend-list'); ul.replaceChildren();
  for (const { c, f } of S.segShare.slice(0, 5)) {
    const li = document.createElement('li'), sw = document.createElement('i'), n = document.createElement('b'), pc = document.createElement('span');
    sw.style.background = rgbCss(S.segColour[c]); n.textContent = cap(nameOf(S.segLabels[c])); n.style.fontWeight = 400;
    pc.textContent = `${Math.max(1, Math.round(f * 100))}%`; li.append(sw, n, pc); ul.append(li);
  }
  if (!S.segShare.length) { const li = document.createElement('li'); li.className = 'none'; li.textContent = 'Only background: no known objects'; ul.append(li); }
}

function updatePanels() {
  const st = S.tracks.filter((t) => (t.stable && t.miss < 3) || t.miss === 0).sort((a, b) => (a.dist ?? 99) - (b.dist ?? 99));
  $('st-fps').textContent = S.fps ? Math.round(S.fps) : '–';
  $('d-ms').textContent = S.detMs ? Math.round(S.detMs) : '–';
  $('d-n').textContent = st.length;
  $('s-ms').textContent = S.segMs ? Math.round(S.segMs) : '–';
  const p = $('s-path');
  if (!S.walk) { p.textContent = 'Off'; p.className = 'path off'; $('s-path-sub').textContent = 'walking path, press W'; }
  else {
    p.textContent = !S.segReady ? '–' : S.blocked ? `Blocked by ${S.blockName}` : 'Clear';
    p.className = 'path ' + (!S.segReady ? '' : S.blocked ? 'blocked' : 'clear');
    $('s-path-sub').textContent = 'walking path';
  }
  const useInt8 = S.int8 && S.det8, bytes = useInt8 ? S.modelBytes.det8 : S.modelBytes.det;
  $('d-mb').textContent = bytes ? `${(bytes / 1e6).toFixed(1)} MB` : '–';
  $('d-prec').textContent = useInt8 ? '8-bit model' : '16-bit model';
  updateLegend();
  $('l-lum').textContent = Math.round(S.lum.mean);
  $('l-cmp').textContent = !S.boost ? 'Boost off' : S.cmpRaw != null ? `${S.cmpRaw} → ${S.cmpFix}` : 'Measuring';
  const tag = $('view-tag');
  tag.textContent = (S.dark ? 'Simulated dark room' : S.camLabel === 'test video' ? 'Test video, not the camera' : 'Camera view') + (S.boost ? `, low-light boost ×${S.gain.toFixed(1)}` : '');
  tag.classList.toggle('boosted', S.boost);
}

let running = false;
function frame(now) {
  requestAnimationFrame(frame);
  const v = S.video; if (!v || v.readyState < 2 || !v.videoWidth) return;
  S.frameNo++;
  // frames counted over a one-second window (an average of instant rates overstates it)
  S.fpsN = (S.fpsN || 0) + 1;
  if (!S.fpsT) S.fpsT = now;
  if (now - S.fpsT >= 1000) { S.fps = S.fpsN * 1000 / (now - S.fpsT); S.fpsN = 0; S.fpsT = now; }
  const P = S.prof || (S.prof = {}); let t0 = performance.now(), t1;
  const mark = (k) => { t1 = performance.now(); P[k] = ema(P[k], t1 - t0, 0.1); t0 = t1; };
  try {
    drawCamera(); mark('camera');
    if (S.frameNo % 10 === 1 || S.sampleNow) { S.sampleNow = false; sampleLight(); mark('light'); }
    // at most one model per frame, on a timer, so the video stays smooth on slower graphics chips
    // a slow model runs less often (at most half the time), so the video never stalls
    if (now - (S.lastDet || 0) >= Math.max(DET_EVERY, (S.detMs || 0) * 2)) { S.lastDet = now; runDetection(now); mark('detect'); }
    else if (now - (S.lastSeg || 0) >= SEG_EVERY) { S.lastSeg = now; runSegmentation(now); mark('segment'); }
    drawOverlays(now); mark('overlay');
    findBeeps(now);
    if (S.frameNo % 6 === 0) { updatePanels(); mark('panels'); }
  } catch (e) {
    if (S.errors.length < 20) S.errors.push(String(e && e.stack || e)); console.error(e);
  }
}

// ---------- controls ----------
function setMode(m) {
  S.mode = m;
  $('m-explore').classList.toggle('on', m === 'explore'); $('m-find').classList.toggle('on', m === 'find');
  $('m-explore').setAttribute('aria-selected', m === 'explore'); $('m-find').setAttribute('aria-selected', m === 'find');
  $('find').classList.toggle('open', m === 'find');
  S.findSeen = false; S.findLost = 0; S.findLastSay = performance.now();
  if (m === 'find') say(`Find mode. Looking for ${article(nameOf(S.target))} ${nameOf(S.target)}.`, { interrupt: true });
  else { for (const t of S.tracks) t.announced = false; S.recent.clear(); say('Explore mode.', { interrupt: true }); }
}
function setTarget(label) {
  S.target = label;
  for (const b of $('chips').children) b.classList.toggle('on', b.dataset.label === label);
  S.findSeen = false; S.findLost = 0;
  if (S.mode === 'find') { S.findLastSay = performance.now(); say(`Looking for ${article(nameOf(label))} ${nameOf(label)}.`, { interrupt: true }); }
}
for (const l of TARGETS) {
  const b = document.createElement('button'); b.textContent = nameOf(l); b.dataset.label = l;
  b.addEventListener('click', () => { if (S.mode !== 'find') setMode('find'); setTarget(l); });
  $('chips').append(b);
}
$('chips').firstChild.classList.add('on');

function describe() {
  const st = S.tracks.filter((t) => t.stable && !t.miss);
  const parts = [];
  if (!st.length) parts.push('I can\'t see anything I recognise.');
  else {
    const counts = new Map(); for (const t of st) counts.set(nameOf(t.label), (counts.get(nameOf(t.label)) || 0) + 1);
    const items = [...counts].sort((a, b) => b[1] - a[1]).map(([n, c]) => c > 1 ? `${c} ${plural(n)}` : `${article(n)} ${n}`);
    parts.push(`I can see ${listJoin(items)}.`);
    const near = st.filter((t) => t.dist != null).sort((a, b) => a.dist - b.dist)[0];
    if (near) parts.push(`The closest is the ${nameOf(near.label)}, ${DIR[clockOf(near)]}, ${distWords(near.dist)}.`);
  }
  if (S.segReady && S.walk) parts.push(!S.blocked ? 'The path ahead is clear.' : S.blockName === 'something' ? 'Something is blocking your path.' : `Your path is blocked by ${article(S.blockName)} ${S.blockName}.`);
  if (S.boost && S.gain > 2) parts.push('It is dark, so I am brightening the image.');
  say(parts.join(' '), { interrupt: true });
}

function setBoost(on) { S.boostWanted = on; $('t-boost').checked = on; if (!on) S.boost = false; S.sampleNow = true; }
function setDark(on) { S.dark = on; $('t-dark').checked = on; S.sampleNow = true; }
function setWalk(on) {
  S.walk = on; $('t-walk').checked = on; S.blocked = false; S.pathB = S.pathC = 0;
  say(on ? 'Walking mode on. I will warn you if something blocks your path.' : 'Walking mode off.', { interrupt: true });
}
function setAI(on) { S.aiView = on; $('t-ai').checked = on; updateLegend(); }
function setInt8(on) {
  if (on && !S.det8) on = false;
  S.int8 = on; $('t-int8').checked = on; S.detMs = null; // restart the average so the new model's speed shows at once
  const d = on ? S.delegate.det8 : S.delegate.det;
  say(on ? `Using the 8-bit model, a third of the size, on the ${d === 'GPU' ? 'graphics chip' : 'processor'}.` : 'Using the full-precision model.', { interrupt: true });
  updateWhere();
}
function updateWhere() {
  const used = [S.int8 && S.det8 ? S.delegate.det8 : S.delegate.det, S.delegate.seg];
  $('st-text').textContent = used.every((d) => d === 'GPU') ? 'Running on the graphics chip' : used.every((d) => d === 'CPU') ? 'Running on the processor' : 'Running on the graphics chip and processor';
}
function updateNet() {
  const el = $('st-net'), off = !navigator.onLine;
  el.textContent = off ? 'Offline, still working' : 'Nothing leaves the device'; el.classList.toggle('offline', off);
  if (running) say(off ? 'Internet is off. I am still working.' : 'Back online. Nothing is sent anywhere.', { interrupt: !off });
}
addEventListener('online', updateNet); addEventListener('offline', updateNet);
function setVoice(on) { S.voiceOn = on; $('t-voice').checked = on; if (!on) stopSpeech(); }

$('m-explore').addEventListener('click', () => setMode('explore'));
$('m-find').addEventListener('click', () => setMode('find'));
$('t-boost').addEventListener('change', (e) => setBoost(e.target.checked));
$('t-dark').addEventListener('change', (e) => setDark(e.target.checked));
$('t-voice').addEventListener('change', (e) => setVoice(e.target.checked));
$('t-walk').addEventListener('change', (e) => setWalk(e.target.checked));
$('t-ai').addEventListener('change', (e) => setAI(e.target.checked));
$('t-int8').addEventListener('change', (e) => setInt8(e.target.checked));

addEventListener('keydown', (e) => {
  if (e.repeat || e.ctrlKey || e.metaKey || e.altKey || !running) return;
  const k = e.key.toLowerCase();
  if (k === ' ') { e.preventDefault(); describe(); }
  else if (k === 'e') setMode('explore');
  else if (k === 'f') { if (S.mode !== 'find') setMode('find'); else setTarget(TARGETS[(TARGETS.indexOf(S.target) + 1) % TARGETS.length]); }
  else if (k === 'b') setBoost(!S.boostWanted);
  else if (k === 'd') setDark(!S.dark);
  else if (k === 'v') setVoice(!S.voiceOn);
  else if (k === 'w') setWalk(!S.walk);
  else if (k === 'a') setAI(!S.aiView);
  else if (k === 'm') setInt8(!S.int8);
  else if (k === 'c') nextCamera();
});

// C switches to the next camera, for example a phone used as a webcam. The choice is remembered.
const camName = (l) => (l || 'camera').replace(/\s*\([0-9a-f]{4}:[0-9a-f]{4}\)$/i, '');
async function nextCamera() {
  if (!S.stream) return; // test video
  const cams = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === 'videoinput' && !/\bIR\b/i.test(d.label));
  if (cams.length < 2) { say('Only one camera found.', { interrupt: true }); return; }
  const cur = S.stream.getVideoTracks()[0]?.getSettings().deviceId;
  const next = cams[(cams.findIndex((c) => c.deviceId === cur) + 1) % cams.length];
  try {
    await startCamera(next.deviceId);
    localStorage.setItem('drishti-cam', next.deviceId);
    say(`Camera: ${camName(S.camLabel)}.`, { interrupt: true });
  } catch (e) { S.errors.push(String(e)); say('That camera could not start.', { interrupt: true }); }
}

$('go').addEventListener('click', async () => {
  const go = $('go');
  go.disabled = true; go.textContent = 'Starting the camera';
  try {
    S.ac = S.ac || new (window.AudioContext || window.webkitAudioContext)();
    await S.ac.resume(); // browsers only allow sound after a click
    const saved = localStorage.getItem('drishti-cam');
    try { await startCamera(saved || undefined); } catch (e) { if (!saved) throw e; localStorage.removeItem('drishti-cam'); await startCamera(); }
    updateWhere(); $('st-dot').classList.add('live');
    $('start').classList.add('gone');
    updateNet(); running = true;
    say('Drishti is on. I will tell you what is around you. Press space to hear the whole scene.', { interrupt: true });
  } catch (e) {
    S.errors.push(String(e)); console.error(e);
    const denied = e && (e.name === 'NotAllowedError' || e.name === 'SecurityError');
    go.disabled = false;
    go.textContent = denied ? 'Camera blocked. Allow it in the address bar, then press again' : 'No camera found. Plug one in, then press again';
  }
});

// the camera frame is exactly 16:9 and as tall as the stage allows; the side panel takes the rest of the width.
// The proof strip below reads the same two widths, so its columns line up with the camera and the panel.
const MIN_SIDE = 330;
function layout() {
  const app = $('app'), stage = $('stage');
  if (matchMedia('(max-width: 900px)').matches) { app.style.removeProperty('--cam-w'); return; }
  const r = stage.getBoundingClientRect(), gap = parseFloat(getComputedStyle(stage).columnGap) || 0;
  const cam = Math.floor(Math.min(r.width - gap - MIN_SIDE, r.height * 16 / 9));
  app.style.setProperty('--cam-w', `${Math.max(320, cam)}px`);
}
new ResizeObserver(layout).observe($('stage'));

document.fonts.load('700 20px Atkinson').catch(() => {});
document.fonts.load('400 18px Atkinson').catch(() => {});
requestAnimationFrame(frame);
loadModels();

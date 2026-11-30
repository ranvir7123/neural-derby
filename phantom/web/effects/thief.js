// PHANTOM effect: Object Thief.
// Pinch (or click) an object and the AI cuts it out of the live camera with
// interactive segmentation. The object becomes a sticker stuck to your fingers,
// and the spot where it stood is filled in from its surroundings, so it looks
// like it was lifted out of reality. A closed fist sends everything back.

const MAX_STICKERS = 6;
const GRAB_MARGIN = 40;         // px around an object box that still counts as "over it"
const RETURN_TIME = 0.6;        // seconds for a sticker to fly home
const PULSE_TIME = 0.9;         // seconds of the steal glow
const BORDER = 3;               // white die-cut border width on stickers
const PAD = 10;                 // padding around sticker art for the border and glow
const MAX_AREA = 0.45;          // refuse cutouts larger than this share of the frame
const MONO = 'ui-monospace, "SF Mono", "Cascadia Mono", Consolas, Menlo, monospace';
const SANS = '"Inter", "Segoe UI", system-ui, sans-serif';

let api = null;
let accent = '#78c8ff';
let accentRGB = [120, 200, 255];
let epoch = 0;                  // bumps on enter/exit so late cutouts are dropped

let stickers = [];
let busy = null;                // {x, y, t0} while a cutout is in flight
let lastStealT = -10;
let now = 0;
let lastCam = null;
let lastObjects = [];
let pinchPrev = new Map();      // hand key -> was pinching
let handPos = new Map();        // hand key -> {x, y, seen}
let ptr = { down: false, x: 0, y: 0 };
let hintA = 1;
let dash = 0;

function makeCanvas(w, h) {
  const c = document.createElement('canvas');
  c.width = Math.max(1, w | 0); c.height = Math.max(1, h | 0);
  return { canvas: c, ctx: c.getContext('2d') };
}
function parseColor(c) {
  try {
    const { ctx } = makeCanvas(1, 1);
    ctx.fillStyle = '#78c8ff';
    ctx.fillStyle = c;
    ctx.fillRect(0, 0, 1, 1);
    const d = ctx.getImageData(0, 0, 1, 1).data;
    return [d[0], d[1], d[2]];
  } catch (e) { return [120, 200, 255]; }
}
const acc = (a) => `rgba(${accentRGB[0]},${accentRGB[1]},${accentRGB[2]},${a})`;
const wht = (a) => `rgba(255,255,255,${a})`;
const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);
const easeInOut = (p) => (p < 0.5 ? 4 * p * p * p : 1 - Math.pow(-2 * p + 2, 3) / 2);
const easeOut = (p) => 1 - Math.pow(1 - p, 3);
function setSpacing(ctx, px) { if ('letterSpacing' in ctx) ctx.letterSpacing = px + 'px'; }
function rrect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  if (ctx.roundRect) ctx.roundRect(x, y, w, h, r); else ctx.rect(x, y, w, h);
}
function iou(a, b) {
  const x0 = Math.max(a.x, b.x), y0 = Math.max(a.y, b.y);
  const x1 = Math.min(a.x + a.w, b.x + b.w), y1 = Math.min(a.y + a.h, b.y + b.h);
  const i = Math.max(0, x1 - x0) * Math.max(0, y1 - y0);
  const u = a.w * a.h + b.w * b.h - i;
  return u > 0 ? i / u : 0;
}
function handKeys(hands) {
  const used = new Set();
  return hands.map((h, i) => {
    let k = h && h.handed ? String(h.handed) : 'h' + i;
    if (used.has(k)) k = k + i;
    used.add(k);
    return k;
  });
}

// ---------- building a stolen object ----------

// White silhouette of `src`, dilated by `r` px (drawn at 12 offsets), into a canvas
// of size (w + 2*PAD, h + 2*PAD).
function dilatedSilhouette(sil, w, h, r) {
  const { canvas, ctx } = makeCanvas(w + PAD * 2, h + PAD * 2);
  for (let i = 0; i < 12; i++) {
    const a = (i / 12) * Math.PI * 2;
    ctx.drawImage(sil, PAD + Math.cos(a) * r, PAD + Math.sin(a) * r);
  }
  ctx.drawImage(sil, PAD, PAD);
  return canvas;
}

// Fill the object's spot from its surroundings: remove the object, then repeatedly
// paint blurred copies underneath so the neighbouring colours flow into the hole.
function buildHole(cam, cut, bx, by, bw, bh, W, H) {
  const m = 30;
  const x0 = Math.max(0, Math.floor(bx - m)), y0 = Math.max(0, Math.floor(by - m));
  const x1 = Math.min(W, Math.ceil(bx + bw + m)), y1 = Math.min(H, Math.ceil(by + bh + m));
  const pw = x1 - x0, ph = y1 - y0;
  if (pw < 2 || ph < 2) return null;

  // soft, dilated object mask
  const { canvas: mk, ctx: mctx } = makeCanvas(pw, ph);
  mctx.filter = 'blur(6px)';
  for (let i = 0; i < 3; i++) mctx.drawImage(cut, x0, y0, pw, ph, 0, 0, pw, ph);
  mctx.filter = 'none';
  mctx.drawImage(cut, x0, y0, pw, ph, 0, 0, pw, ph);

  // camera crop with the object removed
  const { canvas: fc, ctx: fctx } = makeCanvas(pw, ph);
  fctx.drawImage(cam, x0, y0, pw, ph, 0, 0, pw, ph);
  fctx.globalCompositeOperation = 'destination-out';
  fctx.drawImage(mk, 0, 0);
  fctx.drawImage(mk, 0, 0);

  // push-pull fill
  const { canvas: tc, ctx: tctx } = makeCanvas(pw, ph);
  for (const r of [3, 6, 12, 24, 48]) {
    tctx.clearRect(0, 0, pw, ph);
    tctx.filter = `blur(${r}px)`;
    tctx.drawImage(fc, 0, 0);
    tctx.filter = 'none';
    fctx.globalCompositeOperation = 'destination-over';
    fctx.drawImage(tc, 0, 0);
    fctx.drawImage(tc, 0, 0);
  }
  const { canvas: tiny, ctx: tyctx } = makeCanvas(4, 4);
  tyctx.drawImage(fc, 0, 0, 4, 4);
  fctx.imageSmoothingEnabled = true;
  fctx.drawImage(tiny, 0, 0, pw, ph);
  fctx.fillStyle = '#202124';
  fctx.fillRect(0, 0, pw, ph);
  fctx.globalCompositeOperation = 'source-over';

  // soften seams, then keep only the (feathered) object area
  const { canvas: hc, ctx: hctx } = makeCanvas(pw, ph);
  hctx.filter = 'blur(2px)';
  hctx.drawImage(fc, 0, 0);
  hctx.filter = 'none';
  hctx.globalCompositeOperation = 'destination-in';
  hctx.drawImage(mk, 0, 0);
  hctx.globalCompositeOperation = 'source-over';
  return { canvas: hc, x: x0, y: y0 };
}

function nearestLabel(box) {
  const cx = box.x + box.w / 2, cy = box.y + box.h / 2;
  let best = null, bd = Infinity;
  for (const o of lastObjects) {
    if (!o) continue;
    const inside = cx > o.x - GRAB_MARGIN && cx < o.x + o.w + GRAB_MARGIN &&
      cy > o.y - GRAB_MARGIN && cy < o.y + o.h + GRAB_MARGIN;
    if (!inside && iou(o, box) < 0.1) continue;
    // prefer real objects over the person holding them
    const d = Math.hypot(o.x + o.w / 2 - cx, o.y + o.h / 2 - cy) + (o.label === 'person' ? 200 : 0);
    if (d < bd) { bd = d; best = o; }
  }
  return best ? best.label : null;
}

function makeSticker(res, W, H) {
  const b = res.box || {};
  const bx = clamp(Math.floor(b.x), 0, W - 1), by = clamp(Math.floor(b.y), 0, H - 1);
  const bw = clamp(Math.ceil(b.w + (b.x - bx)), 1, W - bx), bh = clamp(Math.ceil(b.h + (b.y - by)), 1, H - by);
  if (bw < 10 || bh < 10) return { error: 'Missed it, try again' };
  if (bw * bh > MAX_AREA * W * H) return { error: 'Too big to steal' };

  // copy the object pixels right away (the core may reuse its canvas)
  const { canvas: obj, ctx: octx } = makeCanvas(bw, bh);
  octx.drawImage(res.canvas, bx, by, bw, bh, 0, 0, bw, bh);
  const { canvas: sil, ctx: sctx } = makeCanvas(bw, bh);
  sctx.drawImage(obj, 0, 0);
  sctx.globalCompositeOperation = 'source-in';
  sctx.fillStyle = '#fff';
  sctx.fillRect(0, 0, bw, bh);

  // sticker art: white die-cut border + object
  const border = dilatedSilhouette(sil, bw, bh, BORDER);
  const { canvas: art, ctx: actx } = makeCanvas(bw + PAD * 2, bh + PAD * 2);
  actx.drawImage(border, 0, 0);
  actx.drawImage(obj, PAD, PAD);
  const glow = dilatedSilhouette(sil, bw, bh, BORDER + 2);

  const hole = lastCam ? buildHole(lastCam, res.canvas, bx, by, bw, bh, W, H) : null;
  const box = { x: bx, y: by, w: bw, h: bh };
  const label = nearestLabel(box) || 'something';
  const hx = bx + bw / 2, hy = by + bh / 2;
  return {
    art, glow, box, label, hole,
    homeX: hx, homeY: hy,
    cx: hx, cy: hy, tx: hx, ty: hy, px: hx,
    vx: 0, tilt: 0, restTilt: (Math.random() - 0.5) * 0.12,
    lift: 0, holder: null, offX: 0, offY: 0,
    born: now, holeA: 1, alpha: 1, ret: null,
  };
}

async function steal(x, y, key, W, H) {
  if (busy || !api || typeof api.cutout !== 'function') return;
  if (now - lastStealT < 0.35) return;
  const myEpoch = epoch;
  busy = { x, y, t0: now };
  let res = null;
  try { res = await api.cutout(x, y); } catch (e) { res = null; }
  if (myEpoch !== epoch) return;
  busy = null;
  lastStealT = now;
  if (!res || !res.canvas) { if (api.toast) api.toast('Nothing to grab there', 1000); return; }
  const s = makeSticker(res, W, H);
  if (s.error) { if (api.toast) api.toast(s.error, 1000); return; }

  // too many: the oldest placed one flies home
  const active = stickers.filter((q) => !q.ret);
  if (active.length >= MAX_STICKERS) {
    const old = active.find((q) => !q.holder) || active[0];
    sendHome(old);
  }

  // still holding? attach it; otherwise lift it a little off its spot
  const holding = key === 'ptr' ? ptr.down : !!pinchPrev.get(key);
  if (holding) {
    s.holder = key;
  } else {
    const hp = key === 'ptr' ? null : handPos.get(key);
    s.tx = hp ? hp.x : s.homeX + 30;
    s.ty = hp ? hp.y : s.homeY - 40;
  }
  stickers.push(s);
  if (api.toast) api.toast(`Stole: ${s.label}`);
}

function sendHome(s) {
  if (!s || s.ret) return;
  s.ret = { t0: now, fx: s.cx, fy: s.cy, ftilt: s.tilt, flift: s.lift };
  s.holder = null;
}

function returnAll() {
  const any = stickers.some((s) => !s.ret);
  for (const s of stickers) sendHome(s);
  if (any && api && api.toast) api.toast('Everything returned', 1200);
}

function hitSticker(x, y) {
  for (let i = stickers.length - 1; i >= 0; i--) {
    const s = stickers[i];
    if (s.ret) continue;
    const hw = s.box.w / 2 + 8, hh = s.box.h / 2 + 8;
    if (Math.abs(x - s.cx) < hw && Math.abs(y - s.cy) < hh) return s;
  }
  return null;
}

function pickUp(s, key, x, y) {
  s.holder = key;
  s.offX = s.cx - x; s.offY = s.cy - y;
  stickers.splice(stickers.indexOf(s), 1);
  stickers.push(s);
}

function release(key) {
  for (const s of stickers) {
    if (s.holder === key) {
      s.holder = null;
      s.tx = s.cx; s.ty = s.cy;
    }
  }
}

function isStolenBox(o) {
  for (const s of stickers) if (iou(o, s.box) > 0.35) return true;
  return false;
}

// grabbable objects (people are left out: the pinching hand always sits on one)
function grabbable() {
  return lastObjects.filter((o) => o && o.label !== 'person' && o.w > 6 && o.h > 6 && !isStolenBox(o));
}

function objectNear(x, y) {
  let best = null, ba = Infinity;
  for (const o of grabbable()) {
    if (x > o.x - GRAB_MARGIN && x < o.x + o.w + GRAB_MARGIN && y > o.y - GRAB_MARGIN && y < o.y + o.h + GRAB_MARGIN) {
      const a = o.w * o.h;
      if (a < ba) { ba = a; best = o; }
    }
  }
  return best;
}

// ---------- drawing ----------

function drawOutlines(ctx, f, hot) {
  const objs = grabbable();
  if (!objs.length) return;
  ctx.save();
  ctx.lineCap = 'round';
  for (const o of objs) {
    const isHot = hot.has(o);
    ctx.setLineDash([1.5, 7]);
    ctx.lineDashOffset = -dash;
    ctx.lineWidth = isHot ? 2.5 : 2;
    ctx.strokeStyle = isHot ? acc(0.95) : wht(0.5);
    if (isHot) { ctx.shadowColor = acc(0.8); ctx.shadowBlur = 10; } else { ctx.shadowBlur = 0; }
    rrect(ctx, o.x, o.y, o.w, o.h, 10);
    ctx.stroke();
    ctx.shadowBlur = 0;
    ctx.setLineDash([]);
    ctx.font = `500 11px ${MONO}`;
    setSpacing(ctx, 2);
    ctx.textBaseline = 'bottom';
    ctx.fillStyle = isHot ? acc(1) : wht(0.6);
    ctx.shadowColor = 'rgba(0,0,0,0.8)';
    ctx.shadowBlur = 6;
    ctx.fillText(String(o.label || '').toUpperCase(), o.x + 6, o.y - 6);
    ctx.shadowBlur = 0;
  }
  ctx.restore();
}

function drawSticker(ctx, s) {
  const w = s.art.width, h = s.art.height;
  ctx.save();
  ctx.globalAlpha = s.alpha;
  ctx.translate(s.cx, s.cy);
  ctx.rotate(s.tilt);
  // steal glow pulse
  const pp = (now - s.born) / PULSE_TIME;
  if (pp >= 0 && pp < 1) {
    const ga = Math.pow(1 - pp, 1.4) * (0.75 + 0.25 * Math.sin(pp * Math.PI * 4));
    const sc = 1 + 0.08 * easeOut(pp);
    ctx.save();
    ctx.globalAlpha = s.alpha * ga;
    ctx.scale(sc, sc);
    ctx.filter = `drop-shadow(0 0 12px ${accent}) drop-shadow(0 0 4px ${accent})`;
    ctx.drawImage(s.glow, -w / 2, -h / 2);
    ctx.restore();
  }
  // shadow grows as the sticker is lifted
  ctx.shadowColor = `rgba(0,0,0,${0.35 + 0.2 * s.lift})`;
  ctx.shadowBlur = 10 + 22 * s.lift;
  ctx.shadowOffsetX = 2 + 6 * s.lift;
  ctx.shadowOffsetY = 5 + 17 * s.lift;
  ctx.drawImage(s.art, -w / 2, -h / 2);
  ctx.restore();
}

function drawHands(ctx, f, keys) {
  const hands = f.hands || [];
  hands.forEach((h, i) => {
    if (!h) return;
    const x = h.pinchX != null ? h.pinchX : h.palmX, y = h.pinchY != null ? h.pinchY : h.palmY;
    if (x == null || y == null) return;
    const holding = stickers.some((s) => s.holder === keys[i]);
    const near = !holding && objectNear(x, y);
    ctx.save();
    if (h.pinch) {
      ctx.fillStyle = acc(0.95);
      ctx.shadowColor = acc(0.9);
      ctx.shadowBlur = 14;
      ctx.beginPath();
      ctx.arc(x, y, 6, 0, Math.PI * 2);
      ctx.fill();
    } else {
      ctx.strokeStyle = near ? acc(0.95) : wht(0.55);
      ctx.lineWidth = 1.5;
      if (near) { ctx.shadowColor = acc(0.8); ctx.shadowBlur = 10; }
      ctx.beginPath();
      ctx.arc(x, y, near ? 17 : 14, 0, Math.PI * 2);
      ctx.stroke();
      ctx.fillStyle = near ? acc(1) : wht(0.8);
      ctx.beginPath();
      ctx.arc(x, y, 2, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
  });
}

function drawBusy(ctx) {
  if (!busy) return;
  const a = now * 6;
  ctx.save();
  ctx.lineCap = 'round';
  ctx.strokeStyle = acc(0.95);
  ctx.lineWidth = 2.5;
  ctx.shadowColor = acc(0.9);
  ctx.shadowBlur = 12;
  ctx.beginPath();
  ctx.arc(busy.x, busy.y, 22, a, a + Math.PI * 1.2);
  ctx.stroke();
  ctx.strokeStyle = wht(0.35);
  ctx.lineWidth = 1;
  ctx.shadowBlur = 0;
  ctx.beginPath();
  ctx.arc(busy.x, busy.y, 30, -a * 0.6, -a * 0.6 + Math.PI * 0.6);
  ctx.stroke();
  ctx.restore();
}

function drawHint(ctx, W, H) {
  if (hintA < 0.01) return;
  ctx.save();
  ctx.globalAlpha = hintA;
  ctx.font = `400 15px ${SANS}`;
  setSpacing(ctx, 2);
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.shadowColor = 'rgba(0,0,0,0.85)';
  ctx.shadowBlur = 10;
  ctx.fillStyle = wht(0.55);
  ctx.fillText('Pinch an object to steal it — or click it', W / 2, H - 56);
  ctx.restore();
}

// ---------- effect ----------

export default {
  id: 'thief',
  name: 'Object Thief',
  tagline: 'Grab anything out of reality',
  concept: 'Interactive segmentation (MagicTouch) + hand tracking',
  controls: [
    { gesture: 'Pinch', label: 'Steal / move an object' },
    { key: 'Click', label: 'Steal / drag' },
    { gesture: 'Closed_Fist', label: 'Return everything' },
    { key: 'KeyC', label: 'Return everything' },
  ],
  needs: { segment: false, objects: true, hands: true },

  enter(a) {
    api = a;
    accent = (a && a.accent) || '#78c8ff';
    accentRGB = parseColor(accent);
    accent = `rgb(${accentRGB[0]},${accentRGB[1]},${accentRGB[2]})`;
    epoch++;
    stickers = [];
    busy = null;
    lastStealT = -10;
    pinchPrev = new Map();
    handPos = new Map();
    ptr = { down: false, x: 0, y: 0 };
    hintA = 1;
    lastCam = null;
    lastObjects = [];
  },

  exit() {
    epoch++;
    stickers = [];
    busy = null;
    pinchPrev = new Map();
    handPos = new Map();
    lastCam = null;
    lastObjects = [];
  },

  render(f) {
    const { ctx, W, H } = f;
    const dt = clamp(f.dt || 1 / 60, 0, 0.1);
    now = f.t;
    lastCam = f.cam;
    lastObjects = Array.isArray(f.objects) ? f.objects : [];
    dash += dt * 14;

    // --- hands: pinch edges, positions, lost hands ---
    const hands = Array.isArray(f.hands) ? f.hands : [];
    const keys = handKeys(hands);
    const present = new Set();
    hands.forEach((h, i) => {
      if (!h) return;
      const k = keys[i];
      present.add(k);
      const x = h.pinchX != null ? h.pinchX : h.palmX;
      const y = h.pinchY != null ? h.pinchY : h.palmY;
      if (x == null || y == null) return;
      handPos.set(k, { x, y, seen: now });
      const was = !!pinchPrev.get(k);
      const is = !!h.pinch;
      if (is && !was) {
        const s = hitSticker(x, y);
        if (s) pickUp(s, k, x, y);
        else {
          const o = objectNear(x, y);
          if (o) steal(o.x + o.w / 2, o.y + o.h / 2, k, W, H);
        }
      } else if (!is && was) {
        release(k);
      }
      pinchPrev.set(k, is);
    });
    for (const [k, p] of handPos) {
      if (!present.has(k) && now - p.seen > 0.3) {
        release(k);
        handPos.delete(k);
        pinchPrev.delete(k);
      }
    }

    // --- sticker motion ---
    const kf = 1 - Math.exp(-dt * 16);
    const kt = 1 - Math.exp(-dt * 10);
    for (const s of stickers) {
      if (s.ret) {
        const p = clamp((now - s.ret.t0) / RETURN_TIME, 0, 1);
        const e = easeInOut(p);
        s.cx = s.ret.fx + (s.homeX - s.ret.fx) * e;
        s.cy = s.ret.fy + (s.homeY - s.ret.fy) * e;
        s.tilt = s.ret.ftilt * (1 - e);
        s.lift = s.ret.flift * (1 - e);
        s.holeA = p < 0.7 ? 1 : 1 - (p - 0.7) / 0.3;
        s.alpha = p < 0.85 ? 1 : 1 - (p - 0.85) / 0.15;
        s.done = p >= 1;
        continue;
      }
      let tx = s.tx, ty = s.ty;
      if (s.holder === 'ptr') { tx = ptr.x + s.offX; ty = ptr.y + s.offY; }
      else if (s.holder) {
        const hp = handPos.get(s.holder);
        if (hp) { tx = hp.x + s.offX; ty = hp.y + s.offY; }
      }
      // grab offsets relax to zero so the sticker settles under the fingers
      if (s.holder) { s.offX *= 1 - kt * 0.3; s.offY *= 1 - kt * 0.3; }
      s.cx += (tx - s.cx) * kf;
      s.cy += (ty - s.cy) * kf;
      const v = (s.cx - s.px) / Math.max(dt, 1e-3);
      s.px = s.cx;
      s.vx += (v - s.vx) * kt;
      const tiltT = s.holder ? clamp(s.vx * 0.0005, -0.4, 0.4) + s.restTilt : s.restTilt;
      s.tilt += (tiltT - s.tilt) * kt;
      s.lift += ((s.holder ? 1 : 0) - s.lift) * kt;
    }
    stickers = stickers.filter((s) => !s.done);

    // --- draw ---
    ctx.save();
    ctx.globalCompositeOperation = 'source-over';
    ctx.globalAlpha = 1;
    ctx.filter = 'none';
    ctx.drawImage(f.cam, 0, 0, W, H);

    // holes where objects were taken
    for (const s of stickers) {
      if (!s.hole || s.holeA <= 0) continue;
      ctx.globalAlpha = s.holeA;
      ctx.drawImage(s.hole.canvas, s.hole.x, s.hole.y);
    }
    ctx.globalAlpha = 1;

    // grabbable objects, highlighted when a cursor is near
    const hot = new Set();
    hands.forEach((h) => {
      if (!h || h.pinch) return;
      const x = h.pinchX != null ? h.pinchX : h.palmX, y = h.pinchY != null ? h.pinchY : h.palmY;
      if (x == null) return;
      const o = objectNear(x, y);
      if (o) hot.add(o);
    });
    drawOutlines(ctx, f, hot);

    // placed stickers first, held ones on top
    for (const s of stickers) if (!s.holder) drawSticker(ctx, s);
    for (const s of stickers) if (s.holder) drawSticker(ctx, s);

    drawBusy(ctx);
    drawHands(ctx, f, keys);

    hintA += ((stickers.length === 0 && !busy ? 1 : 0) - hintA) * (1 - Math.exp(-dt * 4));
    drawHint(ctx, W, H);
    ctx.restore();
  },

  gesture(name) {
    if (name === 'Closed_Fist') returnAll();
  },

  key(code) {
    if (code === 'KeyC') returnAll();
  },

  pointer(type, x, y, f) {
    ptr.x = x; ptr.y = y;
    if (type === 'down') {
      ptr.down = true;
      const s = hitSticker(x, y);
      if (s) pickUp(s, 'ptr', x, y);
      else steal(x, y, 'ptr', (f && f.W) || 1280, (f && f.H) || 720);
    } else if (type === 'up') {
      ptr.down = false;
      release('ptr');
    }
  },
};

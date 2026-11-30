// PHANTOM effect: Machine Sight.
// Shows the world the way the object detector sees it: a dark grey frame, people
// traced with a thin accent rim, and every detected object locked inside animated
// corner brackets where the original colour pops back in. A small inventory panel
// counts what the model currently sees.

const MONO = 'ui-monospace, "SF Mono", "Cascadia Mono", Consolas, Menlo, monospace';
const RW = 640, RH = 360;       // half-res buffer for the person rim
const LERP = 0.35;              // per-frame (60 fps) easing toward the detector box
const FADE_OUT = 0.3;           // seconds a lost box takes to disappear
const LOCK_TIME = 0.4;          // seconds of the lock-on scan for a new box
const MAX_ROWS = 5;

let api = null;
let accentRGB = [120, 200, 255];

let boxes = new Map();          // id -> smoothed box state
let inv = new Map();            // label -> inventory row state
let pop = true, popA = 1;       // colour-pop inside boxes
let emptyA = 0, panelA = 0, panelH = 0;

let rim = null, rimCtx = null;  // half-res rim buffer
let deco = null;                // cached grid + vignette layer

function makeCanvas(w, h) {
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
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
const easeOut = (p) => 1 - Math.pow(1 - p, 3);
const easeInOut = (p) => (p < 0.5 ? 4 * p * p * p : 1 - Math.pow(-2 * p + 2, 3) / 2);

function rrect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  if (ctx.roundRect) ctx.roundRect(x, y, w, h, r);
  else ctx.rect(x, y, w, h);
}

function setSpacing(ctx, px) {
  if ('letterSpacing' in ctx) ctx.letterSpacing = px + 'px';
}

function buildDeco(W, H) {
  const { canvas, ctx } = makeCanvas(W, H);
  // fine grid
  ctx.strokeStyle = wht(0.028);
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let x = 64; x < W; x += 64) { ctx.moveTo(x + 0.5, 0); ctx.lineTo(x + 0.5, H); }
  for (let y = 64; y < H; y += 64) { ctx.moveTo(0, y + 0.5); ctx.lineTo(W, y + 0.5); }
  ctx.stroke();
  // small crosses on a coarser grid
  ctx.strokeStyle = wht(0.1);
  ctx.beginPath();
  for (let x = 256; x < W; x += 256) {
    for (let y = 192; y < H; y += 192) {
      ctx.moveTo(x - 5, y + 0.5); ctx.lineTo(x + 6, y + 0.5);
      ctx.moveTo(x + 0.5, y - 5); ctx.lineTo(x + 0.5, y + 6);
    }
  }
  ctx.stroke();
  // vignette
  const g = ctx.createRadialGradient(W / 2, H / 2, H * 0.25, W / 2, H / 2, H * 0.95);
  g.addColorStop(0, 'rgba(0,0,0,0)');
  g.addColorStop(1, 'rgba(0,0,0,0.7)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, W, H);
  return canvas;
}

// ---------- drawing pieces ----------

function drawPeople(ctx, f) {
  if (!f.mask || !f.person || !(f.personArea > 0.002)) return;
  const { W, H } = f;
  // people sit slightly brighter than the background
  ctx.save();
  ctx.filter = 'grayscale(1) brightness(0.62) contrast(1.15)';
  ctx.globalAlpha = 0.85;
  ctx.drawImage(f.person, 0, 0, W, H);
  ctx.restore();

  // rim = blurred mask minus mask, tinted accent
  rimCtx.globalCompositeOperation = 'source-over';
  rimCtx.clearRect(0, 0, RW, RH);
  rimCtx.filter = 'blur(3px)';
  rimCtx.drawImage(f.mask, 0, 0, RW, RH);
  rimCtx.filter = 'none';
  rimCtx.globalCompositeOperation = 'destination-out';
  rimCtx.drawImage(f.mask, 0, 0, RW, RH);
  rimCtx.globalCompositeOperation = 'source-in';
  rimCtx.fillStyle = acc(1);
  rimCtx.fillRect(0, 0, RW, RH);
  rimCtx.globalCompositeOperation = 'source-over';

  ctx.save();
  ctx.globalCompositeOperation = 'lighter';
  ctx.globalAlpha = 0.55;
  ctx.filter = 'blur(6px)';
  ctx.drawImage(rim, 0, 0, W, H);
  ctx.filter = 'none';
  ctx.globalAlpha = 0.95;
  ctx.drawImage(rim, 0, 0, W, H);
  ctx.restore();
}

function drawScan(ctx, f) {
  const { W, H, t } = f;
  const period = 7;
  const y = ((t % period) / period) * (H + 200) - 100;
  ctx.save();
  const g = ctx.createLinearGradient(0, y - 110, 0, y);
  g.addColorStop(0, acc(0));
  g.addColorStop(1, acc(0.07));
  ctx.fillStyle = g;
  ctx.fillRect(0, y - 110, W, 110);
  ctx.fillStyle = acc(0.35);
  ctx.fillRect(0, y, W, 1);
  ctx.fillStyle = wht(0.12);
  ctx.fillRect(0, y + 1, W, 1);
  ctx.restore();
}

function brackets(ctx, x, y, w, h, L) {
  ctx.beginPath();
  ctx.moveTo(x, y + L); ctx.lineTo(x, y); ctx.lineTo(x + L, y);
  ctx.moveTo(x + w - L, y); ctx.lineTo(x + w, y); ctx.lineTo(x + w, y + L);
  ctx.moveTo(x + w, y + h - L); ctx.lineTo(x + w, y + h); ctx.lineTo(x + w - L, y + h);
  ctx.moveTo(x + L, y + h); ctx.lineTo(x, y + h); ctx.lineTo(x, y + h - L);
  ctx.stroke();
}

function drawChip(ctx, b, x, y, a, W) {
  const label = String(b.label || 'object').toUpperCase();
  const pct = `${Math.round(clamp(b.sScore, 0, 1) * 100)}%`;
  ctx.save();
  ctx.font = `500 13px ${MONO}`;
  setSpacing(ctx, 1.5);
  ctx.textBaseline = 'middle';
  const lw = ctx.measureText(label).width;
  const pw = ctx.measureText(pct).width;
  const gap = 12;
  const cw = Math.ceil(14 + lw + gap + pw + 12);
  const ch = 24;
  let cx = clamp(x, 6, W - cw - 6);
  let cy = y - ch - 7;
  if (cy < 6) cy = y + 7;
  ctx.globalAlpha = a;
  ctx.fillStyle = 'rgba(8,10,13,0.74)';
  rrect(ctx, cx, cy, cw, ch, 4);
  ctx.fill();
  ctx.strokeStyle = wht(0.07);
  ctx.lineWidth = 1;
  ctx.stroke();
  ctx.fillStyle = acc(1);
  rrect(ctx, cx, cy, 3, ch, [4, 0, 0, 4]);
  ctx.fill();
  ctx.fillStyle = wht(0.95);
  ctx.fillText(label, cx + 14, cy + ch / 2 + 0.5);
  ctx.fillStyle = wht(0.5);
  ctx.fillText(pct, cx + 14 + lw + gap, cy + ch / 2 + 0.5);
  ctx.restore();
}

function drawBox(ctx, f, b, a) {
  const { t, W } = f;
  const age = t - b.born;
  const lockP = clamp(age / LOCK_TIME, 0, 1);
  const grow = 1 + 0.22 * (1 - easeOut(lockP));
  const cx = b.x + b.w / 2, cy = b.y + b.h / 2;
  const w = b.w * grow, h = b.h * grow;
  const x = cx - w / 2, y = cy - h / 2;
  const L = clamp(Math.min(b.w, b.h) * 0.2, 10, 34);
  const settle = age > LOCK_TIME && age < LOCK_TIME + 0.25 ? 1 - (age - LOCK_TIME) / 0.25 : 0;

  // colour pop: original pixels inside the box (wipes in with the lock-on scan)
  if (popA > 0.01) {
    const revealH = b.h * easeInOut(lockP);
    if (revealH > 1) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(b.x, b.y, b.w, revealH);
      ctx.clip();
      ctx.globalAlpha = a * popA;
      ctx.drawImage(f.cam, 0, 0, f.W, f.H);
      ctx.restore();
    }
  }

  // lock-on scanline
  if (lockP < 1) {
    const sy = b.y + b.h * easeInOut(lockP);
    ctx.save();
    ctx.beginPath();
    ctx.rect(b.x, b.y, b.w, b.h);
    ctx.clip();
    const g = ctx.createLinearGradient(0, sy - 40, 0, sy);
    g.addColorStop(0, acc(0));
    g.addColorStop(1, acc(0.3 * a));
    ctx.fillStyle = g;
    ctx.fillRect(b.x, sy - 40, b.w, 40);
    ctx.fillStyle = acc(0.95 * a);
    ctx.fillRect(b.x, sy - 1, b.w, 2);
    ctx.restore();
  }

  // corner brackets
  ctx.save();
  ctx.globalAlpha = a * (0.55 + 0.45 * lockP);
  ctx.strokeStyle = acc(1);
  ctx.lineWidth = 2 + settle;
  ctx.lineCap = 'square';
  ctx.shadowColor = acc(0.9);
  ctx.shadowBlur = 10 + 10 * settle;
  brackets(ctx, Math.round(x) + 0.5, Math.round(y) + 0.5, Math.round(w), Math.round(h), L);
  ctx.restore();

  // LOCK tick
  if (age > LOCK_TIME * 0.75 && age < 1.4) {
    const la = clamp((age - LOCK_TIME * 0.75) / 0.12, 0, 1) * clamp((1.4 - age) / 0.35, 0, 1) * a;
    ctx.save();
    ctx.globalAlpha = la;
    ctx.font = `600 10px ${MONO}`;
    setSpacing(ctx, 2);
    ctx.textBaseline = 'middle';
    const tw = ctx.measureText('LOCK').width;
    const tx = b.x + b.w - tw - 10, ty = b.y + 14;
    ctx.strokeStyle = acc(1);
    ctx.lineWidth = 1.6;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(tx - 15, ty);
    ctx.lineTo(tx - 11.5, ty + 3.5);
    ctx.lineTo(tx - 5, ty - 3.5);
    ctx.stroke();
    ctx.fillStyle = acc(1);
    ctx.fillText('LOCK', tx, ty + 0.5);
    ctx.restore();
  }
}

function updateInventory(f, alive) {
  const { t, dt } = f;
  const counts = new Map();
  for (const b of alive) counts.set(b.label, (counts.get(b.label) || 0) + 1);
  for (const [label, n] of counts) {
    let r = inv.get(label);
    if (!r) { r = { label, n, a: 0, y: -1, bumpT: t }; inv.set(label, r); }
    else if (r.n !== n) { r.n = n; r.bumpT = t; }
  }
  for (const r of inv.values()) if (!counts.has(r.label)) r.n = 0;
  const rows = [...inv.values()].sort((p, q) => (q.n - p.n) || p.label.localeCompare(q.label));
  const k = 1 - Math.exp(-dt * 12);
  let shown = 0;
  rows.forEach((r, i) => {
    const vis = r.n > 0 && i < MAX_ROWS;
    if (vis) shown++;
    r.a += ((vis ? 1 : 0) - r.a) * k;
    const ty = i;
    r.y = r.y < 0 ? ty : r.y + (ty - r.y) * k;
    if (!vis && r.a < 0.02) inv.delete(r.label);
  });
  return { rows, shown };
}

function drawInventory(ctx, f, rows, shown) {
  const { H, t, dt } = f;
  const k = 1 - Math.exp(-dt * 10);
  panelA += ((shown > 0 ? 1 : 0) - panelA) * k;
  const targetH = 40 + Math.max(shown, 1) * 24 + 8;
  panelH = panelH === 0 ? targetH : panelH + (targetH - panelH) * k;
  if (panelA < 0.01) return;

  const pw = 232, px = 28, py = H - 28 - panelH;
  ctx.save();
  ctx.globalAlpha = panelA;
  ctx.fillStyle = 'rgba(8,10,13,0.62)';
  rrect(ctx, px, py, pw, panelH, 6);
  ctx.fill();
  ctx.strokeStyle = wht(0.08);
  ctx.lineWidth = 1;
  ctx.stroke();

  ctx.textBaseline = 'middle';
  ctx.font = `600 10px ${MONO}`;
  setSpacing(ctx, 3);
  ctx.fillStyle = wht(0.45);
  ctx.fillText('IN VIEW', px + 16, py + 20);
  const total = rows.reduce((s, r) => s + r.n, 0);
  ctx.textAlign = 'right';
  ctx.fillStyle = acc(0.9);
  ctx.fillText(String(total).padStart(2, '0'), px + pw - 14, py + 20);
  ctx.textAlign = 'left';
  ctx.fillStyle = wht(0.08);
  ctx.fillRect(px + 16, py + 33, pw - 32, 1);

  ctx.save();
  ctx.beginPath();
  ctx.rect(px, py + 34, pw, panelH - 34);
  ctx.clip();
  for (const r of rows) {
    if (r.a < 0.01 || r.y > MAX_ROWS) continue;
    const ry = py + 40 + r.y * 24 + 12;
    ctx.globalAlpha = panelA * r.a;
    ctx.font = `500 12px ${MONO}`;
    setSpacing(ctx, 1.5);
    ctx.fillStyle = wht(0.85);
    let name = r.label.toUpperCase();
    if (name.length > 16) name = name.slice(0, 15) + '.';
    ctx.fillText(name, px + 16, ry);
    // count with a bump when it changes
    const bp = clamp((t - r.bumpT) / 0.45, 0, 1);
    const s = 1 + 0.35 * (1 - easeOut(bp));
    const cx = px + pw - 16;
    ctx.save();
    ctx.translate(cx, ry);
    ctx.scale(s, s);
    ctx.textAlign = 'right';
    ctx.font = `600 12px ${MONO}`;
    ctx.fillStyle = bp < 1 ? acc(1) : wht(0.9);
    if (bp < 1) { ctx.shadowColor = acc(0.8); ctx.shadowBlur = 10 * (1 - bp); }
    ctx.fillText(`×${Math.max(r.n, 0)}`, 0, 0.5);
    ctx.restore();
  }
  ctx.restore();
  ctx.restore();
}

function drawReticle(ctx, f) {
  const { W, H, t } = f;
  const cx = W / 2, cy = H / 2;
  ctx.save();
  ctx.globalAlpha = 0.4 * emptyA;
  ctx.lineCap = 'round';
  // outer ring
  ctx.strokeStyle = wht(0.35);
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.arc(cx, cy, 64, 0, Math.PI * 2);
  ctx.stroke();
  // rotating arcs
  ctx.strokeStyle = acc(1);
  ctx.lineWidth = 2;
  const rot = t * 0.7;
  for (let i = 0; i < 4; i++) {
    const a0 = rot + (i * Math.PI) / 2;
    ctx.beginPath();
    ctx.arc(cx, cy, 78, a0, a0 + 0.55);
    ctx.stroke();
  }
  // counter-rotating inner ticks
  ctx.strokeStyle = wht(0.6);
  ctx.lineWidth = 1.5;
  for (let i = 0; i < 12; i++) {
    const a = -t * 0.35 + (i * Math.PI) / 6;
    const r0 = i % 3 === 0 ? 44 : 50;
    ctx.beginPath();
    ctx.moveTo(cx + Math.cos(a) * r0, cy + Math.sin(a) * r0);
    ctx.lineTo(cx + Math.cos(a) * 56, cy + Math.sin(a) * 56);
    ctx.stroke();
  }
  // centre cross
  ctx.strokeStyle = wht(0.7);
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(cx - 7, cy); ctx.lineTo(cx + 7, cy);
  ctx.moveTo(cx, cy - 7); ctx.lineTo(cx, cy + 7);
  ctx.stroke();
  // label
  ctx.font = `500 12px ${MONO}`;
  setSpacing(ctx, 5);
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = wht(0.9);
  ctx.fillText('SCANNING', cx + 2.5, cy + 112);
  const dots = Math.floor(t * 2.5) % 4;
  ctx.fillStyle = acc(1);
  for (let i = 0; i < 3; i++) {
    ctx.globalAlpha = 0.4 * emptyA * (i < dots ? 1 : 0.25);
    ctx.beginPath();
    ctx.arc(cx - 8 + i * 8, cy + 132, 1.8, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();
}

// ---------- effect ----------

export default {
  id: 'xray',
  name: 'Machine Sight',
  tagline: 'See the world the way the AI does',
  concept: 'Object detection (EfficientDet-Lite0, 80 COCO classes) + tracking',
  controls: [
    { key: 'Space', label: 'Colour pop on / off' },
  ],
  needs: { segment: true, objects: true, hands: false },

  enter(a) {
    api = a;
    accentRGB = parseColor((a && a.accent) || '#78c8ff');
    boxes = new Map();
    inv = new Map();
    pop = true; popA = 1;
    emptyA = 0; panelA = 0; panelH = 0;
    ({ canvas: rim, ctx: rimCtx } = makeCanvas(RW, RH));
    deco = null;
  },

  exit() {
    boxes = new Map();
    inv = new Map();
    rim = null; rimCtx = null; deco = null;
  },

  render(f) {
    const { ctx, W, H, t } = f;
    const dt = clamp(f.dt || 1 / 60, 0, 0.1);
    if (!rim) ({ canvas: rim, ctx: rimCtx } = makeCanvas(RW, RH));
    if (!deco || deco.width !== W || deco.height !== H) deco = buildDeco(W, H);

    ctx.save();
    ctx.globalCompositeOperation = 'source-over';
    ctx.globalAlpha = 1;
    ctx.filter = 'none';
    ctx.fillStyle = '#000';
    ctx.fillRect(0, 0, W, H);

    // 1. the grey world
    ctx.filter = 'grayscale(1) brightness(0.45) contrast(1.2)';
    ctx.drawImage(f.cam, 0, 0, W, H);
    ctx.filter = 'none';

    // 2. people with an accent rim
    drawPeople(ctx, f);

    // 3. grid, vignette, slow scan
    ctx.drawImage(deco, 0, 0);
    drawScan(ctx, f);

    // 4. track + smooth boxes
    const k = 1 - Math.pow(1 - LERP, dt * 60);
    const seen = new Set();
    const objs = Array.isArray(f.objects) ? f.objects : [];
    objs.forEach((o, i) => {
      if (!o || !(o.w > 2) || !(o.h > 2)) return;
      const id = o.id != null ? o.id : `${o.label}#${i}`;
      seen.add(id);
      let b = boxes.get(id);
      if (!b) {
        b = { id, x: o.x, y: o.y, w: o.w, h: o.h, label: o.label, sScore: o.score || 0, born: t, last: t };
        boxes.set(id, b);
      } else {
        b.x += (o.x - b.x) * k; b.y += (o.y - b.y) * k;
        b.w += (o.w - b.w) * k; b.h += (o.h - b.h) * k;
        b.sScore += ((o.score || 0) - b.sScore) * k;
        b.label = o.label;
        b.last = t;
      }
    });
    const drawList = [];
    for (const [id, b] of boxes) {
      const gone = t - b.last;
      if (!seen.has(id) && gone > FADE_OUT) { boxes.delete(id); continue; }
      const aIn = clamp((t - b.born) / 0.15, 0, 1);
      const aOut = seen.has(id) ? 1 : clamp(1 - gone / FADE_OUT, 0, 1);
      drawList.push({ b, a: aIn * aOut });
    }
    drawList.sort((p, q) => q.b.w * q.b.h - p.b.w * p.b.h);

    popA += ((pop ? 1 : 0) - popA) * (1 - Math.exp(-dt * 10));

    // 5. boxes, then chips on top
    for (const d of drawList) drawBox(ctx, f, d.b, d.a);
    for (const d of drawList) {
      const lockP = clamp((t - d.b.born) / LOCK_TIME, 0, 1);
      drawChip(ctx, d.b, d.b.x, d.b.y, d.a * (0.3 + 0.7 * easeOut(lockP)), W);
    }

    // 6. inventory (counts boxes still alive, which smooths detector flicker)
    const { rows, shown } = updateInventory({ t, dt }, drawList.map((d) => d.b));
    drawInventory(ctx, { H, t, dt }, rows, shown);

    // 7. empty state
    emptyA += ((drawList.length === 0 ? 1 : 0) - emptyA) * (1 - Math.exp(-dt * 3));
    if (emptyA > 0.01) drawReticle(ctx, f);

    ctx.restore();
  },

  key(code) {
    if (code === 'Space') {
      pop = !pop;
      if (api && api.toast) api.toast(pop ? 'Colour pop on' : 'Colour pop off', 900);
    }
  },
};

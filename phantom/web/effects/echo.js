// PHANTOM effect: Time Echo
// Chronophotography from person segmentation: a ring buffer of recent person cutouts,
// recoloured by age (cold cyan -> violet) and stacked behind the live person.

const N = 24;                 // echoes kept
const HW = 640, HH = 360;     // half-res storage
const GW = 320, GH = 180;     // glow (bloom) buffer
const COOLDOWN = 0.4;         // s, gesture/key debounce
const MODES = ['Trail', 'Strobe', 'Freeze-frame'];
const TRAIL = 0, STROBE = 1, FREEZE = 2;

const CYAN = [70, 225, 255];
const VIOLET = [140, 90, 255];

let api = null;
let slots = [];               // {canvas, ctx, seq, has, bx, by, bw, bh}
let head = 0;                 // next write index
let count = 0;
let seq = 0;
let frameNo = 0;
let mode = TRAIL;
let dirty = true;             // acc/glow need rebuilding
let visible = 0;              // echoes drawn in the last rebuild
let tmp = null, acc = null, glow = null, vignette = null;
let lastAction = -10;

function rgba(c, a) { return `rgba(${c[0]},${c[1]},${c[2]},${a})`; }
function mix(a, b, k) {
  return [
    Math.round(a[0] + (b[0] - a[0]) * k),
    Math.round(a[1] + (b[1] - a[1]) * k),
    Math.round(a[2] + (b[2] - a[2]) * k),
  ];
}

// Precomputed per-age colour strings so the rebuild loop does not build strings.
const TINT_TRAIL = [], TINT_STROBE = [], LIFT = [];
for (let k = 0; k < N; k++) {
  const c = mix(CYAN, VIOLET, k / (N - 1));
  TINT_TRAIL.push(rgba(c, 0.92));
  TINT_STROBE.push(rgba(c, 0.5));
  LIFT.push(rgba(c, 0.28));
}

function record(f) {
  const s = slots[head];
  const c = s.ctx;
  c.clearRect(0, 0, HW, HH);
  if (f.person && f.personArea > 0.003) {
    c.drawImage(f.person, 0, 0, f.W, f.H, 0, 0, HW, HH);
    s.has = true;
    const sx = HW / f.W, sy = HH / f.H;
    const b = f.personBox;
    if (b) {
      const x = Math.max(0, Math.floor(b.x * sx) - 6);
      const y = Math.max(0, Math.floor(b.y * sy) - 6);
      const x2 = Math.min(HW, Math.ceil((b.x + b.w) * sx) + 6);
      const y2 = Math.min(HH, Math.ceil((b.y + b.h) * sy) + 6);
      s.bx = x; s.by = y; s.bw = Math.max(1, x2 - x); s.bh = Math.max(1, y2 - y);
    } else {
      s.bx = 0; s.by = 0; s.bw = HW; s.bh = HH;
    }
  } else {
    s.has = false;
  }
  s.seq = ++seq;
  head = (head + 1) % N;
  if (count < N) count++;
  dirty = true;
}

// Recolour every echo by its age and stack them oldest -> newest into `acc`,
// then make a soft bloom copy in `glow`. Only runs when the buffer changed.
function rebuild() {
  const a = acc.ctx, t = tmp.ctx;
  a.globalAlpha = 1;
  a.globalCompositeOperation = 'source-over';
  a.clearRect(0, 0, HW, HH);
  visible = 0;

  for (let k = count - 1; k >= 0; k--) {          // k = age in echoes, oldest first
    const s = slots[(head - 1 - k + N * 2) % N];
    if (!s.has) continue;
    if (mode === STROBE && s.seq % 4 !== 0) continue;

    const u = 1 - k / (N - 1);                      // 1 = newest, 0 = oldest
    const alpha = mode === STROBE
      ? 0.14 + 0.62 * Math.pow(u, 1.2)
      : 0.05 + 0.55 * Math.pow(u, 1.5);
    const { bx, by, bw, bh } = s;

    // Tint on the half-res temp canvas: keep the person's luminance, swap its colour.
    t.globalAlpha = 1;
    t.globalCompositeOperation = 'source-over';
    t.clearRect(bx, by, bw, bh);
    t.drawImage(s.canvas, bx, by, bw, bh, bx, by, bw, bh);
    t.globalCompositeOperation = 'color';
    t.fillStyle = mode === STROBE ? TINT_STROBE[k] : TINT_TRAIL[k];
    t.fillRect(bx, by, bw, bh);
    t.globalCompositeOperation = 'screen';
    t.fillStyle = LIFT[k];
    t.fillRect(bx, by, bw, bh);
    t.globalCompositeOperation = 'destination-in';  // restore the person's alpha
    t.drawImage(s.canvas, bx, by, bw, bh, bx, by, bw, bh);

    a.globalAlpha = alpha;
    a.drawImage(tmp.canvas, bx, by, bw, bh, bx, by, bw, bh);
    visible++;
  }
  t.globalCompositeOperation = 'source-over';
  a.globalAlpha = 1;

  const g = glow.ctx;
  g.clearRect(0, 0, GW, GH);
  g.drawImage(acc.canvas, 0, 0, HW, HH, 0, 0, GW, GH);
  dirty = false;
}

function clearBuffer() {
  for (const s of slots) { s.has = false; s.ctx.clearRect(0, 0, HW, HH); }
  head = 0; count = 0;
  dirty = true;
}

let lastClear = -10;
function act(f) {
  if (f.t - lastAction < COOLDOWN) return false;
  lastAction = f.t;
  return true;
}

function cycleMode(f) {
  if (!act(f)) return;
  mode = (mode + 1) % MODES.length;
  dirty = true;
  if (api) api.toast(MODES[mode], 1100);
}

function clearAll(f) {
  if (f.t - lastClear < COOLDOWN) return;
  lastClear = f.t;
  clearBuffer();
  if (mode === FREEZE) {
    mode = TRAIL;
    if (api) api.toast('Cleared · Trail', 1100);
  } else if (api) {
    api.toast('Cleared', 900);
  }
}

function makeVignette() {
  const v = api.makeCanvas(256, 144);
  const g = v.ctx.createRadialGradient(128, 72, 40, 128, 72, 150);
  g.addColorStop(0, 'rgba(0,0,0,0)');
  g.addColorStop(0.7, 'rgba(0,0,0,0.2)');
  g.addColorStop(1, 'rgba(0,0,0,0.6)');
  v.ctx.fillStyle = g;
  v.ctx.fillRect(0, 0, 256, 144);
  return v;
}

export default {
  id: 'echo',
  name: 'Time Echo',
  tagline: 'Leave yourself behind.',
  concept: 'Segmentation over time — chronophotography',
  controls: [
    { gesture: 'Victory', label: 'Next mode: Trail / Strobe / Freeze' },
    { gesture: 'Closed_Fist', label: 'Clear the echoes' },
    { key: 'Space', label: 'Next mode' },
    { key: 'KeyC', label: 'Clear the echoes' },
  ],
  needs: { segment: true, objects: false, hands: true },

  enter(a) {
    api = a;
    slots = [];
    for (let i = 0; i < N; i++) {
      const c = api.makeCanvas(HW, HH);
      slots.push({ canvas: c.canvas, ctx: c.ctx, seq: 0, has: false, bx: 0, by: 0, bw: HW, bh: HH });
    }
    tmp = api.makeCanvas(HW, HH);
    acc = api.makeCanvas(HW, HH);
    glow = api.makeCanvas(GW, GH);
    glow.ctx.filter = 'blur(4px)';   // small canvas, so the blur is cheap; reads as a 16px bloom
    vignette = makeVignette();
    head = 0; count = 0; seq = 0; frameNo = 0;
    mode = TRAIL;
    dirty = true;
    visible = 0;
    lastAction = -10;
    lastClear = -10;
  },

  exit() {
    const free = (c) => { if (c && c.canvas) { c.canvas.width = 0; c.canvas.height = 0; } };
    slots.forEach(free);
    free(tmp); free(acc); free(glow); free(vignette);
    slots = [];
    tmp = acc = glow = vignette = null;
    count = 0; head = 0;
    api = null;
  },

  render(f) {
    const { ctx, W, H, t } = f;

    // Record every 2nd frame unless frozen.
    frameNo++;
    if (mode !== FREEZE && (frameNo & 1) === 0) record(f);
    if (dirty) rebuild();

    ctx.save();
    ctx.globalAlpha = 1;
    ctx.globalCompositeOperation = 'source-over';
    ctx.filter = 'none';

    // Background: the learned empty plate, darkened.
    ctx.drawImage(f.plate, 0, 0, W, H);
    ctx.fillStyle = 'rgba(0,0,0,0.35)';
    ctx.fillRect(0, 0, W, H);

    if (visible > 0) {
      // Frozen trail shimmers gently so it reads as "held in time".
      const hold = mode === FREEZE ? 0.86 + 0.14 * Math.sin(t * 3.2) : 1;

      // Bloom underneath + over: gives a halo even when you stand still.
      ctx.globalCompositeOperation = 'lighter';
      ctx.globalAlpha = (mode === STROBE ? 0.22 : 0.4) * hold;
      ctx.drawImage(glow.canvas, 0, 0, GW, GH, 0, 0, W, H);

      ctx.globalCompositeOperation = 'source-over';
      ctx.globalAlpha = hold;
      ctx.drawImage(acc.canvas, 0, 0, HW, HH, 0, 0, W, H);

      ctx.globalCompositeOperation = 'lighter';
      ctx.globalAlpha = (mode === STROBE ? 0.12 : 0.22) * hold;
      ctx.drawImage(glow.canvas, 0, 0, GW, GH, 0, 0, W, H);
      ctx.globalCompositeOperation = 'source-over';
    }

    // The live you, full opacity, in front of every echo.
    ctx.globalAlpha = 1;
    if (f.person) ctx.drawImage(f.person, 0, 0, W, H);

    // Cinematic vignette.
    ctx.drawImage(vignette.canvas, 0, 0, W, H);

    // Empty state.
    if (visible === 0 && f.personArea < 0.01) {
      ctx.globalAlpha = 0.5 + 0.12 * Math.sin(t * 2);
      ctx.font = '500 15px system-ui, -apple-system, "Segoe UI", sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'alphabetic';
      if ('letterSpacing' in ctx) ctx.letterSpacing = '2px';
      ctx.shadowColor = 'rgba(0,0,0,0.7)';
      ctx.shadowBlur = 10;
      ctx.fillStyle = '#ffffff';
      ctx.fillText('Step into the frame, then move', W / 2, H - 56);
    }

    ctx.restore();
  },

  gesture(name, hand, f) {
    if (name === 'Victory') cycleMode(f);
    else if (name === 'Closed_Fist') clearAll(f);
  },

  key(code, f) {
    if (code === 'Space') cycleMode(f);
    else if (code === 'KeyC') clearAll(f);
  },
};

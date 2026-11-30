// PHANTOM effect: Invisibility Cloak.
// The person is replaced by the learned empty background (the "plate"), with a
// heat-haze band and a faint chromatic shimmer along their outline so the
// audience can still sense a ghost moving. Cloaking and uncloaking play as a
// scanning dissolve with a bright front line and drifting embers.

const GW = 320, GH = 180;   // dissolve field grid (per-pixel JS lives here)
const HW = 640, HH = 360;   // half-res work size for mask / edge compositing
const QW = 320, QH = 180;   // quarter-res bloom buffer
const DUR = 0.8;            // seconds for a full cloak / uncloak
const GHOST_DUR = 0.45;     // seconds to fade between ghost and full cloak
const SOFT = 8;             // px, softness of the dissolve edge
const STRIPS = 45;          // heat-haze strips
const MAXP = 240;           // particle pool size
const TOGGLE_COOLDOWN = 350; // ms, stops two hands double-toggling

const HINT_LEARN = 'Step out of frame for 2 seconds so I can learn the room — or press B';
const HINT_EMPTY = 'Step into the frame';

let api = null;
let S = null;

function clamp01(v) { return v < 0 ? 0 : v > 1 ? 1 : v; }
function ease(c) { return c < 0.5 ? 4 * c * c * c : 1 - Math.pow(-2 * c + 2, 3) / 2; }

// Tileable 2-octave value noise in -1..1, size w*h.
function makeNoise(w, h) {
  const out = new Float32Array(w * h);
  const octaves = [[6, 0.65], [16, 0.35]]; // [lattice cells across width, weight]
  for (const [lw, weight] of octaves) {
    const lh = Math.max(2, Math.round(lw * h / w));
    const lat = new Float32Array(lw * lh);
    for (let i = 0; i < lat.length; i++) lat[i] = Math.random();
    for (let y = 0; y < h; y++) {
      const fy = (y / h) * lh, iy = Math.floor(fy), ty = fy - iy;
      const sy = ty * ty * (3 - 2 * ty);
      const y0 = iy % lh, y1 = (iy + 1) % lh;
      for (let x = 0; x < w; x++) {
        const fx = (x / w) * lw, ix = Math.floor(fx), tx = fx - ix;
        const sx = tx * tx * (3 - 2 * tx);
        const x0 = ix % lw, x1 = (ix + 1) % lw;
        const a = lat[y0 * lw + x0], b = lat[y0 * lw + x1];
        const c = lat[y1 * lw + x0], d = lat[y1 * lw + x1];
        const top = a + (b - a) * sx, bot = c + (d - c) * sx;
        out[y * w + x] += (top + (bot - top) * sy) * weight;
      }
    }
  }
  let mn = Infinity, mx = -Infinity;
  for (let i = 0; i < out.length; i++) { if (out[i] < mn) mn = out[i]; if (out[i] > mx) mx = out[i]; }
  const span = mx - mn || 1;
  for (let i = 0; i < out.length; i++) out[i] = ((out[i] - mn) / span) * 2 - 1;
  return out;
}

function makeImage(ctx, w, h) {
  const img = ctx.createImageData(w, h);
  const d = img.data;
  for (let i = 0; i < d.length; i += 4) { d[i] = 255; d[i + 1] = 255; d[i + 2] = 255; d[i + 3] = 0; }
  return img;
}

// Fill the dissolve field (alpha = cloaked) and the front-line field (alpha = glow).
function computeField(s, front, amp, t) {
  const dA = s.dImg.data, fA = s.fImg.data, nz = s.noise, cr = s.colRip;
  const cell = 720 / GH;
  const scroll = Math.floor(t * 9) % GW;
  for (let gx = 0; gx < GW; gx++) {
    cr[gx] = Math.sin(gx * 0.085 + t * 6.5) * 0.16 + Math.sin(gx * 0.031 - t * 2.2) * 0.12;
  }
  for (let gy = 0; gy < GH; gy++) {
    const y = (gy + 0.5) * cell;
    const row = gy * GW;
    for (let gx = 0; gx < GW; gx++) {
      let ix = gx + scroll; if (ix >= GW) ix -= GW;
      const d = front + (nz[row + ix] + cr[gx]) * amp - y; // > 0 means cloaked
      const p = ((row + gx) << 2) + 3;
      dA[p] = clamp01(d / SOFT + 0.5) * 255;
      let b;
      if (d >= 0) {
        const core = 1 - d / 6;           // thin hot line at the front
        const trail = 0.4 * (1 - d / 52); // energy wash on the cloaked side
        b = core > trail ? core : trail;
      } else {
        b = 1 + d / 5;                    // sharp fall-off on the visible side
      }
      fA[p] = b > 0 ? b * 255 : 0;
    }
  }
  s.scroll = scroll;
}

function frontYAt(s, x) {
  const gx = Math.min(GW - 1, Math.max(0, (x / 4) | 0));
  const gy = Math.min(GH - 1, Math.max(0, (s.front / 4) | 0));
  let ix = gx + s.scroll; if (ix >= GW) ix -= GW;
  return s.front + (s.noise[gy * GW + ix] + s.colRip[gx]) * s.amp;
}

function spawnParticles(s, f, count) {
  const md = f.maskData, mw = f.mw, mh = f.mh, box = f.personBox;
  if (!md || !mw || !mh || !box) return;
  for (let k = 0; k < count; k++) {
    const x = box.x + Math.random() * box.w;
    const y = frontYAt(s, x) + (Math.random() - 0.5) * 6;
    const mx = (x / f.W * mw) | 0, my = (y / f.H * mh) | 0;
    if (mx < 0 || my < 0 || mx >= mw || my >= mh) continue;
    if (md[my * mw + mx] < 0.5) continue;
    const i = s.pNext; s.pNext = (s.pNext + 1) % MAXP;
    s.px[i] = x; s.py[i] = y;
    s.pvx[i] = (Math.random() - 0.5) * 50;
    s.pvy[i] = -(18 + Math.random() * 70);
    const life = 0.45 + Math.random() * 0.6;
    s.plife[i] = life; s.pmax[i] = life;
    s.psize[i] = 1.4 + Math.random() * 1.8;
  }
}

function drawParticles(s, ctx, dt) {
  let any = false;
  for (let i = 0; i < MAXP; i++) {
    if (s.plife[i] <= 0) continue;
    s.plife[i] -= dt;
    if (s.plife[i] <= 0) continue;
    s.pvy[i] -= 22 * dt;
    s.pvx[i] *= 0.985;
    s.px[i] += s.pvx[i] * dt;
    s.py[i] += s.pvy[i] * dt;
    if (!any) {
      any = true;
      ctx.globalCompositeOperation = 'lighter';
      ctx.fillStyle = 'rgb(175,240,255)';
    }
    const k = s.plife[i] / s.pmax[i];
    ctx.globalAlpha = k * k * 0.95;
    const sz = s.psize[i];
    ctx.fillRect(s.px[i] - sz * 0.5, s.py[i] - sz * 0.5, sz, sz);
  }
  ctx.globalAlpha = 1;
  ctx.globalCompositeOperation = 'source-over';
}

function drawHint(s, ctx, W, H, text, strength, progress) {
  ctx.font = '300 15px Inter, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif';
  ctx.letterSpacing = '1.5px';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  let tw = s.textW.get(text);
  if (tw === undefined) { tw = ctx.measureText(text).width; s.textW.set(text, tw); }
  const padX = 22, h = 38;
  const x = Math.round(W / 2 - tw / 2 - padX), y = Math.round(H - 56 - h / 2);
  const w = Math.round(tw + padX * 2);
  ctx.globalAlpha = strength;
  ctx.fillStyle = 'rgba(8,10,14,0.42)';
  ctx.beginPath();
  if (ctx.roundRect) ctx.roundRect(x, y, w, h, h / 2); else ctx.rect(x, y, w, h);
  ctx.fill();
  ctx.fillStyle = 'rgba(255,255,255,0.62)';
  ctx.fillText(text, W / 2, y + h / 2 + 0.5);
  if (progress >= 0) {
    // Thin line that fills as the room is learned.
    const lx = x + padX, lw = w - padX * 2;
    ctx.fillStyle = 'rgba(255,255,255,0.10)';
    ctx.fillRect(lx, y + h - 7, lw, 1);
    ctx.fillStyle = 'rgba(120,230,255,0.70)';
    ctx.fillRect(lx, y + h - 7, lw * clamp01(progress), 1);
  }
  ctx.letterSpacing = '0px';
  ctx.globalAlpha = 1;
}

function cloakPass(s, f, e, transitioning) {
  const ctx = f.ctx, W = f.W, H = f.H, t = f.t;
  const box = f.personBox;

  // 1. Dissolve field (only while a transition is running).
  if (transitioning) {
    const top = box ? box.y : 0, bot = box ? box.y + box.h : H;
    const span = Math.max(40, bot - top);
    const amp = Math.min(60, Math.max(24, span * 0.12));
    const start = top - amp * 1.3 - SOFT - 6;
    const end = bot + amp * 1.3 + SOFT + 6;
    s.front = start + (end - start) * e;
    s.amp = amp;
    computeField(s, s.front, amp, t);
    s.D.ctx.putImageData(s.dImg, 0, 0);
    s.F.ctx.putImageData(s.fImg, 0, 0);
  }

  // 2. A = cloaked part of the person (mask drawn twice to firm up soft edges).
  const a = s.A.ctx;
  a.globalCompositeOperation = 'source-over';
  a.clearRect(0, 0, HW, HH);
  a.drawImage(f.mask, 0, 0, HW, HH);
  a.drawImage(f.mask, 0, 0, HW, HH);
  if (transitioning) {
    a.globalCompositeOperation = 'destination-in';
    a.drawImage(s.D.canvas, 0, 0, HW, HH);
    a.globalCompositeOperation = 'source-over';
  }

  // 3. B = blurred A (filter #1, half-res). R = B xor A = band straddling the edge.
  const b = s.B.ctx;
  b.clearRect(0, 0, HW, HH);
  b.filter = 'blur(7px)';
  b.drawImage(s.A.canvas, 0, 0);
  b.filter = 'none';
  const r = s.R.ctx;
  r.globalCompositeOperation = 'source-over';
  r.clearRect(0, 0, HW, HH);
  r.drawImage(s.B.canvas, 0, 0);
  r.globalCompositeOperation = 'xor';
  r.drawImage(s.A.canvas, 0, 0);
  r.globalCompositeOperation = 'source-over';
  // B becomes the plate mask M = A over blur(A): slightly dilated so no halo leaks.
  b.drawImage(s.A.canvas, 0, 0);

  // 4. Plate through a faint lens (refraction) inside the cloaked region.
  const p = s.P.ctx;
  p.globalCompositeOperation = 'source-over';
  p.clearRect(0, 0, W, H);
  const cx = box ? box.x + box.w / 2 : W / 2, cy = box ? box.y + box.h / 2 : H / 2;
  const ls = 1.018 + 0.006 * Math.sin(t * 1.9);
  p.drawImage(f.plate, cx - cx * ls, cy - cy * ls, W * ls, H * ls);
  p.globalCompositeOperation = 'destination-in';
  p.drawImage(s.B.canvas, 0, 0, W, H);
  p.globalCompositeOperation = 'source-over';
  ctx.globalAlpha = 1 - 0.25 * s.ghost;
  ctx.drawImage(s.P.canvas, 0, 0);
  ctx.globalAlpha = 1;

  const g = s.G.ctx;

  // 5. Ghost mode: cold blue cast over the see-through body.
  if (s.ghost > 0.01) {
    g.globalCompositeOperation = 'source-over';
    g.clearRect(0, 0, HW, HH);
    g.fillStyle = 'rgb(60,140,255)';
    g.fillRect(0, 0, HW, HH);
    g.globalCompositeOperation = 'destination-in';
    g.drawImage(s.A.canvas, 0, 0);
    g.globalCompositeOperation = 'source-over';
    ctx.globalCompositeOperation = 'screen';
    ctx.globalAlpha = 0.34 * s.ghost;
    ctx.drawImage(s.G.canvas, 0, 0, W, H);
    ctx.globalCompositeOperation = 'source-over';
    ctx.globalAlpha = 1;
  }

  // 6. Heat haze: the live camera, sliced and wobbled, visible only in the edge band.
  const hz = s.Hz.ctx;
  hz.globalCompositeOperation = 'source-over';
  hz.clearRect(0, 0, HW, HH);
  const sh = HH / STRIPS, ssh = H / STRIPS;
  for (let k = 0; k < STRIPS; k++) {
    const dx = Math.sin(k * 0.71 + t * 5.3) * 2.6 + Math.sin(k * 0.23 - t * 2.1) * 1.8;
    hz.drawImage(f.cam, 0, k * ssh, W, ssh, dx, k * sh, HW, sh + 0.5);
  }
  hz.globalCompositeOperation = 'destination-in';
  hz.drawImage(s.R.canvas, 0, 0);
  hz.globalCompositeOperation = 'source-over';
  ctx.globalAlpha = 0.6 + 0.25 * s.ghost;
  ctx.drawImage(s.Hz.canvas, 0, 0, W, H);

  // 7. Chromatic shimmer: the edge band, modulated by scrolling soft stripes,
  //    split into cyan and magenta copies that breathe apart and together.
  g.globalCompositeOperation = 'source-over';
  g.clearRect(0, 0, HW, HH);
  g.drawImage(s.R.canvas, 0, 0);
  g.globalCompositeOperation = 'destination-in';
  const off = (t * 38) % 48;
  g.translate(0, off);
  g.fillStyle = s.stripes;
  g.fillRect(0, -off, HW, HH);
  g.setTransform(1, 0, 0, 1, 0, 0);
  g.globalCompositeOperation = 'source-in';
  g.fillStyle = 'rgb(70,235,255)';
  g.fillRect(0, 0, HW, HH);
  const split = 3 + 1.6 * Math.sin(t * 2.7);
  const glow = 0.24 + 0.08 * Math.sin(t * 3.3) + 0.22 * s.ghost;
  ctx.globalCompositeOperation = 'lighter';
  ctx.globalAlpha = glow;
  ctx.drawImage(s.G.canvas, split, 0, W, H);
  g.fillStyle = 'rgb(255,60,200)';
  g.fillRect(0, 0, HW, HH);
  ctx.globalAlpha = glow * 0.8;
  ctx.drawImage(s.G.canvas, -split, 0, W, H);
  g.globalCompositeOperation = 'source-over';
  ctx.globalCompositeOperation = 'source-over';
  ctx.globalAlpha = 1;

  // 8. Dissolve front: bright line clipped to the body, with bloom (filter #2, quarter-res).
  if (transitioning) {
    g.clearRect(0, 0, HW, HH);
    g.drawImage(f.mask, 0, 0, HW, HH);
    g.globalCompositeOperation = 'destination-in';
    g.drawImage(s.F.canvas, 0, 0, HW, HH);
    g.globalCompositeOperation = 'source-in';
    g.fillStyle = 'rgb(205,250,255)';
    g.fillRect(0, 0, HW, HH);
    g.globalCompositeOperation = 'source-over';

    const q = s.Q.ctx;
    q.clearRect(0, 0, QW, QH);
    q.filter = 'blur(5px)';
    q.drawImage(s.G.canvas, 0, 0, QW, QH);
    q.filter = 'none';

    ctx.globalCompositeOperation = 'lighter';
    ctx.globalAlpha = 1;
    ctx.drawImage(s.Q.canvas, 0, 0, W, H);
    ctx.drawImage(s.Q.canvas, 0, 0, W, H);
    ctx.drawImage(s.G.canvas, 0, 0, W, H);
    ctx.globalCompositeOperation = 'source-over';

    spawnParticles(s, f, 9);
  }
}

function toggleCloak(s) {
  const now = performance.now();
  if (now - s.lastToggle < TOGGLE_COOLDOWN) return;
  s.lastToggle = now;
  s.target = s.target > 0.5 ? 0 : 1;
}

function toggleGhost(s) {
  s.ghostTarget = s.ghostTarget > 0.5 ? 0 : 1;
  if (s.ghostTarget === 1 && s.target === 0) {
    s.target = 1;
    s.lastToggle = performance.now();
  }
  if (api) api.toast(s.ghostTarget === 1 ? 'Ghost mode' : 'Full invisibility', 1100);
}

export default {
  id: 'cloak',
  name: 'Invisibility Cloak',
  tagline: 'Step in. Disappear.',
  concept: 'Person segmentation + learned background plate',
  controls: [
    { gesture: 'Open_Palm', label: 'Vanish / appear' },
    { gesture: 'Victory', label: 'Ghost mode' },
    { gesture: 'Closed_Fist', label: 'Force visible' },
    { key: 'Space', label: 'Vanish / appear' },
    { key: 'KeyG', label: 'Ghost mode' },
    { key: 'KeyB', label: 'Learn the empty room' },
  ],
  needs: { segment: true, objects: false, hands: true },

  enter(a) {
    api = a;
    const mk = (w, h) => a.makeCanvas(w, h);
    const D = mk(GW, GH), F = mk(GW, GH);
    const stripe = mk(8, 48);
    for (let y = 0; y < 48; y++) {
      const v = 0.5 + 0.5 * Math.sin((y / 48) * Math.PI * 2);
      stripe.ctx.fillStyle = `rgba(255,255,255,${(0.3 + 0.7 * v * v).toFixed(3)})`;
      stripe.ctx.fillRect(0, y, 8, 1);
    }
    const A = mk(HW, HH);
    S = {
      target: 0, c: 0, ghost: 0, ghostTarget: 0, lastToggle: 0,
      D, F, A,
      B: mk(HW, HH), R: mk(HW, HH), G: mk(HW, HH), Hz: mk(HW, HH),
      Q: mk(QW, QH), P: mk(1280, 720),
      stripeCanvas: stripe,
      stripes: null,
      dImg: makeImage(D.ctx, GW, GH),
      fImg: makeImage(F.ctx, GW, GH),
      noise: makeNoise(GW, GH),
      colRip: new Float32Array(GW),
      front: 0, amp: 30, scroll: 0,
      px: new Float32Array(MAXP), py: new Float32Array(MAXP),
      pvx: new Float32Array(MAXP), pvy: new Float32Array(MAXP),
      plife: new Float32Array(MAXP), pmax: new Float32Array(MAXP),
      psize: new Float32Array(MAXP), pNext: 0,
      textW: new Map(),
    };
    // The pattern is used on G's context, so create it there.
    S.stripes = S.G.ctx.createPattern(stripe.canvas, 'repeat');
  },

  exit() {
    if (S) {
      for (const k of ['D', 'F', 'A', 'B', 'R', 'G', 'Hz', 'Q', 'P', 'stripeCanvas']) {
        const c = S[k] && S[k].canvas;
        if (c) { c.width = 0; c.height = 0; }
      }
    }
    S = null;
    api = null;
  },

  render(f) {
    const s = S;
    if (!s) return;
    const ctx = f.ctx, W = f.W, H = f.H;
    const dt = Math.min(Math.max(f.dt || 0, 0), 0.1);

    // Advance the cloak and ghost animations.
    const step = dt / DUR;
    if (s.c < s.target) s.c = Math.min(s.target, s.c + step);
    else if (s.c > s.target) s.c = Math.max(s.target, s.c - step);
    const gs = dt / GHOST_DUR;
    if (s.ghost < s.ghostTarget) s.ghost = Math.min(s.ghostTarget, s.ghost + gs);
    else if (s.ghost > s.ghostTarget) s.ghost = Math.max(s.ghostTarget, s.ghost - gs);

    ctx.save();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.globalAlpha = 1;
    ctx.globalCompositeOperation = 'source-over';
    ctx.filter = 'none';

    // Base: the live camera. Cloaked regions are painted over with the plate.
    ctx.drawImage(f.cam, 0, 0, W, H);

    const hasPerson = !!f.mask && f.personArea > 0.003;
    const transitioning = s.c > 0 && s.c < 1;
    if (s.c > 0 && hasPerson) cloakPass(s, f, ease(s.c), transitioning);

    drawParticles(s, ctx, dt);

    if (f.plateCoverage < 0.6) {
      drawHint(s, ctx, W, H, HINT_LEARN, 1, f.plateCoverage / 0.6);
    } else if (!hasPerson) {
      drawHint(s, ctx, W, H, HINT_EMPTY, 0.75, -1);
    }

    ctx.restore();
  },

  gesture(name) {
    const s = S;
    if (!s) return;
    if (name === 'Open_Palm') toggleCloak(s);
    else if (name === 'Closed_Fist') { s.target = 0; }
    else if (name === 'Victory') toggleGhost(s);
  },

  key(code) {
    const s = S;
    if (!s) return;
    if (code === 'Space') toggleCloak(s);
    else if (code === 'KeyG') toggleGhost(s);
    else if (code === 'KeyB') {
      if (api) {
        api.capturePlate();
        api.toast('Background captured');
      }
    }
  },
};

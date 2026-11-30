// PHANTOM effect: Clone Army
// Freeze snapshots of the segmented person into stored canvases ("clones"),
// keep them standing in the scene, and keep the live person in front of them.

const MAX_CLONES = 8;
const SPAWN_COOLDOWN = 0.35;   // s, stops double triggers from two hands / key repeat
const FADE_IN = 0.3;           // s
const FLASH_TIME = 0.5;        // s
const RING_TIME = 0.65;        // s
const DISSOLVE_TIME = 0.55;    // s
const DISSOLVE_STAGGER = 0.06; // s between clones when clearing
const MAX_PARTICLES = 1400;
const PARTICLES_PER_CLONE = 170;
const SAMPLE_W = 160, SAMPLE_H = 90;

// Restrained per-clone tints (applied very lightly).
const TINTS = [
  [110, 220, 255], [150, 130, 255], [255, 140, 210], [120, 240, 190],
  [255, 200, 120], [120, 170, 255], [200, 150, 255], [255, 150, 130],
];

let api = null;
let clones = [];        // {canvas, ctx, box, born, rgb, phase, dying, dieAt, sampled}
let pool = [];          // spare W×H canvases
let fx = [];            // spawn effects {born, box}
let flash = null;       // shared white-silhouette canvas for the latest spawn
let flashBorn = -1;
let flashBox = null;
let sampler = null;     // small canvas for reading clone colours into particles
let shadowSprite = null;
let vignette = null;
let particles = [];     // preallocated particle objects
let liveParticles = 0;
let lastSpawn = -10;
let counter = 0;
let tintIdx = 0;

function easeOut(p) { return 1 - Math.pow(1 - p, 3); }
function clamp01(v) { return v < 0 ? 0 : v > 1 ? 1 : v; }

function takeCanvas(W, H) {
  const c = pool.pop() || api.makeCanvas(W, H);
  if (c.canvas.width !== W || c.canvas.height !== H) { c.canvas.width = W; c.canvas.height = H; }
  return c;
}

function padBox(b, W, H, pad) {
  const x = Math.max(0, Math.floor(b.x - pad));
  const y = Math.max(0, Math.floor(b.y - pad));
  const x2 = Math.min(W, Math.ceil(b.x + b.w + pad));
  const y2 = Math.min(H, Math.ceil(b.y + b.h + pad));
  return { x, y, w: Math.max(1, x2 - x), h: Math.max(1, y2 - y) };
}

function spawn(f) {
  if (!api || f.t - lastSpawn < SPAWN_COOLDOWN) return;
  if (!f.person || !f.personBox || f.personArea < 0.01) {
    lastSpawn = f.t;
    api.toast('Step into the frame first', 1000);
    return;
  }
  lastSpawn = f.t;
  const { W, H } = f;

  // Oldest standing clone dissolves away when the army is full.
  const standing = clones.filter((c) => !c.dying);
  if (standing.length >= MAX_CLONES) startDissolve(standing[0], f.t);

  const box = padBox(f.personBox, W, H, 14);
  const rgb = TINTS[tintIdx++ % TINTS.length];
  const slot = takeCanvas(W, H);
  const c = slot.ctx;
  c.save();
  c.globalAlpha = 1;
  c.globalCompositeOperation = 'source-over';
  c.clearRect(0, 0, W, H);
  c.drawImage(f.person, 0, 0, W, H);
  // Faint tint, only where the person is.
  c.globalCompositeOperation = 'source-atop';
  c.fillStyle = `rgba(${rgb[0]},${rgb[1]},${rgb[2]},0.16)`;
  c.fillRect(box.x, box.y, box.w, box.h);
  c.restore();

  clones.push({
    canvas: slot.canvas, ctx: slot.ctx, slot, box, born: f.t, rgb,
    phase: Math.random() * Math.PI * 2, dying: false, dieAt: 0, sampled: false,
  });

  // White silhouette for the spawn flash.
  const fc = flash.ctx;
  if (flash.canvas.width !== W || flash.canvas.height !== H) { flash.canvas.width = W; flash.canvas.height = H; }
  fc.save();
  fc.globalAlpha = 1;
  fc.globalCompositeOperation = 'source-over';
  fc.clearRect(0, 0, W, H);
  fc.drawImage(f.person, 0, 0, W, H);
  fc.globalCompositeOperation = 'source-in';
  fc.fillStyle = '#ffffff';
  fc.fillRect(box.x, box.y, box.w, box.h);
  fc.restore();
  flashBorn = f.t;
  flashBox = box;

  fx.push({ born: f.t, box });
  counter += 1;
  api.toast(`Clone #${counter}`, 900);
}

function startDissolve(c, at) {
  if (c.dying) return;
  c.dying = true;
  c.dieAt = at;
}

function clearAll(f) {
  const standing = clones.filter((c) => !c.dying);
  if (!standing.length) return;
  standing.forEach((c, i) => startDissolve(c, f.t + i * DISSOLVE_STAGGER));
  counter = 0;
}

// Read the clone's real colours at low res and burst it into particles.
function burst(c, W, H) {
  c.sampled = true;
  const s = sampler.ctx;
  s.clearRect(0, 0, SAMPLE_W, SAMPLE_H);
  s.drawImage(c.canvas, 0, 0, W, H, 0, 0, SAMPLE_W, SAMPLE_H);
  let data;
  try { data = s.getImageData(0, 0, SAMPLE_W, SAMPLE_H).data; } catch (e) { return; }
  const sx = SAMPLE_W / W, sy = SAMPLE_H / H;
  const bx0 = Math.max(0, Math.floor(c.box.x * sx));
  const by0 = Math.max(0, Math.floor(c.box.y * sy));
  const bw = Math.max(1, Math.min(SAMPLE_W - bx0, Math.ceil(c.box.w * sx)));
  const bh = Math.max(1, Math.min(SAMPLE_H - by0, Math.ceil(c.box.h * sy)));
  const cx = c.box.x + c.box.w / 2;
  const cy = c.box.y + c.box.h / 2;
  let made = 0;
  for (let tries = 0; tries < PARTICLES_PER_CLONE * 8 && made < PARTICLES_PER_CLONE; tries++) {
    if (liveParticles >= MAX_PARTICLES) break;
    const px = bx0 + Math.floor(Math.random() * bw);
    const py = by0 + Math.floor(Math.random() * bh);
    const i = (py * SAMPLE_W + px) * 4;
    if (data[i + 3] < 140) continue;
    const p = particles[liveParticles++];
    p.x = (px + Math.random()) / sx;
    p.y = (py + Math.random()) / sy;
    const dx = p.x - cx, dy = p.y - cy;
    const d = Math.hypot(dx, dy) || 1;
    const out = 30 + Math.random() * 90;
    p.vx = (dx / d) * out + (Math.random() - 0.5) * 30;
    p.vy = (dy / d) * out * 0.5 - (40 + Math.random() * 110);
    p.max = 0.6 + Math.random() * 0.7;
    p.life = p.max;
    p.size = 1.5 + Math.random() * 2.5;
    // Mix real colour with the clone's tint, lift brightness a touch.
    const r = Math.min(255, data[i] * 0.7 + c.rgb[0] * 0.3 + 20);
    const g = Math.min(255, data[i + 1] * 0.7 + c.rgb[1] * 0.3 + 20);
    const b = Math.min(255, data[i + 2] * 0.7 + c.rgb[2] * 0.3 + 20);
    p.color = `rgb(${r | 0},${g | 0},${b | 0})`;
    made++;
  }
}

function makeShadowSprite() {
  const s = api.makeCanvas(128, 32);
  // Circle at (64,64) r=64, squashed by 0.25 in y → soft ellipse centred at (64,16).
  const g = s.ctx.createRadialGradient(64, 64, 0, 64, 64, 64);
  g.addColorStop(0, 'rgba(0,0,0,0.55)');
  g.addColorStop(0.5, 'rgba(0,0,0,0.25)');
  g.addColorStop(1, 'rgba(0,0,0,0)');
  s.ctx.save();
  s.ctx.scale(1, 0.25);
  s.ctx.fillStyle = g;
  s.ctx.fillRect(0, 0, 128, 128);
  s.ctx.restore();
  return s;
}

function makeVignette() {
  const v = api.makeCanvas(256, 144);
  const g = v.ctx.createRadialGradient(128, 72, 40, 128, 72, 150);
  g.addColorStop(0, 'rgba(0,0,0,0)');
  g.addColorStop(0.7, 'rgba(0,0,0,0.18)');
  g.addColorStop(1, 'rgba(0,0,0,0.55)');
  v.ctx.fillStyle = g;
  v.ctx.fillRect(0, 0, 256, 144);
  return v;
}

function drawClone(ctx, c, t, H) {
  const age = t - c.born;
  let alpha = 0.9 + 0.06 * Math.sin(t * 1.3 + c.phase * 1.3);
  alpha *= easeOut(clamp01(age / FADE_IN));
  let scale = 1 + 0.006 * Math.sin(t * 1.7 + c.phase);
  scale *= 1 + 0.035 * (1 - easeOut(clamp01(age / 0.45)));  // small settle after spawn
  let lift = 0;
  if (c.dying && t >= c.dieAt) {
    const p = clamp01((t - c.dieAt) / DISSOLVE_TIME);
    alpha *= Math.pow(1 - p, 1.5);
    scale *= 1 - 0.14 * easeOut(p);
    lift = -18 * easeOut(p);
  }
  if (alpha <= 0.003) return;
  const b = c.box;
  const fx0 = b.x + b.w / 2;
  const fy0 = Math.min(H, b.y + b.h);   // feet = bottom centre
  ctx.save();
  ctx.globalAlpha = alpha;
  ctx.translate(fx0, fy0 + lift);
  ctx.scale(scale, scale);
  ctx.translate(-fx0, -fy0);
  ctx.drawImage(c.canvas, b.x, b.y, b.w, b.h, b.x, b.y, b.w, b.h);
  ctx.restore();
}

function drawShadow(ctx, c, t, H) {
  const b = c.box;
  const feet = b.y + b.h;
  if (feet > H - 6) return; // feet out of frame, no ground to cast on
  let a = easeOut(clamp01((t - c.born) / FADE_IN));
  if (c.dying && t >= c.dieAt) a *= 1 - clamp01((t - c.dieAt) / DISSOLVE_TIME);
  if (a <= 0.01) return;
  const w = b.w * 0.75 * (1 + 0.02 * Math.sin(t * 1.7 + c.phase));
  const h = Math.max(14, w * 0.14);
  ctx.globalAlpha = a * 0.85;
  ctx.drawImage(shadowSprite.canvas, b.x + b.w / 2 - w / 2, feet - h * 0.55, w, h);
}

export default {
  id: 'clones',
  name: 'Clone Army',
  tagline: 'One of you was never enough.',
  concept: 'Person segmentation snapshots, composited in depth order',
  controls: [
    { gesture: 'Victory', label: 'Make a clone' },
    { gesture: 'Thumb_Up', label: 'Make a clone' },
    { gesture: 'Closed_Fist', label: 'Clear all clones' },
    { key: 'Space', label: 'Make a clone' },
    { key: 'KeyC', label: 'Clear all clones' },
  ],
  needs: { segment: true, objects: false, hands: true },

  enter(a) {
    api = a;
    clones = [];
    pool = [];
    fx = [];
    flash = api.makeCanvas(1280, 720);
    flashBorn = -1;
    flashBox = null;
    sampler = api.makeCanvas(SAMPLE_W, SAMPLE_H);
    shadowSprite = makeShadowSprite();
    vignette = makeVignette();
    particles = new Array(MAX_PARTICLES);
    for (let i = 0; i < MAX_PARTICLES; i++) {
      particles[i] = { x: 0, y: 0, vx: 0, vy: 0, life: 0, max: 1, size: 2, color: '#fff' };
    }
    liveParticles = 0;
    lastSpawn = -10;
    counter = 0;
    tintIdx = 0;
  },

  exit() {
    const free = (c) => { if (c && c.canvas) { c.canvas.width = 0; c.canvas.height = 0; } };
    clones.forEach((c) => free(c.slot));
    pool.forEach(free);
    free(flash); free(sampler); free(shadowSprite); free(vignette);
    clones = []; pool = []; fx = []; particles = [];
    flash = sampler = shadowSprite = vignette = null;
    liveParticles = 0;
    api = null;
  },

  render(f) {
    const { ctx, W, H, t } = f;
    const dt = Math.min(0.05, f.dt || 0.016);

    ctx.save();
    ctx.globalAlpha = 1;
    ctx.globalCompositeOperation = 'source-over';
    ctx.filter = 'none';

    // 1. Live camera as the base.
    ctx.drawImage(f.cam, 0, 0, W, H);

    // 2. Clones: shadows first, then bodies, oldest first.
    for (let i = 0; i < clones.length; i++) drawShadow(ctx, clones[i], t, H);
    ctx.globalAlpha = 1;
    for (let i = 0; i < clones.length; i++) {
      const c = clones[i];
      if (c.dying && t >= c.dieAt && !c.sampled) burst(c, W, H);
      drawClone(ctx, c, t, H);
    }

    // Retire finished dissolves and recycle their canvases.
    for (let i = clones.length - 1; i >= 0; i--) {
      const c = clones[i];
      if (c.dying && t - c.dieAt >= DISSOLVE_TIME) {
        pool.push(c.slot);
        clones.splice(i, 1);
      }
    }

    // 3. Live you, always in front of your clones.
    ctx.globalAlpha = 1;
    if (f.person) ctx.drawImage(f.person, 0, 0, W, H);

    // 4. Particles from dissolving clones.
    if (liveParticles > 0) {
      for (let i = liveParticles - 1; i >= 0; i--) {
        const p = particles[i];
        p.life -= dt;
        if (p.life <= 0) {
          const last = particles[--liveParticles];
          particles[liveParticles] = p;
          particles[i] = last;
          continue;
        }
        p.vy -= 25 * dt;        // drift upward like embers
        p.vx *= 1 - 1.2 * dt;
        p.x += p.vx * dt;
        p.y += p.vy * dt;
        const k = p.life / p.max;
        ctx.globalAlpha = k * k;
        ctx.fillStyle = p.color;
        const s = p.size * (0.5 + 0.5 * k);
        ctx.fillRect(p.x - s / 2, p.y - s / 2, s, s);
      }
    }

    // 5. Spawn flash: white silhouette peeling off the live you.
    if (flashBox && t - flashBorn < FLASH_TIME) {
      const k = 1 - (t - flashBorn) / FLASH_TIME;
      const b = flashBox;
      const cx = b.x + b.w / 2, cy = b.y + b.h / 2;
      ctx.globalCompositeOperation = 'lighter';
      ctx.globalAlpha = 0.28 * k;
      const s = 1 + 0.06 * (1 - k);
      ctx.save();
      ctx.translate(cx, cy); ctx.scale(s, s); ctx.translate(-cx, -cy);
      ctx.drawImage(flash.canvas, b.x, b.y, b.w, b.h, b.x, b.y, b.w, b.h);
      ctx.restore();
      ctx.globalCompositeOperation = 'source-over';
      ctx.globalAlpha = 0.85 * k * k;
      ctx.drawImage(flash.canvas, b.x, b.y, b.w, b.h, b.x, b.y, b.w, b.h);
    }

    // 6. Shockwave rings from each new clone's centre.
    ctx.globalCompositeOperation = 'lighter';
    for (let i = fx.length - 1; i >= 0; i--) {
      const e = fx[i];
      const age = t - e.born;
      if (age > RING_TIME + 0.15) { fx.splice(i, 1); continue; }
      const b = e.box;
      const cx = b.x + b.w / 2, cy = b.y + b.h / 2;
      const R = Math.max(b.w, b.h) * 0.75;
      for (let j = 0; j < 2; j++) {
        const p = (age - j * 0.1) / RING_TIME;
        if (p <= 0 || p >= 1) continue;
        const r = R * easeOut(p);
        ctx.globalAlpha = (1 - p) * (j === 0 ? 0.9 : 0.5);
        ctx.strokeStyle = (api && api.accent) || '#7fe3ff';
        ctx.lineWidth = 1 + 4 * (1 - p);
        ctx.beginPath();
        ctx.ellipse(cx, cy, r, r * 0.92, 0, 0, Math.PI * 2);
        ctx.stroke();
      }
    }
    ctx.globalCompositeOperation = 'source-over';

    // 7. Cinematic vignette.
    ctx.globalAlpha = 1;
    ctx.drawImage(vignette.canvas, 0, 0, W, H);

    // 8. Empty state hint.
    if (clones.length === 0 && t - flashBorn > FLASH_TIME) {
      ctx.globalAlpha = 0.5 + 0.12 * Math.sin(t * 2);
      ctx.font = '500 15px system-ui, -apple-system, "Segoe UI", sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'alphabetic';
      if ('letterSpacing' in ctx) ctx.letterSpacing = '2px';
      ctx.shadowColor = 'rgba(0,0,0,0.7)';
      ctx.shadowBlur = 10;
      ctx.fillStyle = '#ffffff';
      ctx.fillText('✌ Show a peace sign to clone yourself', W / 2, H - 56);
      ctx.shadowBlur = 0;
      ctx.shadowColor = 'transparent';
      if ('letterSpacing' in ctx) ctx.letterSpacing = '0px';
    }

    ctx.restore();
  },

  gesture(name, hand, f) {
    if (name === 'Victory' || name === 'Thumb_Up') spawn(f);
    else if (name === 'Closed_Fist') clearAll(f);
  },

  key(code, f) {
    if (code === 'Space') spawn(f);
    else if (code === 'KeyC') clearAll(f);
  },
};

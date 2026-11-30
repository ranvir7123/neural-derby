// PHANTOM effect: Stardust.
// The person becomes a body of glowing particles. A closed fist "snaps" the body
// into drifting embers; an open palm pulls the dust back together.
// Particles live in typed arrays; they are drawn into a half-resolution pixel
// buffer, scaled up, and given a cheap blurred glow pass.

const N = 5200;            // particle count
const BW = 640, BH = 360;  // particle buffer (half of the 1280x720 output)
const SW = 160, SH = 90;   // small camera copy used for particle colours
const PUSH_R = 130;        // hand force-field radius in output px
const SNAP_LIFE = 2.5;     // seconds a particle takes to burn out after it detaches
const SNAP_SWEEP = 0.9;    // seconds over which the dissolve sweeps across the body
const AUTO_REFORM = 7.0;   // seconds after a snap before the body reforms by itself
const REFORM_TIME = 1.2;   // seconds of strong spring during a reform

let api = null;

// particle state
let px, py, vx, vy, hx, hy, life, seed, delay;
let cr, cg, cb;            // per-particle base colour (0..255)
let detached;              // Uint8Array, 1 once a particle has left the body during a snap
let cells = null;          // Int32Array of mask cells that contain the person
let cellCount = 0;

// drawing surfaces
let pCanvas, pCtx, pImg, pData;   // half-res particle buffer
let gCanvas, gCtx;                // half-res glow buffer
let bCanvas, bCtx;                // quarter-res bloom buffer
let sCanvas, sCtx, sPix = null;   // small camera sample
let vignette = null, vignetteCtx = null;

// effect state
let phase = 'body';        // 'body' | 'snap' | 'reform'
let snapT = 0, reformT = -10;
let snapCx = 640, snapCy = 360;
let hadPerson = false;
let mono = false;
let hintA = 0;
let frameNo = 0;
let pointer = { down: false, x: 0, y: 0 };
let trails = [];           // per hand index: [{x, y, t}]

function makeCanvas(w, h, opts) {
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  return { canvas: c, ctx: c.getContext('2d', opts) };
}

function initParticles(W, H) {
  px = new Float32Array(N); py = new Float32Array(N);
  vx = new Float32Array(N); vy = new Float32Array(N);
  hx = new Float32Array(N); hy = new Float32Array(N);
  life = new Float32Array(N); seed = new Float32Array(N); delay = new Float32Array(N);
  cr = new Uint8Array(N); cg = new Uint8Array(N); cb = new Uint8Array(N);
  detached = new Uint8Array(N);
  for (let i = 0; i < N; i++) {
    px[i] = Math.random() * W; py[i] = Math.random() * H;
    hx[i] = px[i]; hy[i] = py[i];
    vx[i] = (Math.random() - 0.5) * 10; vy[i] = (Math.random() - 0.5) * 10;
    seed[i] = Math.random();
    life[i] = 0.3;
    cr[i] = 150; cg[i] = 170; cb[i] = 225;
  }
}

// Pick a person cell for particle i. `tries` > 1 prefers cells close to where
// the particle already is, so re-homed particles stream locally instead of
// flying across the whole body.
function assignHome(i, tries, mw, mh, W, H) {
  if (cellCount === 0) return;
  const sx = W / mw, sy = H / mh;
  let best = -1, bestD = Infinity;
  for (let k = 0; k < tries; k++) {
    const c = cells[(Math.random() * cellCount) | 0];
    const cx = ((c % mw) + 0.5) * sx, cy = (((c / mw) | 0) + 0.5) * sy;
    const dx = cx - px[i], dy = cy - py[i];
    const d = dx * dx + dy * dy;
    if (d < bestD) { bestD = d; best = c; }
  }
  hx[i] = ((best % mw) + Math.random()) * sx;
  hy[i] = (((best / mw) | 0) + Math.random()) * sy;
}

function doSnap(f) {
  if (phase === 'snap') return;
  phase = 'snap';
  snapT = f.t;
  const b = f.personBox;
  if (b) { snapCx = b.x + b.w / 2; snapCy = b.y + b.h * 0.45; }
  else { snapCx = f.W / 2; snapCy = f.H / 2; }
  // Dissolve sweeps from the top-right of the body towards the bottom-left,
  // with randomness so it reads as dust peeling off, not a wipe.
  const bx = b ? b.x : 0, bw = b ? Math.max(1, b.w) : f.W;
  const by = b ? b.y : 0, bh = b ? Math.max(1, b.h) : f.H;
  for (let i = 0; i < N; i++) {
    const u = 1 - Math.min(1, Math.max(0, (px[i] - bx) / bw));
    const v = Math.min(1, Math.max(0, (py[i] - by) / bh));
    delay[i] = (u * 0.55 + v * 0.25) * SNAP_SWEEP + Math.random() * 0.35;
    detached[i] = 0;
  }
  if (api) api.flash('rgba(255,255,255,0.25)');
}

function doReform(f) {
  phase = 'reform';
  reformT = f.t;
  for (let i = 0; i < N; i++) {
    detached[i] = 0;
    // Bring far-flung dust back within reach so it streams in from just off screen.
    if (px[i] < -300) px[i] = -300; else if (px[i] > f.W + 300) px[i] = f.W + 300;
    if (py[i] < -300) py[i] = -300; else if (py[i] > f.H + 300) py[i] = f.H + 300;
    vx[i] *= 0.2; vy[i] *= 0.2;
    life[i] = 0.15;
  }
}

function sampleCamera(f) {
  if (!f.cam) { sPix = null; return; }
  try {
    sCtx.drawImage(f.cam, 0, 0, SW, SH);
    sPix = sCtx.getImageData(0, 0, SW, SH).data;
  } catch (e) {
    sPix = null;
  }
}

function applyForce(cx, cy, dt) {
  const R2 = PUSH_R * PUSH_R;
  for (let i = 0; i < N; i++) {
    const dx = px[i] - cx, dy = py[i] - cy;
    const d2 = dx * dx + dy * dy;
    if (d2 >= R2 || d2 < 1) continue;
    const d = Math.sqrt(d2);
    let k = 1 - d / PUSH_R; k = k * k * 2800 * dt;
    const nx = dx / d, ny = dy / d;
    // radial push plus a little swirl
    vx[i] += (nx - ny * 0.4) * k;
    vy[i] += (ny + nx * 0.4) * k;
  }
}

export default {
  id: 'particles',
  name: 'Stardust',
  tagline: 'Snap. Turn to dust. Come back.',
  concept: 'Segmentation mask → particle field + hand tracking',
  controls: [
    { gesture: 'Closed_Fist', label: 'Snap into dust' },
    { gesture: 'Open_Palm', label: 'Reform · palm pushes dust' },
    { key: 'Space', label: 'Snap / reform' },
    { key: 'KeyR', label: 'Reform' },
    { key: 'KeyM', label: 'True colour / mono' },
  ],
  needs: { segment: true, objects: false, hands: true },

  enter(a) {
    api = a;
    initParticles(1280, 720);
    ({ canvas: pCanvas, ctx: pCtx } = makeCanvas(BW, BH));
    pImg = pCtx.createImageData(BW, BH);
    pData = pImg.data;
    ({ canvas: gCanvas, ctx: gCtx } = makeCanvas(BW, BH));
    ({ canvas: bCanvas, ctx: bCtx } = makeCanvas(BW / 4, BH / 4));
    ({ canvas: sCanvas, ctx: sCtx } = makeCanvas(SW, SH, { willReadFrequently: true }));
    sPix = null;
    cells = null; cellCount = 0;
    vignette = null; vignetteCtx = null;
    phase = 'body'; snapT = 0; reformT = -10;
    hadPerson = false; hintA = 0; frameNo = 0;
    pointer = { down: false, x: 0, y: 0 };
    trails = [];
  },

  exit() {
    px = py = vx = vy = hx = hy = life = seed = delay = null;
    cr = cg = cb = detached = null;
    cells = null; cellCount = 0;
    pCanvas = pCtx = pImg = pData = null;
    gCanvas = gCtx = bCanvas = bCtx = null;
    sCanvas = sCtx = sPix = null;
    vignette = null; vignetteCtx = null;
    trails = [];
    api = null;
  },

  gesture(name, hand, f) {
    if (name === 'Closed_Fist') {
      if (phase !== 'snap' && hadPerson) doSnap(f);
    } else if (name === 'Open_Palm') {
      if (phase === 'snap') doReform(f);
    }
  },

  key(code, f) {
    if (code === 'Space') {
      if (phase === 'snap') doReform(f);
      else if (hadPerson) doSnap(f);
    } else if (code === 'KeyR') {
      if (phase === 'snap') doReform(f);
    } else if (code === 'KeyM') {
      mono = !mono;
      if (api) api.toast(mono ? 'Monochrome' : 'True colour', 900);
    }
  },

  pointer(type, x, y) {
    if (type === 'down') pointer.down = true;
    else if (type === 'up') pointer.down = false;
    pointer.x = x; pointer.y = y;
  },

  render(f) {
    if (!px) return;
    const { ctx, W, H, t } = f;
    const dt = Math.min(0.05, Math.max(0.001, f.dt || 0.016));
    frameNo++;

    // ---- 1. read the mask: which low-res cells hold the person ----
    const md = f.maskData, mw = f.mw | 0, mh = f.mh | 0;
    cellCount = 0;
    if (md && mw > 0 && mh > 0) {
      const n = mw * mh;
      if (!cells || cells.length < n) cells = new Int32Array(n);
      for (let c = 0; c < n; c++) if (md[c] > 0.5) cells[cellCount++] = c;
    }
    const hasPerson = (f.personArea || 0) >= 0.02 && cellCount > 40;
    const msx = mw ? mw / W : 0, msy = mh ? mh / H : 0;

    // ---- 2. colours from a small camera copy (every second frame) ----
    if (frameNo % 2 === 1 || !sPix) sampleCamera(f);

    // ---- 3. phase bookkeeping ----
    if (hasPerson && !hadPerson) {
      // Person just arrived: every particle gets a home on the body and
      // the starfield assembles into them.
      for (let i = 0; i < N; i++) assignHome(i, 1, mw, mh, W, H);
    }
    hadPerson = hasPerson;
    if (phase === 'snap' && t - snapT > AUTO_REFORM) doReform(f);
    if (phase === 'reform' && t - reformT > REFORM_TIME) phase = 'body';

    const reforming = phase === 'reform';
    const snapAge = t - snapT;
    const K = reforming ? 150 : 55;                          // spring strength
    const damp = Math.exp(-(reforming ? 9 : 7) * dt);         // velocity damping
    const boost = 1 + 0.9 * Math.exp(-(t - reformT) * 3.2);    // brief brighten on reform
    const driftDamp = Math.exp(-0.8 * dt);
    const dustDamp = Math.exp(-0.9 * dt);
    const lifeK = Math.min(1, dt * 4);

    // ---- 4. hands and pointer act as force fields ----
    const hands = f.hands || [];
    for (let h = 0; h < hands.length; h++) {
      const hd = hands[h];
      if (hd && Number.isFinite(hd.palmX) && Number.isFinite(hd.palmY)) applyForce(hd.palmX, hd.palmY, dt);
    }
    if (pointer.down) applyForce(pointer.x, pointer.y, dt);

    // ---- 5. physics ----
    for (let i = 0; i < N; i++) {
      const s = seed[i];
      let bodyBound = hasPerson;
      let dust = false;

      if (phase === 'snap') {
        const age = snapAge - delay[i];
        if (age >= 0) {
          dust = true;
          if (!detached[i]) {
            detached[i] = 1;
            let dx = px[i] - snapCx, dy = py[i] - snapCy;
            const d = Math.sqrt(dx * dx + dy * dy) || 1;
            dx /= d; dy /= d;
            const sp = 60 + Math.random() * 170;
            vx[i] += dx * sp + 30;
            vy[i] += dy * sp * 0.6 - 50 - Math.random() * 90;
          }
          life[i] = Math.max(0, 1 - age / SNAP_LIFE);
        }
      }

      if (dust) {
        if (life[i] > 0) {
          const x = px[i], y = py[i];
          // cheap curl-ish turbulence, an upward lift and a light wind to the right
          const ax = Math.sin(y * 0.011 + t * 1.7 + s * 6.28) * 140 + Math.cos(x * 0.007 - t * 1.1) * 60 + 35;
          const ay = Math.cos(x * 0.013 + t * 1.3 + s * 6.28) * 120 - 95;
          vx[i] = (vx[i] + ax * dt) * dustDamp;
          vy[i] = (vy[i] + ay * dt) * dustDamp;
          px[i] += vx[i] * dt; py[i] += vy[i] * dt;
        }
        continue;
      }

      if (bodyBound) {
        // keep homes on the body: re-home if the person moved off this home,
        // plus a slow random churn so the body shimmers and streams.
        const mi = ((hy[i] * msy) | 0) * mw + ((hx[i] * msx) | 0);
        if (!(md[mi] > 0.5)) assignHome(i, 4, mw, mh, W, H);
        else if (Math.random() < 0.04) assignHome(i, 3, mw, mh, W, H);

        const tx = hx[i] + Math.sin(t * 2.3 + s * 40) * 1.4;
        const ty = hy[i] + Math.cos(t * 2.1 + s * 31) * 1.4;
        vx[i] = (vx[i] + (tx - px[i]) * K * dt) * damp;
        vy[i] = (vy[i] + (ty - py[i]) * K * dt) * damp;
        px[i] += vx[i] * dt; py[i] += vy[i] * dt;
        life[i] += (1 - life[i]) * lifeK;
      } else {
        // empty frame: slow nebula drift that wraps around the screen
        const x = px[i], y = py[i];
        const ax = Math.sin(y * 0.003 + t * 0.15 + s * 6.28) * 14;
        const ay = Math.cos(x * 0.0035 - t * 0.12 + s * 6.28) * 10 - 2;
        vx[i] = (vx[i] + ax * dt) * driftDamp;
        vy[i] = (vy[i] + ay * dt) * driftDamp;
        px[i] += vx[i] * dt; py[i] += vy[i] * dt;
        if (px[i] < -20) px[i] += W + 40; else if (px[i] > W + 20) px[i] -= W + 40;
        if (py[i] < -20) py[i] += H + 40; else if (py[i] > H + 20) py[i] -= H + 40;
        const tw = 0.22 + 0.28 * (0.5 + 0.5 * Math.sin(t * (0.6 + s * 1.8) + s * 50));
        life[i] += (tw - life[i]) * lifeK;
      }
    }

    // ---- 6. rasterise particles into the half-res buffer ----
    pData.fill(0);
    const sp = sPix;
    const kx = SW / W, ky = SH / H;
    for (let i = 0; i < N; i++) {
      const L = life[i];
      if (L <= 0.004) continue;
      const bx = (px[i] * 0.5) | 0, by = (py[i] * 0.5) | 0;
      if (bx < 0 || by < 0 || bx >= BW || by >= BH) continue;

      // base colour
      let r, g, b;
      const s = seed[i];
      if (!hasPerson && !detached[i] && phase !== 'snap') {
        // starfield: cool blue-white
        r = 140 + s * 60; g = 165 + s * 50; b = 230;
      } else if (mono) {
        r = 160 + s * 80; g = 230 + s * 25; b = 255;
      } else if (sp) {
        const sx = Math.min(SW - 1, Math.max(0, (hx[i] * kx) | 0));
        const sy = Math.min(SH - 1, Math.max(0, (hy[i] * ky) | 0));
        const o = (sy * SW + sx) * 4;
        // brighten and lift so the body reads as light, but stays recognisable
        r = sp[o] * 1.35 + 30; g = sp[o + 1] * 1.35 + 30; b = sp[o + 2] * 1.35 + 36;
      } else {
        r = 170; g = 225; b = 255;
      }
      if (!detached[i]) { cr[i] = r > 255 ? 255 : r; cg[i] = g > 255 ? 255 : g; cb[i] = b > 255 ? 255 : b; }

      let R = cr[i], G = cg[i], B = cb[i];
      let inten = L;
      if (detached[i]) {
        // ash: original colour -> hot ember -> grey ash as the particle ages
        const a = 1 - L;
        if (a < 0.25) {
          const m = a / 0.25;
          R = R + (255 - R) * m; G = G + (150 - G) * m; B = B + (70 - B) * m;
          inten = L * (1 + 0.6 * m);
        } else {
          const m = Math.min(1, (a - 0.25) / 0.55);
          R = 255 + (120 - 255) * m; G = 150 + (105 - 150) * m; B = 70 + (95 - 70) * m;
          inten = L * 1.6;
        }
      } else if (phase === 'reform' || t - reformT < 1) {
        inten *= boost;
      }

      const o = (by * BW + bx) * 4;
      pData[o] += R * inten;
      pData[o + 1] += G * inten;
      pData[o + 2] += B * inten;
      pData[o + 3] = 255;
    }
    pCtx.putImageData(pImg, 0, 0);

    // glow buffers (blurred on small canvases, cheap on the GPU)
    gCtx.clearRect(0, 0, BW, BH);
    gCtx.filter = 'blur(3px)';
    gCtx.drawImage(pCanvas, 0, 0);
    gCtx.filter = 'none';
    bCtx.clearRect(0, 0, BW / 4, BH / 4);
    bCtx.filter = 'blur(3px)';
    bCtx.drawImage(pCanvas, 0, 0, BW / 4, BH / 4);
    bCtx.filter = 'none';

    // ---- 7. compose the frame ----
    ctx.save();
    ctx.globalCompositeOperation = 'source-over';
    ctx.globalAlpha = 1;
    ctx.filter = 'none';
    ctx.fillStyle = '#05060a';
    ctx.fillRect(0, 0, W, H);
    if (f.plate) {
      ctx.globalAlpha = 0.08;
      ctx.drawImage(f.plate, 0, 0, W, H);
      ctx.globalAlpha = 1;
    }
    if (!vignette || vignetteCtx !== ctx) {
      vignette = ctx.createRadialGradient(W / 2, H / 2, H * 0.3, W / 2, H / 2, W * 0.72);
      vignette.addColorStop(0, 'rgba(0,0,0,0)');
      vignette.addColorStop(1, 'rgba(0,0,0,0.7)');
      vignetteCtx = ctx;
    }
    ctx.fillStyle = vignette;
    ctx.fillRect(0, 0, W, H);

    ctx.imageSmoothingEnabled = true;
    ctx.globalCompositeOperation = 'lighter';
    ctx.globalAlpha = 0.35;
    ctx.drawImage(bCanvas, 0, 0, W, H);
    ctx.globalAlpha = 0.6;
    ctx.drawImage(gCanvas, 0, 0, W, H);
    ctx.globalAlpha = 1;
    ctx.drawImage(pCanvas, 0, 0, W, H);

    // ---- 8. index fingertip trails ----
    for (let h = 0; h < hands.length; h++) {
      const hd = hands[h];
      const tip = hd && hd.pts && hd.pts[8];
      if (!trails[h]) trails[h] = [];
      if (tip && Number.isFinite(tip.x) && Number.isFinite(tip.y)) {
        const tr = trails[h], prev = tr[tr.length - 1];
        // hands can swap slots between frames: a big jump starts a fresh trail
        if (prev && Math.hypot(tip.x - prev.x, tip.y - prev.y) > 220) tr.length = 0;
        tr.push({ x: tip.x, y: tip.y, t });
      }
    }
    for (let h = 0; h < trails.length; h++) {
      const tr = trails[h];
      if (!tr) continue;
      while (tr.length && t - tr[0].t > 0.35) tr.shift();
      if (h >= hands.length && tr.length) tr.shift();
      if (tr.length < 2) continue;
      ctx.lineCap = 'round';
      for (let k = 1; k < tr.length; k++) {
        const a = k / (tr.length - 1);
        ctx.strokeStyle = mono ? `rgba(190,240,255,${0.18 * a})` : `rgba(160,225,255,${0.18 * a})`;
        ctx.lineWidth = 14 * a;
        ctx.beginPath();
        ctx.moveTo(tr[k - 1].x, tr[k - 1].y);
        ctx.lineTo(tr[k].x, tr[k].y);
        ctx.stroke();
        ctx.strokeStyle = `rgba(240,252,255,${0.85 * a})`;
        ctx.lineWidth = 3.2 * a + 0.6;
        ctx.stroke();
      }
      const last = tr[tr.length - 1];
      const g = ctx.createRadialGradient(last.x, last.y, 0, last.x, last.y, 16);
      g.addColorStop(0, 'rgba(255,255,255,0.9)');
      g.addColorStop(0.4, 'rgba(150,225,255,0.35)');
      g.addColorStop(1, 'rgba(150,225,255,0)');
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.arc(last.x, last.y, 16, 0, Math.PI * 2);
      ctx.fill();
    }
    if (trails.length > hands.length) {
      let allEmpty = true;
      for (let h = hands.length; h < trails.length; h++) if (trails[h] && trails[h].length) allEmpty = false;
      if (allEmpty) trails.length = hands.length;
    }

    // ---- 9. empty-state hint ----
    hintA += ((hasPerson ? 0 : 1) - hintA) * Math.min(1, dt * 3);
    if (hintA > 0.01) {
      ctx.globalCompositeOperation = 'source-over';
      ctx.globalAlpha = hintA * (0.75 + 0.25 * Math.sin(t * 1.6));
      ctx.fillStyle = 'rgba(255,255,255,0.42)';
      ctx.font = '500 15px system-ui, -apple-system, "Segoe UI", sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      if ('letterSpacing' in ctx) ctx.letterSpacing = '4px';
      ctx.fillText('STEP INTO THE FRAME', W / 2, H - 64);
      if ('letterSpacing' in ctx) ctx.letterSpacing = '0px';
    }
    ctx.restore();
  },
};

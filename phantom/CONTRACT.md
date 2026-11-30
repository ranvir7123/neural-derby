# PHANTOM — effect contract

PHANTOM is a live webcam "AI magic mirror" that runs 100% in the browser (on-device / edge AI,
MediaPipe Tasks Vision, GPU delegate). The core (`web/core/*.js`, written separately) owns the
camera, the models, the render loop, the UI chrome and mode switching. Each **effect** is one ES
module in `web/effects/<id>.js` that draws the whole output frame.

Static site, no build step, no npm deps in effects. Plain modern JS (ES2022), Canvas 2D only.
Output canvas is 1280×720 (landscape, already mirrored like a mirror).

## Module shape

```js
export default {
  id: 'cloak',                       // matches filename
  name: 'Invisibility Cloak',        // shown big in the UI
  tagline: 'Step in. Disappear.',    // one short line
  concept: 'Person segmentation + learned background plate', // the course concept shown on screen
  controls: [                        // shown as a small legend on screen
    { gesture: 'Open_Palm', label: 'Vanish / appear' },
    { key: 'Space', label: 'Same as palm' },
  ],
  needs: { segment: true, objects: false, hands: true }, // which models the core must run

  enter(api) {},        // called when mode becomes active. Keep `api` for later.
  exit() {},            // free buffers
  render(f) {},         // draw the ENTIRE frame into f.ctx every frame (core does not clear it)
  gesture(name, hand, f) {}, // optional, fired ONCE when a hand's gesture changes to `name`
  key(code, f) {},      // optional, KeyboardEvent.code, e.g. 'Space', 'KeyC'
  pointer(type, x, y, f) {}, // optional, type 'down'|'move'|'up', canvas px coords
};
```

## The frame object `f` (new each frame)

| field | type | meaning |
|---|---|---|
| `t`, `dt` | number | seconds since start, seconds since last frame |
| `W`, `H` | number | 1280, 720 |
| `ctx` | CanvasRenderingContext2D | the visible output canvas. You draw everything. |
| `cam` | HTMLCanvasElement W×H | current camera frame, mirrored |
| `person` | HTMLCanvasElement W×H | camera frame with alpha = person mask (people cut out, background transparent) |
| `mask` | HTMLCanvasElement W×H | white pixels, alpha = person confidence (soft edges) |
| `maskData` | Float32Array | low-res person confidence 0..1, row-major, size `mw*mh` (≈256×144) — already mirrored, aligned with `cam` |
| `mw`, `mh` | number | size of `maskData` |
| `plate` | HTMLCanvasElement W×H | learned EMPTY background (people removed, filled over time), never null (starts as a copy of the first frame) |
| `plateCoverage` | number 0..1 | how much of the plate has been seen without a person |
| `personArea` | number 0..1 | fraction of the frame covered by people |
| `personBox` | {x,y,w,h} or null | bounding box of people in px |
| `objects` | Array | `[{label, score, x, y, w, h, id}]` px coords (mirrored). `id` is a stable track id. Empty unless `needs.objects`. COCO labels ("cup", "cell phone", "bottle", "book", "person"…) |
| `hands` | Array | `[{pts:[{x,y,z}×21], gesture, gscore, handed, pinch, pinchX, pinchY, palmX, palmY}]` px coords. `gesture` ∈ `None, Open_Palm, Closed_Fist, Pointing_Up, Thumb_Up, Thumb_Down, Victory, ILoveYou`. `pinch` = thumb tip near index tip (bool). Landmark 8 = index tip, 4 = thumb tip, 0 = wrist, 9 = palm centre |
| `fps` | number | current render fps |

## `api` (passed to `enter`)

- `api.toast(text, ms=1800)` — big centred message
- `api.flash(color='#fff')` — full screen flash
- `api.capturePlate()` — force-snap current camera frame as the clean plate (for "step out of frame")
- `api.cutout(x, y)` → `Promise<{canvas, box:{x,y,w,h}} | null>` — interactive segmentation ("magic touch")
  at canvas point (x,y): returns a W×H canvas holding ONLY that object's pixels (alpha mask), plus its bbox.
- `api.makeCanvas(w, h)` → `{canvas, ctx}` helper
- `api.accent` — the UI accent colour string

## Rules

- Must hold 30+ fps on an AMD Radeon 780M laptop iGPU in Chrome. Use canvas compositing
  (`globalCompositeOperation`, `drawImage`, `filter`) instead of per-pixel JS over the full frame.
  Per-pixel JS is fine on `maskData` (≈37k values) or on small canvases (≤ 320×180).
- Never assume a person / hand / object exists — empty states must look intentional
  (e.g. a subtle prompt "Step into the frame").
- Clean up in `exit()`; no global listeners (core forwards keys/pointer/gestures).
- No text overlays for the mode name / controls: the core draws those. Draw only the effect.
- Look premium: dark, cinematic, restrained. Glow and motion where it counts, no clutter.
- Self-contained file; may export helper functions but default export is the effect.

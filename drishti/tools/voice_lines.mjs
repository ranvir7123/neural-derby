// Every phrase piece Drishti can speak with the recorded voice.
// The app joins pieces into sentences ("Person" + "straight ahead" + "about 2 metres").
// Anything it cannot build from these pieces is spoken by the computer's built-in voice instead.
//   node drishti/tools/voice_lines.mjs prompts   -> prints the text of each recording take
//   node drishti/tools/voice_lines.mjs json      -> prints the take/line list used by split_clips.py
const COCO = ['person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 'traffic light',
  'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear',
  'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
  'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup', 'fork',
  'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake',
  'chair', 'sofa', 'plant', 'bed', 'table', 'toilet', 'screen', 'laptop', 'mouse', 'remote', 'keyboard', 'phone', 'microwave',
  'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'];
// the walking-path check names one of the 20 DeepLab classes (after the app's friendly renaming)
const PATH = ['person', 'chair', 'sofa', 'table', 'plant', 'screen', 'bottle', 'bicycle', 'motorbike', 'car', 'bus', 'train',
  'aeroplane', 'boat', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow'];
const TARGETS = ['bottle', 'cup', 'phone', 'chair', 'person', 'book', 'laptop', 'backpack'];
const art = (n) => (/^[aeiou]/.test(n) ? 'an' : 'a');
const cap = (s) => s[0].toUpperCase() + s.slice(1);

const distances = [];
// closer than 0.8 m is "within reach", so the smallest spoken distance is 1 metre
for (let r = 1; r <= 8; r += 0.5) distances.push(`About ${r} ${r === 1 ? 'metre' : 'metres'}.`);

export const TAKES = [
  [
    'Drishti is on. I will tell you what is around you. Press space to hear the whole scene.',
    'Explore mode.', 'Find mode.',
    'Walking mode on. I will warn you if something blocks your path.', 'Walking mode off.',
    'Using the 8-bit model, a third of the size, on the graphics chip.',
    'Using the 8-bit model, a third of the size, on the processor.',
    'Using the full-precision model.',
    'Internet is off. I am still working.', 'Back online. Nothing is sent anywhere.',
    'Path clear.', 'Stop.', 'Turn slowly.',
    ...TARGETS.map((n) => `Looking for ${art(n)} ${n}.`),
  ],
  [
    ...PATH.map((n) => `${cap(art(n))} ${n} is in your path.`), 'Something is in your path.',
    'On your left, at 10 o\'clock.', 'Slightly left, at 11 o\'clock.', 'Straight ahead.',
    'Slightly right, at 1 o\'clock.', 'On your right, at 2 o\'clock.',
    'Approaching.', 'Found.', 'Within reach.', 'Far away.',
  ],
  [...distances, ...COCO.slice(0, 24).map((n) => `${cap(n)}.`)],
  COCO.slice(24).map((n) => `${cap(n)}.`),
];

if (import.meta.url.endsWith(process.argv[1].replace(/\\/g, '/').split('/').pop())) {
  if (process.argv[2] === 'prompts') {
    TAKES.forEach((t, i) => console.log(`--- take ${i + 1} (${t.length} lines, ${t.join(' ').length} chars)\n${t.join('\n[long pause]\n')}\n`));
  } else console.log(JSON.stringify(TAKES));
}

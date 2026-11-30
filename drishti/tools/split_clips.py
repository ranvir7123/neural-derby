"""Cut the recorded voice takes into one short file per phrase, for Drishti's offline voice.

Each take was recorded as its lines read one after another with a long pause between them
(see voice_lines.mjs). This finds the pauses, cuts at the longest ones, and writes:
  drishti/web/audio/pNNN.mp3   one file per phrase
  drishti/web/audio/clips.json [{"text": ..., "file": ...}], read by the app

  python drishti/tools/split_clips.py <folder with take1a.mp3, take1b.mp3, ... take4b.mp3>

For every take it tries both recorded versions (a and b) and keeps the one whose pauses
between lines stand out most clearly from the small pauses inside a line.
Needs ffmpeg on the PATH. Uses only the Python standard library.
"""
import array
import json
import math
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / 'web' / 'audio'
RATE = 16000          # analysis sample rate
FRAME = 160           # 10 ms frames
PAD_IN, PAD_OUT = 0.04, 0.10  # seconds of room kept before and after each phrase


def lines_per_take():
    out = subprocess.run(['node', str(HERE / 'voice_lines.mjs'), 'json'], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def loudness(path):
    """Loudness of each 10 ms frame, in dB."""
    pcm = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(path), '-ac', '1', '-ar', str(RATE), '-f', 's16le', '-'],
                         capture_output=True, check=True).stdout
    a = array.array('h'); a.frombytes(pcm)
    db = []
    for i in range(0, len(a) - FRAME, FRAME):
        s = sum(v * v for v in a[i:i + FRAME]) / FRAME
        db.append(10 * math.log10(s / 32768 ** 2 + 1e-12))
    return db


def split(db, n):
    """Cut into n phrases at the n-1 longest quiet gaps. Returns (phrases as (start, end) seconds, clarity)."""
    peak = sorted(db)[int(len(db) * 0.95)]
    quiet = [v < peak - 35 for v in db]
    gaps, i = [], 0  # (start frame, end frame) of each quiet run between sounds
    while i < len(quiet):
        if quiet[i]:
            j = i
            while j < len(quiet) and quiet[j]: j += 1
            if i > 0 and j < len(quiet): gaps.append((i, j))
            i = j
        else: i += 1
    if len(gaps) < n - 1: return None, 0
    by_len = sorted(gaps, key=lambda g: g[1] - g[0], reverse=True)
    cuts = sorted(by_len[:n - 1])
    shortest_cut = by_len[n - 2][1] - by_len[n - 2][0]
    longest_kept = (by_len[n - 1][1] - by_len[n - 1][0]) if len(by_len) >= n else 0
    clarity = shortest_cut / max(longest_kept, 1)  # > 1.5 means line breaks are clearly longer than in-line pauses
    first = next(k for k, q in enumerate(quiet) if not q)
    last = len(quiet) - next(k for k, q in enumerate(reversed(quiet)) if not q)
    edges = [first] + [x for g in cuts for x in g] + [last]
    phrases = [(edges[k] * FRAME / RATE, edges[k + 1] * FRAME / RATE) for k in range(0, len(edges), 2)]
    return phrases, clarity


def main(src):
    src = Path(src)
    takes = lines_per_take()
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob('p*.mp3'): old.unlink()
    clips, num = [], 0
    for t, lines in enumerate(takes, 1):
        best = None
        for v in 'ab':
            f = src / f'take{t}{v}.mp3'
            if not f.exists(): continue
            phrases, clarity = split(loudness(f), len(lines))
            print(f'take {t}{v}: {len(lines)} lines, clarity {clarity:.2f}')
            if phrases and (best is None or clarity > best[2]): best = (f, phrases, clarity)
        if not best or best[2] < 1.2:
            sys.exit(f'take {t}: could not find {len(lines)} clean line breaks, check the recording')
        f, phrases, _ = best
        # sanity check: spoken length should roughly follow the number of letters
        rates = [(e - s) / max(len(txt), 1) for (s, e), txt in zip(phrases, lines)]
        mid = sorted(rates)[len(rates) // 2]
        for (s, e), txt, r in zip(phrases, lines, rates):
            if r > mid * 2.6 or r < mid / 2.6: print(f'  check: "{txt}" is {e - s:.2f}s, unusual for its length')
        print(f'  using {f.name}')
        for (s, e), txt in zip(phrases, lines):
            num += 1
            name = f'p{num:03d}.mp3'
            a, b = max(0, s - PAD_IN), e + PAD_OUT
            subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', f'{a:.3f}', '-to', f'{b:.3f}', '-i', str(f),
                            '-af', f'afade=t=in:d=0.01,afade=t=out:st={b - a - 0.04:.3f}:d=0.04',
                            '-ac', '1', '-ar', '44100', '-b:a', '64k', str(OUT / name)], check=True)
            clips.append({'text': txt, 'file': name})
    (OUT / 'clips.json').write_text(json.dumps(clips, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'wrote {len(clips)} phrases to {OUT}')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else '.')

#!/usr/bin/env python3
"""Measure WhisperGlow on speech from many languages.

Point it at a folder of WAV files and a running service:

    ./target/release/whisperglow &
    WG_URL=http://127.0.0.1:8080 python3 tools/multilingual.py samples/*.wav

Each file is scored two ways: the ratio of speech WhisperGlow reports, and how
closely its per-frame decisions agree with a plain frame-energy detector built
here. The energy detector is not ground truth. It is a second opinion, and its
purpose is to show up a language the engine treats unlike the others.

Comparison needs sentence-level audio with natural pauses. Continuous speech
with no silence makes the energy reference under-count, so read low agreement
as a signal to listen, not as a verdict.

The samples used in the README came from FLEURS (google/fleurs on Hugging Face,
CC-BY-4.0). They are not committed here: one clip per language from
data/<lang>/audio/test.tar.gz is enough.
"""
import json
import math
import os
import sys
import urllib.request

WIN, HOP = 320, 160  # 20 ms window, 10 ms hop, matching the engine


def read_mono(path):
    """Read 16-bit or 32-bit float RIFF, since FLEURS ships both."""
    import struct
    with open(path, "rb") as f:
        data = f.read()
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise SystemExit(f"{path}: not a RIFF/WAVE file")
    pos, fmt, raw = 12, None, None
    while pos + 8 <= len(data):
        cid, size = data[pos:pos + 4], int.from_bytes(data[pos + 4:pos + 8], "little")
        body = data[pos + 8:pos + 8 + size]
        if cid == b"fmt ":
            fmt = body
        elif cid == b"data":
            raw = body
        pos += 8 + size + (size & 1)
    if fmt is None or raw is None:
        raise SystemExit(f"{path}: missing fmt or data chunk")
    tag, ch, sr = struct.unpack("<HHI", fmt[:8])
    bits = struct.unpack("<H", fmt[14:16])[0]
    if tag == 3 and bits == 32:
        vals = list(struct.unpack("<%df" % (len(raw) // 4), raw[:len(raw) // 4 * 4]))
    elif tag == 1 and bits == 16:
        ints = struct.unpack("<%dh" % (len(raw) // 2), raw[:len(raw) // 2 * 2])
        vals = [v / 32768.0 for v in ints]
    elif tag == 1 and bits == 32:
        ints = struct.unpack("<%di" % (len(raw) // 4), raw[:len(raw) // 4 * 4])
        vals = [v / 2147483648.0 for v in ints]
    else:
        raise SystemExit(f"{path}: unsupported tag={tag} bits={bits}")
    if ch > 1:
        vals = [sum(vals[i:i + ch]) / ch for i in range(0, len(vals) - ch + 1, ch)]
    if sr != 16000:
        ratio = 16000 / sr
        vals = [vals[int(i / ratio)] for i in range(int(len(vals) * ratio))]
    return vals


def energy_mask(vals):
    frames = []
    for i in range(0, max(0, len(vals) - WIN), HOP):
        seg = vals[i:i + WIN]
        rms = math.sqrt(sum(v * v for v in seg) / len(seg) + 1e-12)
        frames.append(20 * math.log10(rms + 1e-9))
    if not frames:
        return []
    ordered = sorted(frames)
    floor = ordered[int(0.10 * (len(ordered) - 1))]
    loud = ordered[int(0.95 * (len(ordered) - 1))]
    # A fixed 8 dB lift can sit under a quiet talker and above a hissy room, so
    # the threshold leans on how far this clip's speech rises above its floor.
    lift = min(max(6.0, (loud - floor) * 0.35), 14.0)
    return [f > floor + lift for f in frames]


def whisperglow(path):
    with open(path, "rb") as f:
        body = f.read()
    base = os.environ.get("WG_URL", "http://127.0.0.1:8080").rstrip("/")
    req = urllib.request.Request(
        base + "/v1/detect?format=wav&windows=1",
        data=body, method="POST")
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def main():
    rows = []
    for path in sorted(sys.argv[1:]):
        name = os.path.basename(path).replace(".wav", "")
        vals = read_mono(path)
        ref = energy_mask(vals)
        got = whisperglow(path)
        prob = got.get("windows") or []
        hyp = [p >= 0.5 for p in prob]
        n = min(len(ref), len(hyp))
        ref, hyp = ref[:n], hyp[:n]
        if n == 0:
            rows.append((name, 0, 0, 0, 0, 0))
            continue
        both = sum(1 for a, b in zip(ref, hyp) if a and b)
        agree = sum(1 for a, b in zip(ref, hyp) if a == b) / n
        prec = both / max(1, sum(hyp))
        rec = both / max(1, sum(ref))
        rows.append((name, got["duration"], got["speech_ratio"], agree, prec, rec))

    print(f"{'language':12} {'secs':>6} {'ratio':>6} {'agree':>6} {'prec':>6} {'rec':>6}")
    for name, dur, ratio, agree, prec, rec in rows:
        print(f"{name:12} {dur:6.1f} {ratio:6.3f} {agree:6.3f} {prec:6.3f} {rec:6.3f}")
    if rows:
        finite = [r for r in rows if r[3]]
        print(f"\nmean agreement {sum(r[3] for r in finite)/len(finite):.3f} "
              f"spread {min(r[3] for r in finite):.3f}-{max(r[3] for r in finite):.3f}")


if __name__ == "__main__":
    main()

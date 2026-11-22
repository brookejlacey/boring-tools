#!/usr/bin/env python3
"""check-sync.py: prove every cut's sound and picture came from the same moment.

verify.py proves the CONTAINER is sound: frame count, durations, timestamps on
the grid. It cannot see a cut whose audio is three frames late against its own
picture, because both streams can be perfectly regular and still disagree. This
measures that, per cut, against the source:

  AUDIO  cross-correlate the render's audio for the cut against the source audio
         around the src_start timeline.tsv claims; the peak lag is the error,
         to the sample.
  VIDEO  rebuild each cut from the take with the exact crop timeline.tsv
         records, and compare every output frame pixel for pixel with the take's
         frame its time claims and the frames either side. The best match, in
         whole frames, is the error. Pixels that match no candidate (captions,
         cards, a cutaway) are left out; a cut hidden on nearly every frame is
         "covered" and fails unless --allow-covered. A timeline written before
         the crop column existed falls back to a shrunken pattern match, which
         can misread a still close-up by a frame.
  START  the gap between the cut's source time and the start of the frame its
         picture opens on, from timestamps. A cut that starts mid-frame puts
         the picture up to a frame ahead of its own sound.

Lip sync error per cut = audio lag - (video lag + start gap). If both are ~0 the render keeps
the source's own A/V relationship on every cut.

Source frames are mapped by their REAL presentation timestamps: phone footage is
variable frame rate (29.993 avg on a "30fps" take), so index/30 drifts by frames
over a minute and would report a correct render as broken.

  python3 scripts/check-sync.py SOURCE.MOV CLIP.mp4 [--timeline CLIP.timeline.tsv] [--allow-covered]

Exits non-zero if any cut misses tolerance (audio 5ms, video 0.5 frame, lip
sync 20ms).
"""
import argparse
import os
import re
import subprocess
import sys

import cv2
import numpy as np

SR = 48000
SCALE = 0.25                  # source analysed at 480x270
LEVELS = {"wide": 1.00, "mid": 1.20, "close": 1.42}   # as assemble-cuts.py
TOP = 0.60                    # match only above the caption band
EDGE = 0.15                   # seconds kept clear of each join for audio
SEARCH_A = 0.25               # audio lag search, seconds
SEARCH_V = 4                  # video offset search, frames
TOL_A_MS, TOL_V_FR, TOL_AV_MS = 5.0, 0.5, 20.0
TIE = 0.0005                  # match scores this close are a tie
CMP = 4                       # exact check compares at 1/CMP of the clip's size
MATCH_GREY = 16               # a pixel within this of some candidate is footage
MIN_SEEN = 0.20               # under this share of footage pixels, a frame is covered
GAP = 2.0                     # best candidate must beat the next by this ratio
MIN_SAMPLES = 3               # fewer decided frames than this is no verdict


def run(cmd):
    return subprocess.run(cmd, capture_output=True, check=True).stdout


def audio(path):
    raw = run(["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-vn", "-ac", "1",
               "-ar", str(SR), "-f", "f32le", "-"])
    return np.frombuffer(raw, np.float32)


def pts(path):
    """Presentation times of the frames the decoder outputs, sorted. A packet
    flagged D (discard) never becomes a frame; counting one shifts every later
    frame index."""
    out = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
               "packet=pts_time,flags", "-of", "csv=p=0", path]).decode()
    t = []
    for line in out.split():
        x, _, flags = line.partition(",")
        if x and x != "N/A" and "D" not in flags:
            t.append(float(x))
    return np.array(sorted(t))


def frames(path, w, h):
    raw = run(["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-an",
               "-fps_mode", "passthrough", "-vf", f"scale={w}:{h},format=gray",
               "-f", "rawvideo", "-"])
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w)


def dims(path):
    out = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
               "stream=width,height:stream_side_data=rotation", "-of",
               "default=nw=1", path]).decode()
    w = int(re.search(r"width=(\d+)", out)[1]); h = int(re.search(r"height=(\d+)", out)[1])
    rot = re.search(r"rotation=(-?\d+)", out)
    if rot and abs(int(rot[1])) % 180 == 90:
        w, h = h, w
    return w, h


def load_timeline(path):
    rows = []
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        f = line.rstrip("\n").split("\t")
        rows.append({"id": f[0], "out": float(f[1]), "src": float(f[2]),
                     "frames": int(f[3]), "dur": float(f[4]), "frame": f[5],
                     "label": f[6] if len(f) > 6 else "",
                     "crop": crop_of(f[7]) if len(f) > 7 else None})
    return rows


def crop_of(text):
    m = re.fullmatch(r"(\d+)x(\d+)\+(\d+)\+(\d+)", text.strip())
    return tuple(int(v) for v in m.groups()) if m else None


def source_crops(src, src_t, c, cmp_w, cmp_h, pad):
    """The take's frames around a cut, cropped exactly as assemble-cuts.py
    cropped them and scaled to the comparison size. Returns (first index, stack)."""
    cw, ch, x, y = c["crop"]
    k0 = max(0, nearest(src_t, c["src"]) - pad)
    k1 = min(len(src_t), nearest(src_t, c["src"] + c["dur"]) + pad + 1)
    # trim edges half a frame before a frame's own time, so no frame sits on one
    a0 = src_t[k0] - 0.005
    a1 = src_t[k1] - 0.005 if k1 < len(src_t) else src_t[-1] + 1.0
    raw = run(["ffmpeg", "-nostdin", "-v", "error", "-copyts",
               "-ss", f"{max(0.0, a0 - 2.0):.6f}", "-i", src, "-an",
               "-fps_mode", "passthrough",
               "-vf", f"trim=start={a0:.6f}:end={a1:.6f},crop={cw}:{ch}:{x}:{y},"
                      f"scale={cmp_w}:{cmp_h}:flags=area,format=gray",
               "-f", "rawvideo", "-"])
    stack = np.frombuffer(raw, np.uint8).reshape(-1, cmp_h, cmp_w)
    if len(stack) != k1 - k0:
        sys.exit(f"cut {c['id']}: decoded {len(stack)} source frames for {k1 - k0} timestamps")
    return k0, stack


def exact_lag(out_f, src, src_t, out_fps, c, rows):
    """Whole-frame offset from the exact crop. Each output frame is compared
    pixel for pixel with the take's frame its time claims and its neighbours.
    Pixels that match no candidate (a caption, a card, a b-roll cutaway) are
    left out, and a frame is only counted when the best candidate beats the
    next by GAP: on a correct render that gap runs 20-50x, while a still
    close-up fools a shrunken pattern match by a frame."""
    cmp_h, cmp_w = out_f.shape[1:]
    k0, stack = source_crops(src, src_t, c, cmp_w, cmp_h, SEARCH_V + 2)
    stack = stack[:, :rows].astype(np.float32)
    first = int(round(c["out"] * out_fps))
    votes, gaps, sampled = [], [], 0
    for j in range(first + 1, first + c["frames"] - 1):
        sampled += 1
        o = out_f[j, :rows].astype(np.float32)
        i = nearest(src_t, c["src"] + (j - first) / out_fps) - k0
        ks = [k for k in range(-SEARCH_V, SEARCH_V + 1) if 0 <= i + k < len(stack)]
        d = np.abs(stack[[i + k for k in ks]] - o)
        mask = d.min(axis=0) < MATCH_GREY
        if mask.mean() < MIN_SEEN:
            continue
        err = np.array([(dk[mask] ** 2).mean() for dk in d])
        order = np.argsort(err)
        gap = (err[order[1]] + 1.0) / (err[order[0]] + 1.0)
        if gap < GAP:
            continue
        votes.append(ks[order[0]])
        gaps.append(gap)
    if len(votes) < MIN_SAMPLES:
        return None, f"{len(votes)}/{sampled}", 0.0
    lv = max(set(votes), key=votes.count)
    return lv, f"{len(votes)}/{sampled}", float(np.median(gaps))


def audio_lag(out_a, src_a, c):
    a0, a1 = c["out"] + EDGE, c["out"] + c["dur"] - EDGE
    seg = out_a[int(a0 * SR):int(a1 * SR)]
    s0 = int((c["src"] + EDGE - SEARCH_A) * SR)
    ref = src_a[max(0, s0):s0 + len(seg) + int(2 * SEARCH_A * SR)]
    n = 1 << int(np.ceil(np.log2(len(ref) + len(seg))))
    xc = np.fft.irfft(np.fft.rfft(ref, n) * np.conj(np.fft.rfft(seg, n)), n)
    xc = xc[:len(ref) - len(seg) + 1]
    k = int(np.argmax(xc))
    peak = xc[k] / (np.linalg.norm(seg) * np.linalg.norm(ref[k:k + len(seg)]) + 1e-12)
    # positive = render audio sits LATER in the source than claimed
    return (k + max(0, s0) - int((c["src"] + EDGE) * SR)) / SR * 1000, peak


def video_lag(out_f, src_f, src_t, out_fps, c, src_w, src_h):
    ch = src_h / LEVELS[c["frame"]] * SCALE
    cw = ch * out_f.shape[2] / out_f.shape[1]
    th = int(round(ch * TOP))
    first = int(round(c["out"] * out_fps))
    picks = range(first + 2, first + c["frames"] - 2, max(1, c["frames"] // 8))
    scores = np.zeros(2 * SEARCH_V + 1)
    for j in picks:
        tmpl = cv2.resize(out_f[j], (int(round(cw)), int(round(ch))),
                          interpolation=cv2.INTER_AREA)[:th]
        want = c["src"] + (j - first) / out_fps
        # the source frame that STARTS nearest `want`: the rule ffmpeg's fps
        # filter resamples a variable-rate take with. The frame on screen at
        # `want` (last one begun at or before it) is the wrong model: on a phone
        # take whose frames start a few ms off the 30fps grid it expects the
        # previous frame, and a still close-up, where neighbours barely differ,
        # then reads a cut that matches frame for frame as half a frame late.
        i0 = nearest(src_t, want)
        for n, k in enumerate(range(-SEARCH_V, SEARCH_V + 1)):
            i = min(max(i0 + k, 0), len(src_f) - 1)
            scores[n] += cv2.matchTemplate(src_f[i], tmpl, cv2.TM_CCOEFF_NORMED).max()
    scores /= len(picks)
    b = int(np.argmax(scores))
    # A still shot matches its neighbours equally well. When the claimed
    # frame scores within TIE of the best, the footage cannot tell them apart,
    # so it is no evidence of a shift: keep the claim.
    if scores[SEARCH_V] >= scores[b] - TIE:
        b = SEARCH_V
    # Whole frames only. A render shows whole source frames, so a sub-frame
    # fit between neighbours measures noise, worst on a still shot. The part of
    # an offset smaller than a frame is the cut's start phase, measured exactly
    # in main() from timestamps.
    return b - SEARCH_V, scores[b], scores[b] - np.delete(scores, b).max()


def nearest(src_t, t):
    i = int(np.searchsorted(src_t, t))
    if i > 0 and (i == len(src_t) or t - src_t[i - 1] <= src_t[i] - t):
        i -= 1
    return i


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("clip")
    ap.add_argument("--timeline")
    ap.add_argument("--allow-covered", action="store_true",
                    help="pass a cut whose picture is hidden on nearly every frame "
                         "(a full-frame cutaway) on its sound alone")
    a = ap.parse_args()
    tl = a.timeline or re.sub(r"(-cc)?\.mp4$", ".timeline.tsv", a.clip)
    cuts = load_timeline(tl)

    sw, sh = dims(a.source)
    ow, oh = dims(a.clip)
    # exact rational rate, NOT 1/median(diff(pts)): pts_time is printed to the
    # microsecond, so that reads 30.0003 and drifts ~20us over a cut, which is
    # enough to flip a frame that begins exactly on a cut point.
    num, den = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                    "stream=r_frame_rate", "-of", "default=nw=1:nk=1", a.clip]).decode().split()[0].split("/")
    out_fps = int(num) / int(den)
    src_t = pts(a.source)
    exact = all(c["crop"] for c in cuts)
    if exact:
        out_f = frames(a.clip, ow // CMP, oh // CMP)
        rows = int(out_f.shape[1] * TOP)
    else:
        print("# timeline has no crop column (rendered before it existed): "
              "falling back to a shrunken pattern match, which can misread a still close-up",
              file=sys.stderr)
        src_f = frames(a.source, int(sw * SCALE), int(sh * SCALE))
        out_f = frames(a.clip, int(ow * SCALE * 0.5), int(oh * SCALE * 0.5))
        if len(src_f) != len(src_t):
            sys.exit(f"source decoded {len(src_f)} frames for {len(src_t)} timestamps")
    src_a, out_a = audio(a.source), audio(a.clip)

    print(f"# {os.path.basename(a.clip)} vs {os.path.basename(a.source)}  "
          f"(source {len(src_t)} frames, {len(src_t) / src_t[-1]:.3f} avg fps)")
    print("id   frame   label                       audio_ms  corr   video_fr  start_ms  "
          + ("decided   gap" if exact else "match  margin") + "   av_ms  check")
    bad = 0
    for c in cuts:
        la, pa = audio_lag(out_a, src_a, c)
        if exact:
            lv, m1, m2 = exact_lag(out_f, a.source, src_t, out_fps, c, rows)
            col = f"{m1:>7s}  {m2:5.1f}x"
        else:
            lv, m1, m2 = video_lag(out_f, src_f, src_t, out_fps, c, sw, sh)
            col = f"{m1:.3f}  {m2:.4f}"
        if lv is None:
            ok = a.allow_covered and abs(la) <= TOL_A_MS
            bad += not ok
            print(f"{c['id']}  {c['frame']:6s}  {c['label'][:26]:26s}  {la:+8.2f}  {pa:.3f}  "
                  f"{'covered':>8s}  {'':8s}  {col}  {'':6s}  {'PASS' if ok else 'FAIL'}")
            continue
        # The picture starts on the frame nearest src, the sound exactly at src:
        # any gap between the two is lip-sync error no frame match can see.
        phase = (src_t[nearest(src_t, c["src"])] - c["src"]) * 1000
        av = la - (lv * 1000 / out_fps + phase)
        ok = abs(la) <= TOL_A_MS and abs(lv) <= TOL_V_FR and abs(av) <= TOL_AV_MS
        bad += not ok
        print(f"{c['id']}  {c['frame']:6s}  {c['label'][:26]:26s}  {la:+8.2f}  {pa:.3f}  "
              f"{lv:+8d}  {phase:+8.1f}  {col}  {av:+6.1f}  {'PASS' if ok else 'FAIL'}")
    print(f"\n{len(cuts) - bad}/{len(cuts)} cuts in sync "
          f"(tolerance audio {TOL_A_MS:g}ms, video {TOL_V_FR:g} frame, lip sync {TOL_AV_MS:g}ms)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""check-sync.py: prove every cut's sound and picture came from the same moment.

verify.py proves the CONTAINER is sound: frame count, durations, timestamps on
the grid. It cannot see a cut whose audio is three frames late against its own
picture, because both streams can be perfectly regular and still disagree. This
measures that, per cut, against the source:

  AUDIO  cross-correlate the render's audio for the cut against the source audio
         around the src_start timeline.tsv claims; the peak lag is the error,
         to the sample.
  VIDEO  template-match render frames back into the source (the framing level
         gives the crop scale, the match finds its position) at a range of frame
         offsets; the best offset, in whole frames, is the error. The caption
         band is masked out, so captioned renders check cleanly.
  START  the gap between the cut's source time and the start of the frame its
         picture opens on, from timestamps. A cut that starts mid-frame puts
         the picture up to a frame ahead of its own sound.

Lip sync error per cut = audio lag - (video lag + start gap). If both are ~0 the render keeps
the source's own A/V relationship on every cut.

Source frames are mapped by their REAL presentation timestamps: phone footage is
variable frame rate (29.993 avg on a "30fps" take), so index/30 drifts by frames
over a minute and would report a correct render as broken.

  python3 scripts/check-sync.py SOURCE.MOV CLIP.mp4 [--timeline CLIP.timeline.tsv]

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


def run(cmd):
    return subprocess.run(cmd, capture_output=True, check=True).stdout


def audio(path):
    raw = run(["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-vn", "-ac", "1",
               "-ar", str(SR), "-f", "f32le", "-"])
    return np.frombuffer(raw, np.float32)


def pts(path):
    out = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
               "packet=pts_time", "-of", "csv=p=0", path]).decode()
    return np.array(sorted(float(x) for x in out.split() if x and x != "N/A"))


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
                     "label": f[6] if len(f) > 6 else ""})
    return rows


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
    a = ap.parse_args()
    tl = a.timeline or re.sub(r"(-cc)?\.mp4$", ".timeline.tsv", a.clip)
    cuts = load_timeline(tl)

    sw, sh = dims(a.source)
    ow, oh = dims(a.clip)
    out_t = pts(a.clip)
    # exact rational rate, NOT 1/median(diff(pts)): pts_time is printed to the
    # microsecond, so that reads 30.0003 and drifts ~20us over a cut, which is
    # enough to flip a frame that begins exactly on a cut point.
    num, den = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                    "stream=r_frame_rate", "-of", "default=nw=1:nk=1", a.clip]).decode().split()[0].split("/")
    out_fps = int(num) / int(den)
    src_t = pts(a.source)
    src_f = frames(a.source, int(sw * SCALE), int(sh * SCALE))
    out_f = frames(a.clip, int(ow * SCALE * 0.5), int(oh * SCALE * 0.5))
    if len(src_f) != len(src_t):
        sys.exit(f"source decoded {len(src_f)} frames for {len(src_t)} timestamps")
    src_a, out_a = audio(a.source), audio(a.clip)

    print(f"# {os.path.basename(a.clip)} vs {os.path.basename(a.source)}  "
          f"(source {len(src_t)} frames, {len(src_t) / src_t[-1]:.3f} avg fps)")
    print("id   frame   label                       audio_ms  corr   video_fr  start_ms  match  margin   av_ms  check")
    bad = 0
    for c in cuts:
        la, pa = audio_lag(out_a, src_a, c)
        lv, mv, margin = video_lag(out_f, src_f, src_t, out_fps, c, sw, sh)
        # The picture starts on the frame nearest src, the sound exactly at src:
        # any gap between the two is lip-sync error no frame match can see.
        phase = (src_t[nearest(src_t, c["src"])] - c["src"]) * 1000
        av = la - (lv * 1000 / out_fps + phase)
        ok = abs(la) <= TOL_A_MS and abs(lv) <= TOL_V_FR and abs(av) <= TOL_AV_MS
        bad += not ok
        print(f"{c['id']}  {c['frame']:6s}  {c['label'][:26]:26s}  {la:+8.2f}  {pa:.3f}  "
              f"{lv:+8d}  {phase:+8.1f}  {mv:.3f}  {margin:.4f}  {av:+6.1f}  {'PASS' if ok else 'FAIL'}")
    print(f"\n{len(cuts) - bad}/{len(cuts)} cuts in sync "
          f"(tolerance audio {TOL_A_MS:g}ms, video {TOL_V_FR:g} frame, lip sync {TOL_AV_MS:g}ms)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

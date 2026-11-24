#!/usr/bin/env python3
"""
bursts_to_png.py - turn collected burst npz files into the per-frame PNGs
that analyze/calibrate.py reads.

Input  (one directory per camera, as copied from the Pis):
    <src>/e00/e00_burst0001_....npz  ...
Output:
    <dst>/e00/e00_<NNNNNN>_<timestamp>.png   8-bit grey

<NNNNNN> is the frame's position in the camera's whole recording (bursts in
file-name order, frames in order inside each). Every camera answers the same
trigger pulses, so the same number is the same instant on all cameras -
that is what calibrate.py pairs for the relative poses. This only holds when
every camera recorded the same number of frames, so the script counts first
and stops if they differ (override with --allow-mismatch).

The 10-bit raw is black-level subtracted and stretched per frame between the
--lo and --hi percentiles into 0..255; the ChArUco detector needs contrast,
not radiometry.

Some cameras deliver corrupted pixels (isolated wrong values, often in dashes
along a row), which pull the detected corners off by several px. Pixels
outside the range of their surroundings are replaced by the local median;
all others are left untouched (--no-despike to skip). The share of replaced
pixels is printed per camera. Fine scene detail and noise alone give up to
about 0.5 %; a camera far above the others has corrupted data, and the same
corruption is in its measurement bursts.

Usage:
    python construct/bursts_to_png.py collected_data/calib_20261125
    python construct/bursts_to_png.py <src> --dst <dst> --step 2
"""

import argparse
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "analyze"))
from raw10 import load_burst  # noqa: E402

CAM_RE = re.compile(r"^e\d{2}$")


def frame_count(path: Path) -> int:
    with np.load(path) as d:
        return len(d["timestamps"])      # one per frame, without reading the frames


def despike(img: np.ndarray, tol: int = 12):
    """Replace corrupted pixels of a uint8 image -> (image, number replaced).

    A pixel is corrupted when it lies more than tol outside the min..max of
    the 5x5-median image over its 3x3 neighbourhood; real edges stay inside.
    """
    med = cv2.medianBlur(img, 5)
    k = np.ones((3, 3), np.uint8)
    lo, hi = cv2.erode(med, k).astype(np.int16), cv2.dilate(med, k).astype(np.int16)
    v = img.astype(np.int16)
    bad = (v > hi + tol) | (v < lo - tol)
    return np.where(bad, med, img), int(bad.sum())


def to_u8(frame: np.ndarray, lo: float, hi: float) -> np.ndarray:
    f = frame.astype(np.float32)
    a, b = np.percentile(f[::4, ::4], (lo, hi))
    if b <= a:
        b = a + 1.0
    return np.clip((f - a) * (255.0 / (b - a)), 0, 255).astype(np.uint8)


def convert_camera(cam, files, out, step, lo, hi, clean):
    """Write one camera's PNGs -> (cam, number written, % of pixels replaced)."""
    out.mkdir(parents=True, exist_ok=True)
    n = written = replaced = pixels = 0
    for p in files:
        frames, ts, _ = load_burst(p)
        for f, t in zip(frames, ts):
            if n % step == 0:
                img = to_u8(f, lo, hi)
                if clean:
                    img, bad = despike(img)
                    replaced += bad
                pixels += img.size
                png = out / f"{cam}_{n:06d}_{t}.png"
                if not cv2.imwrite(str(png), img):
                    raise OSError(f"could not write {png}")
                written += 1
            n += 1
    return cam, written, 100.0 * replaced / max(pixels, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("--dst", type=Path, help="default: <src>_png")
    ap.add_argument("--step", type=int, default=1, help="keep every n-th frame")
    ap.add_argument("--lo", type=float, default=0.5)
    ap.add_argument("--hi", type=float, default=99.5)
    ap.add_argument("--allow-mismatch", action="store_true")
    ap.add_argument("--no-despike", action="store_true",
                    help="keep corrupted pixels as they are")
    ap.add_argument("--jobs", type=int, default=4, help="cameras converted in parallel")
    args = ap.parse_args()

    dst = args.dst or args.src.with_name(args.src.name + "_png")
    cams = sorted(d for d in args.src.iterdir() if d.is_dir() and CAM_RE.match(d.name))
    if not cams:
        sys.exit(f"no eXX directories in {args.src}")

    files = {c.name: sorted(c.glob("*.npz")) for c in cams}
    counts = {c: sum(frame_count(p) for p in fs) for c, fs in files.items()}
    for c in counts:
        print(f"  {c}: {len(files[c])} files, {counts[c]} frames")
    if len(set(counts.values())) != 1:
        msg = "frame totals differ between cameras - frame numbers would not line up"
        if not args.allow_mismatch:
            sys.exit("STOP: " + msg)
        print("WARNING: " + msg)

    # calibrate.py reads every PNG it finds, so never mix two conversions.
    if any(next((dst / c).glob("*.png"), None) for c in files):
        sys.exit(f"STOP: {dst} already holds PNGs - remove them or give another --dst")

    with ProcessPoolExecutor(args.jobs) as pool:
        jobs = [pool.submit(convert_camera, c, fs, dst / c, args.step,
                            args.lo, args.hi, not args.no_despike)
                for c, fs in files.items()]
        for j in jobs:
            c, written, pct = j.result()
            note = "" if args.no_despike else f", {pct:.3f} % of pixels replaced"
            print(f"  {c}: wrote {written} PNG -> {dst / c}{note}", flush=True)


if __name__ == "__main__":
    main()

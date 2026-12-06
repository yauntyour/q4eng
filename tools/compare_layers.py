#!/usr/bin/env python3
"""Compare per-layer hidden states: Python reference (.npy) vs engine (raw .f32)."""
import argparse
import glob
import os

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--engine", required=True)
    ap.add_argument("--hidden", type=int, default=8192)
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.engine, "layer_*.f32")))
    print(f"{'layer':>5}  {'cos':>8}  {'maxabs':>9}  {'ref_std':>8}  {'eng_std':>8}")
    for f in files:
        idx = int(os.path.basename(f).split("_")[1].split(".")[0])
        ref_p = os.path.join(args.ref, f"layer_{idx:02d}.npy")
        if not os.path.exists(ref_p):
            continue
        ref = np.load(ref_p).astype(np.float64)
        eng = np.fromfile(f, dtype=np.float32).reshape(ref.shape).astype(np.float64)
        a = ref.reshape(-1)
        b = eng.reshape(-1)
        cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        maxabs = float(np.abs(a - b).max())
        print(f"{idx:>5}  {cos:8.6f}  {maxabs:9.5f}  {ref.std():8.4f}  {eng.std():8.4f}")


if __name__ == "__main__":
    main()

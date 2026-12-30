#!/usr/bin/env python3
"""SOTA CPU benchmark: SciPy 1.18.1 scipy.ndimage.distance_transform_edt (exact 3D Maurer/Meijster EDT)
on the exact same 128x128x128 24-sphere volume as examples/edt_3d."""

import time
import numpy as np
from scipy.ndimage import distance_transform_edt


def make_scene(n=128):
    rng = 0xD1B54A32D192ED03
    mask64 = (1 << 64) - 1
    cx, cy, cz, cr2 = [], [], [], []
    for _ in range(24):
        rng = (rng * 6364136223846793005 + 1442695040888963407) & mask64
        cx.append(((rng >> 33) & 0xFFFF) % n)
        rng = (rng * 6364136223846793005 + 1442695040888963407) & mask64
        cy.append(((rng >> 33) & 0xFFFF) % n)
        rng = (rng * 6364136223846793005 + 1442695040888963407) & mask64
        cz.append(((rng >> 33) & 0xFFFF) % n)
        rng = (rng * 6364136223846793005 + 1442695040888963407) & mask64
        rad = (n // 16) + (((rng >> 33) & 0xFFFF) % (n // 16 + 1))
        cr2.append(rad * rad)

    zz, yy, xx = np.ogrid[:n, :n, :n]
    # SciPy distance_transform_edt computes distance to nearest 0 (background), so 0 = obstacle, 1 = free.
    free = np.ones((n, n, n), dtype=np.uint8)
    for s in range(24):
        hit = (xx - cx[s]) ** 2 + (yy - cy[s]) ** 2 + (zz - cz[s]) ** 2 <= cr2[s]
        free[hit] = 0
    return free


def main():
    n = 128
    free = make_scene(n)
    total = n * n * n

    # Warmup
    d = distance_transform_edt(free)
    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        d = distance_transform_edt(free)
        times.append(time.perf_counter() - t0)
    med = float(np.median(times))
    gvox = total / (med * 1e9)
    d2 = np.rint(d * d).astype(np.int64)
    print(
        f"SciPy 1.18.1 distance_transform_edt ({n}^3): {med*1e3:.2f} ms | "
        f"{gvox:.4f} G vox/s | d2_sum={int(d2.sum())} | max_d2={int(d2.max())}"
    )


if __name__ == "__main__":
    main()

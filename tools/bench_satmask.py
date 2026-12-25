"""Telítettségi maszk valódi beégett felvételen: két stack összevetése (igazság nélkül).

Használat: python tools/bench_satmask.py <stack_maszkkal.tif> <stack_maszk_nelkul.tif> [--png ábra.png]
Mutatók fényességi sávonként (a maszkos stack fényessége szerint, a korongon):
  - részlet: a DoG(1–4 px) sáv szórása a sáv átlagához viszonyítva (relatív helyi kontraszt)
  - lapítottság: a sávban a 3×3 helyi szórás < 0,2% pixelek aránya (beégett, struktúra nélküli folt)
  - >0,95 pixelek aránya
A közepes fényességű sáv a kontroll: ott a két stacknek közel egyformának kell lennie.
"""
import os
import sys
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from holdstack import sharpen as sh  # noqa: E402
from psf_terkep import moon_mask  # noqa: E402


def load(p):
    return cv2.imread(p, -1).astype(np.float32) / 65535


def main():
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    png = sys.argv[sys.argv.index("--png") + 1] if "--png" in sys.argv else None
    A, B = load(a[0]), load(a[1])
    h, w = (min(A.shape[0], B.shape[0]) // 2) * 2, (min(A.shape[1], B.shape[1]) // 2) * 2   # páros méret: a
    A, B = A[:h, :w], B[:h, :w]                                # phaseCorrelate páratlannál fél px-t téved
    LA, LB = sh.lum(A), sh.lum(B)
    m = moon_mask(LA)
    # a két stack illesztése (fáziskorreláció; a referenciakocka azonos, eltérés legfeljebb ~1 px)
    # eltolás a korong közepének 1024×1024-es kivágásán (teljes, nem 2-hatvány méreten az OpenCV
    # fáziskorrelációja azonos képre is fél px-t adhat)
    ys, xs = np.nonzero(m)
    cy, cx = int(ys.mean()), int(xs.mean())
    y0, x0 = max(0, cy - 512), max(0, cx - 512)
    ca, cb = LA[y0:y0 + 1024, x0:x0 + 1024].copy(), LB[y0:y0 + 1024, x0:x0 + 1024].copy()
    (dx, dy), _ = cv2.phaseCorrelate(ca, cb, cv2.createHanningWindow(ca.shape[::-1], cv2.CV_32F))
    if np.hypot(dx, dy) > 0.3:
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        LB = cv2.warpAffine(LB, M, LB.shape[::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        B = cv2.warpAffine(B, M, LB.shape[::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    print(f"eltolás a két stack közt: {dx:+.2f}, {dy:+.2f} px")
    inner = cv2.erode(m.astype(np.uint8), np.ones((41, 41), np.uint8)).astype(bool)
    q = np.percentile(LA[inner], [50, 80, 95, 99])
    bands = {"közepes (50–80%)": (q[0], q[1]), "fényes (80–95%)": (q[1], q[2]),
             "legfényesebb (95–99%)": (q[2], q[3]), "csúcs (>99%)": (q[3], 9)}
    print(f"{'sáv':24s} {'részlet maszk/nélk.':>22s} {'lapos maszk/nélk.':>22s} {'átlag maszk/nélk.':>20s}")
    for name, (lo, hi) in bands.items():
        sel = inner & (LA >= lo) & (LA < hi)
        sel = cv2.dilate(sel.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & inner
        r = []
        for L in (LA, LB):
            d = cv2.GaussianBlur(L, (0, 0), 1) - cv2.GaussianBlur(L, (0, 0), 4)
            det = float(d[sel].std() / max(L[sel].mean(), 1e-4))
            mu = cv2.blur(L, (3, 3)); sd = np.sqrt(np.maximum(cv2.blur(L * L, (3, 3)) - mu * mu, 0))
            flat = float((sd[sel] < 0.002).mean())
            r.append((det, flat, float(L[sel].mean())))
        print(f"{name:24s} {r[0][0]:10.4f} / {r[1][0]:.4f} {r[0][1]:12.3%} / {r[1][1]:.3%} "
              f"{r[0][2]:10.4f} / {r[1][2]:.4f}")
    for nm, X in (("maszkkal", A), ("maszk nélkül", B)):
        mx = X.max(axis=2) if X.ndim == 3 else X
        print(f"  {nm:13s} >0,95: {(mx[m] > 0.95).mean():.4%}   >0,90: {(mx[m] > 0.90).mean():.4%}   max {mx[m].max():.3f}")
    if png:
        # a legfényesebb terület két kivágása egymás mellett, erősen kontrasztozva a csúcsfényekre
        sm = cv2.GaussianBlur(np.where(inner, LA, 0), (0, 0), 40)
        y, x = np.unravel_index(int(np.argmax(sm)), sm.shape)
        y = int(np.clip(y, 200, LA.shape[0] - 200)); x = int(np.clip(x, 200, LA.shape[1] - 200))
        lo_, hi_ = q[1], max(float(LA[inner].max()), q[3] + 1e-3)
        tiles = []
        for X in (A, B):
            c = X[y - 200:y + 200, x - 200:x + 200]
            tiles.append(np.clip((c - lo_) / (hi_ - lo_), 0, 1))
            tiles.append(np.clip(c / 0.9, 0, 1))
        top = np.hstack([np.pad(tiles[1], ((4, 4), (4, 4), (0, 0))), np.pad(tiles[3], ((4, 4), (4, 4), (0, 0)))])
        bot = np.hstack([np.pad(tiles[0], ((4, 4), (4, 4), (0, 0))), np.pad(tiles[2], ((4, 4), (4, 4), (0, 0)))])
        cv2.imwrite(png, (np.vstack([top, bot]) * 255).astype(np.uint8))
        print(f"ábra: {png} (bal: maszkkal, jobb: maszk nélkül; alsó sor: csúcsfény-kontraszt)")


if __name__ == "__main__":
    main()

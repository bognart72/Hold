"""A perem-PSF szögfüggése egy kész stacken: szektoronkénti erf-illesztés + félbontásos zajbecslés.

Használat: python tools/psf_terkep.py <stack.tif> [...]
Szektoronként (alap 30°) a szöget két, egymásba fésült félre bontjuk (páros / páratlan profilok):
a két fél eltérése a mérési zaj. Ha a szektorok közti szórás jóval nagyobb a zajnál, a PSF valóban
helyfüggő. Egy síkot (σ = a + b·x + c·y) is illeszt a perempontokra.
"""
import sys
import os
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from holdstack import sharpen as sh  # noqa: E402


def moon_mask(L):
    m = (L > 0.15 * np.percentile(L, 99.5)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    cnts, _ = cv2.findContours((lab == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    f = np.zeros(L.shape, np.uint8)
    cv2.drawContours(f, cnts, -1, 1, -1)
    return f.astype(bool)


def main():
    sek = 30
    for path in sys.argv[1:]:
        img = cv2.imread(path, -1).astype(np.float32)
        img /= 65535 if img.max() > 255 else 255
        L = sh.lum(img)
        m = moon_mask(L)
        f = sh.fit_limb(m)
        cx, cy, R, P = f
        ang_all = np.sort(np.arctan2(P[:, 1] - cy, P[:, 0] - cx))
        s0 = sh.limb_psf_sigma(L, m)
        # R finomítás ugyanúgy, mint a limb_psf_sigma-ban
        rr = np.arange(-60, 60.1, 0.5)
        a_ = ang_all[:: max(1, len(ang_all) // 720)]
        xs = (cx + (R + rr[None, :]) * np.cos(a_[:, None])).astype(np.float32)
        ys = (cy + (R + rr[None, :]) * np.sin(a_[:, None])).astype(np.float32)
        med = np.median(cv2.remap(L, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT), 0)
        med = cv2.GaussianBlur(med[None, :].astype(np.float32), (0, 0), sigmaX=2.0, sigmaY=0.01)[0]
        R2 = R + float(rr[int(np.argmin(np.gradient(med)))])
        print(f"\n{os.path.basename(path)}  R={R:.0f}  globális σ={s0}")
        print(" szektor   n    σ      σ(páros) σ(ptl)  x/R    y/R")
        rows = []
        for a0 in range(-180, 180, sek):
            sel = ang_all[(ang_all >= np.radians(a0)) & (ang_all < np.radians(a0 + sek))]
            if len(sel) < 120:
                continue
            sel = sel[:: max(1, len(sel) // 240)]
            s, n = sh.edge_sigma(L, cx, cy, R2, sel)
            se, _ = sh.edge_sigma(L, cx, cy, R2, sel[0::2])
            so, _ = sh.edge_sigma(L, cx, cy, R2, sel[1::2])
            am = np.radians(a0 + sek / 2)
            if s is None:
                continue
            rows.append((s, se, so, np.cos(am), np.sin(am)))
            print(f" {a0:4d}°  {n:4d}  {s:5.2f}   {se or 0:5.2f}   {so or 0:5.2f}  {np.cos(am):+.2f}  {np.sin(am):+.2f}")
        if len(rows) >= 3:
            r = np.array([[x if x is not None else np.nan for x in row] for row in rows], float)
            zaj = np.nanstd(r[:, 1] - r[:, 2]) / np.sqrt(2) / np.sqrt(2)  # egy fél zaja → teljes szektor
            A = np.c_[np.ones(len(r)), r[:, 3], r[:, 4]]
            c, *_ = np.linalg.lstsq(A, r[:, 0], rcond=None)
            res = r[:, 0] - A @ c
            print(f" szektorok közti szórás {np.std(r[:, 0]):.3f}, becsült mérési zaj {zaj:.3f}; "
                  f"sík: σ = {c[0]:.2f} {c[1]:+.2f}·x/R {c[2]:+.2f}·y/R (maradék {np.std(res):.3f})")


if __name__ == "__main__":
    main()

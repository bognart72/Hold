"""Hold-élesítés tesztpad: önkalibráció vs. független „igazság”.

Használat: python tools/bench_sharpen.py <stack.tif> [...]

Minden stackra:
  1. önkalibráció a teljes felbontású stackon (az alábbi calibrate())
  2. független ellenőrzés: igazság T2 = a stack felére kicsinyítve (élesebb, kevésbé zajos);
     D2 = T2 elmosva úgy, hogy a perem-PSF a stackéval egyezzen, + a stack valódi zaja.
     D2-n „vakon” (T2 ismerete nélkül) önkalibrálunk, és összevetjük:
       nincs élesítés | régi alap | önkalibrált | orákulum (T2-höz optimalizált)
"""
import sys
import time
import json

import numpy as np
import cv2

sys.path.insert(0, ".")
from holdstack import sharpen as S  # noqa: E402



# --- önkalibrációs rácskeresés (korábban holdstack.sharpen része volt; csak ez a tesztpad használja,
# ezért költözött ide az audit G3 javaslata alapján) ---
GRID = dict(rl_iters=(0, 10, 20, 40), gain=(0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0),
            shape=(0.35, 0.55, 0.75), k=(0.0, 1.0, 2.0, 3.0), clamp=(None, 0.25))


def search(D, T, mask, psf, grid=GRID, log=None):
    """Rácskeresés: D (lerontott) → T (igazság). Visszaad: (legjobb p, pontszám, összes eredmény)."""
    sel = S._sel(mask, D)
    cache = {}
    res = []
    for it in grid["rl_iters"]:
        if it and not psf:
            continue
        for g in grid["gain"]:
            for sh in (grid["shape"] if g > 0 else (0.5,)):
                for k in (grid["k"] if g > 0 else (0.0,)):
                    for c in grid["clamp"]:
                        p = dict(rl_iters=it, rl_frac=0.9, gain=g, shape=sh, k=k, clamp=c)
                        res.append((S.score(S.sharpen_L(D, p, psf, sel, cache), T, mask), p))
    res.sort(key=lambda r: r[0])
    return res[0][1], res[0][0], res



def calibrate(img, mask, log=None, grid=GRID):
    """Önkalibráció a stackon. Visszaad: (p, info)."""
    L = S.lum(img.astype(np.float32))
    psf = S.limb_psf_sigma(L, mask)
    info = dict(psf_sigma=psf)
    if psf is None:
        info["msg"] = "a perem nem mérhető — alapértelmezett élesítés"
        return dict(S.DEFAULT), info
    y0, x0, y1, x1 = S.pick_window(mask)
    T = L[y0:y1, x0:x1]
    m = mask[y0:y1, x0:x1].astype(bool)
    nz = S.noise_texture(T, m)
    D = cv2.GaussianBlur(T, (0, 0), psf) + (nz if nz is not None else 0)
    p, sc, res = search(D, T, m, psf, grid)
    base = [r for r in res if r[1]["rl_iters"] == 0 and r[1]["gain"] == 0][0][0]
    old = S.score(S.sharpen_L(D, dict(S.DEFAULT), psf), T, m)
    info.update(window=[int(y0), int(x0), int(y1), int(x1)], best=p, score=sc, score_none=base,
                score_default=old, tried=len(res))
    return p, info


def moon_mask(L):
    m = (L > 0.15 * np.percentile(L, 99.5)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    m = (lab == k).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    f = np.zeros_like(m)
    cv2.drawContours(f, cnts, -1, 1, -1)
    return f.astype(bool)


def fmt(p):
    return (f"RL{p['rl_iters']:>2} gain {p['gain']:.1f} shape {p['shape']:.2f} k {p['k']:.0f} "
            f"clamp {p['clamp']}")


summary = []
for path in sys.argv[1:]:
    t0 = time.time()
    img = cv2.imread(path, -1).astype(np.float32) / 65535
    L = S.lum(img)
    mask = moon_mask(L)
    print(f"\n=== {path}  {L.shape[1]}x{L.shape[0]}")
    p_self, info = calibrate(img, mask)
    print(f"  perem-PSF σ = {info['psf_sigma']}")
    if info.get("best"):
        print(f"  önkalibráció: {fmt(p_self)}  | hiba: nincs {info['score_none']:.4f}, régi {info['score_default']:.4f},"
              f" legjobb {info['score']:.4f}  ({time.time() - t0:.0f} s)")
    psf = info["psf_sigma"]
    # ---- független ellenőrzés
    T2 = cv2.resize(L, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    m2 = cv2.resize(mask.astype(np.uint8), (T2.shape[1], T2.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
    psf2 = S.limb_psf_sigma(T2, m2)
    s_add = float(np.sqrt(max(psf ** 2 - psf2 ** 2, 0.09)))
    nz = S.noise_texture(L, mask)[:T2.shape[0], :T2.shape[1]]
    D2 = cv2.GaussianBlur(T2, (0, 0), s_add) + nz
    print(f"  ellenőrzés: igazság PSF {psf2:.2f} px, +elmosás {s_add:.2f} px, D2 PSF {S.limb_psf_sigma(D2, m2):.2f} px")
    p_blind, ib = calibrate(D2, m2)
    _, _, res = search(D2, T2, m2, S.limb_psf_sigma(D2, m2))
    p_or, sc_or = res[0][1], res[0][0]
    sc = lambda p: S.score(S.sharpen_L(D2, p, S.limb_psf_sigma(D2, m2), S._sel(m2, D2)), T2, m2)  # noqa: E731
    r = dict(file=path, psf=psf, none=sc(dict(S.DEFAULT, gain=0.0)), old=sc(S.DEFAULT), blind=sc(p_blind),
             oracle=sc_or, p_blind=p_blind, p_oracle=p_or, p_self=p_self)
    print(f"  D2→T2 hiba: nincs {r['none']:.4f} | régi alap {r['old']:.4f} | önkalibrált {r['blind']:.4f} "
          f"| orákulum {r['oracle']:.4f}")
    print(f"    önkalibrált: {fmt(p_blind)}\n    orákulum:    {fmt(p_or)}")
    # a legjobb néhány orákulum-változat (mennyire lapos az optimum)
    for s_, p in res[:5]:
        print(f"      {s_:.4f}  {fmt(p)}")
    summary.append(r)
    print(f"  ({time.time() - t0:.0f} s)")
json.dump(summary, open("eredmeny/_bench_sharpen.json", "w", encoding="utf-8"), indent=1, default=str)

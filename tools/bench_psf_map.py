"""Egy PSF vagy helyfüggő PSF: valódi stacken, ugyanabból a stackből (igazság nélküli mutatók).

Használat: python tools/bench_psf_map.py <stack.tif> [...] [--png kivágás.png]
Mutatók élesítés után: a perem szektoronkénti maradék szigmája (egyenletesebb = a PSF jobban illett
mindenütt), a perem túllövése szektoronként (gyűrűzés), a >0,95 pixelek aránya (beégés).
"""
import os
import sys
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from holdstack import sharpen as sh  # noqa: E402
from psf_terkep import moon_mask  # noqa: E402


def sector_stats(L, m, cx, cy, R, sek=30):
    ang = np.linspace(-np.pi, np.pi, 1440, endpoint=False)
    out = []
    for a0 in range(-180, 180, sek):
        sel = ang[(ang >= np.radians(a0)) & (ang < np.radians(a0 + sek))]
        s, n = sh.edge_sigma(L, cx, cy, R, sel)
        # túllövés: a perem belső oldalán (1..12 px) a profil maximuma a belső szinthez (12..30 px)
        rr = np.arange(1, 31)
        xs = (cx + (R - rr[None, :]) * np.cos(sel[:, None])).astype(np.float32)
        ys = (cy + (R - rr[None, :]) * np.sin(sel[:, None])).astype(np.float32)
        p = np.median(cv2.remap(L, xs, ys, cv2.INTER_LINEAR), 0)
        inner = np.median(p[12:])
        ov = float(p[:12].max() / max(inner, 1e-4) - 1) if inner > 0.05 else np.nan
        out.append((a0, s, ov))
    return out


def main():
    paths = [a for a in sys.argv[1:] if not a.startswith("--")]
    for path in paths:
        img = cv2.imread(path, -1).astype(np.float32) / 65535
        L = sh.lum(img)
        m = moon_mask(L)
        s0, mp, info = sh.limb_psf_map(L, m)
        print(f"\n{os.path.basename(path)}: globális σ {s0:.2f}; {info.get('msg')}")
        g = sh._limb_geom(L, m)
        cx, cy, R = g[0], g[1], g[2]
        outs = {"stack": img, "egy PSF": sh.apply(img, sh.AUTO, s0, m)}
        if mp is not None:
            outs["helyfüggő"] = sh.apply(img, sh.AUTO, s0, m, psf_map=mp)
        res = {}
        for k, o in outs.items():
            Lo = sh.lum(o)
            st = sector_stats(Lo, m, cx, cy, R)
            sig = np.array([s for _, s, _ in st if s is not None])
            ovs = np.array([v for _, s, v in st if s is not None and np.isfinite(v)])
            hot = float((np.max(o, axis=2)[m] > 0.95).mean()) if o.ndim == 3 else float((o[m] > 0.95).mean())
            res[k] = st
            print(f"  {k:10s} perem-σ szektoronként: átlag {sig.mean():.2f}, szórás {sig.std():.2f}, "
                  f"min {sig.min():.2f}, max {sig.max():.2f} | túllövés átlag {ovs.mean():+.3f}, max {ovs.max():+.3f} "
                  f"| >0,95: {hot:.4%}")
        print("  szektor:  " + "".join(f"{a:6d}°" for a, s, _ in res["stack"]))
        for k, st in res.items():
            print(f"  {k:9s} " + "  ".join(f"{s:6.2f}" if s is not None else "   -  " for _, s, _ in st))


if __name__ == "__main__":
    main()

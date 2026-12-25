"""Folyamatalapú (multiprocessing) AP-mérés.

Az AP-nkénti cv2.matchTemplate-ciklus Python-része a GIL-t tartja, ezért szálakkal ~2x-nél nem
gyorsul. Külön folyamatokban viszont valóban párhuzamos. A munkafolyamatok egyszer kapják meg a
közös adatokat (referencia, AP-k, flat, leképezések), utána képkockánként csak a nyers kép megy át.
"""
import numpy as np
import cv2

from .source import to_float, luminance, correct_box
from . import ap as apmod

_C = {}


def init(ctx):
    from .sysutil import disable_power_throttling
    disable_power_throttling()
    cv2.setNumThreads(1)  # a párhuzamosság a folyamatok szintjén van
    _C.clear()
    _C.update(ctx)
    for fm in _C["maps"].values():
        if fm.dist is not None:
            fm.dist.dense_D()  # egyszer folyamatonként (a Distortion-t a folyamatok közösen használják)
            break


def measure_frame(i, raw, box=None):
    """box esetén a raw csak a forrás-téglalap kivágása (a fő folyamat számolja: a vetemítés és az
    élességmérés csak onnan olvas) - kevesebb adatátvitel és számítás, bitre azonos eredmény."""
    c = _C
    g_ = c["gains"].get(i)
    if box is not None:
        y0, y1, x0, x1 = box
        gc = correct_box(raw, box, c["inv_g"], np.float32(np.exp(-g_)) if g_ else None,
                         c.get("linearize_gamma"), gray=True, raw_is_crop=True)
        g = np.zeros((c["img_h"], c["img_w"]), np.float32)
        g[y0:y1, x0:x1] = gc
    else:
        f = to_float(raw)
        if c.get("linearize_gamma"):
            f = np.clip(f, 0, None) ** np.float32(c["linearize_gamma"])
        if c["inv_g"] is not None:
            f *= c["inv_g"][..., None]
        if g_:
            f *= np.float32(np.exp(-g_))
        g = luminance(f)
    fm = c["maps"][i]
    w = fm.warp(g, c["W"], c["H"], c["cg"], cv2.INTER_LINEAR, -1.0)
    valid = w >= 0
    wb = cv2.GaussianBlur(np.where(valid, w, 0).astype(np.float32), (0, 0), 1.0)
    s, o, _ = apmod.measure(wb, valid, c["refb"], c["aps"], c["hb"], c["search"], c["min_corr"])
    pts = fm.points(c["aps"][:, ::-1].astype(np.float64))
    return i, s, o, apmod.local_quality_at(g, pts, c["hb"], sat_level=c.get("sat_level"))

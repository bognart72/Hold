"""Holdkép feliratozása utólag: python tools/feliratoz.py KEP [--forras VIDEO_VAGY_KEP] [--ido "2026-12-24 20:15"] [-o KI.png]
Az időpontot a --forras (vagy maga a KEP) metaadataiból veszi, ha nincs --ido."""
import argparse, json, os, sys
import cv2, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from holdstack import features as ft


def moon_mask(L):
    t = max(0.06, 0.25 * float(np.percentile(L, 99.5)))
    m = (L > t).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return m.astype(bool)
    return lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("kep"); a.add_argument("--forras"); a.add_argument("--ido"); a.add_argument("-o")
    a = a.parse_args()
    im = cv2.imread(a.kep, cv2.IMREAD_UNCHANGED)
    im = im.astype(np.float32) / (65535.0 if im.dtype == np.uint16 else 255.0)
    if im.ndim == 3 and im.shape[2] == 4:
        im = im[..., :3]
    when = ft.parse_time(a.ido) if a.ido else ft.capture_time(a.forras or a.kep)
    L = im.mean(axis=2) if im.ndim == 3 else im
    out, info = ft.label_image(im, moon_mask(L), when)
    print(json.dumps({k: v for k, v in info.items() if k != "labels"}, ensure_ascii=False))
    if out is not None:
        o = a.o or os.path.splitext(a.kep)[0] + "_feliratozott.png"
        cv2.imwrite(o, out)
        print("feliratok:", ", ".join(d["name"] for d in info["labels"]))
        print("mentve:", o)


if __name__ == "__main__":
    main()

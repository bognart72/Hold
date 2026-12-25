"""Szintetikus Hold-felvétel ismert „igazsággal” (ground truth) a Hold-mód teszteléséhez.

Tartalom: közel teli Hold korongja enyhe terminátorral (a sötétedés szándékosan
mérsékelt, hogy a pipeline korongfelismerése – ``geometry.moon_mask`` – a teljes
korongot megtalálja), tengerek (maria) sötét, szabálytalan foltjai, kráterek
világos peremmel és irányított árnyékkal több méretben, többszintű felszíni
textúra, enyhe peremsötétedés és finom, „mineral” jellegű színárnyalatok
(a tengerek hűvösebbek/kékesebbek, a felföldek melegebbek).
Képkockánként: drift (nem követő Dobson), lassú mezőrotáció, szenzorhoz kötött
torzítás és vinyettálás, seeing-warp, változó elmosódás (lucky imaging),
erősítés-ingadozás, kromatikus aberráció (csatornánkénti sugárirányú
eltolódás), gamma-kódolás, zaj, JPEG-tömörítés. Minden véletlen rögzített seedből
jön, így ugyanazokkal a paraméterekkel bitre azonos anyag készül.

Használat: python tools/make_moon_test.py <kimeneti_mappa> [--frames 40]
           [--size 1200] [--diam 850] [--seed 7] [--drift 1.0]
Kimenet: <kimeneti_mappa>/frame_XXX.jpg, valamint külön
<kimeneti_mappa>_truth/ground_truth.png (a Hold saját koordinátáiban,
középpont = (size/2, size/2), torzítás/drift/zaj nélkül) és
<kimeneti_mappa>_truth/truth.json (kráterek és tengerek adatai, kockánkénti
transzformáció, torzítás- és vinyettálás-paraméterek). Az igazság azért kerül
külön mappába, hogy a stackelő ne olvassa be bemeneti képként.
"""
import os
import sys
import json
import argparse

import numpy as np
import cv2


def hiba(uzenet):
    print(f"Hiba: {uzenet}", file=sys.stderr)
    raise SystemExit(2)


def main():
    ap = argparse.ArgumentParser(
        description="Szintetikus Hold-tesztanyag ismert igazsággal (ground truth).")
    ap.add_argument("out", help="kimeneti mappa a frame_XXX.jpg kockáknak")
    ap.add_argument("--frames", type=int, default=40, help="képkockák száma (alap: 40)")
    ap.add_argument("--size", type=int, default=1200, help="négyzetes kép mérete px-ben (alap: 1200)")
    ap.add_argument("--diam", type=int, default=850, help="a Holdkorong átmérője px-ben (alap: 850)")
    ap.add_argument("--seed", type=int, default=7, help="véletlenmag (alap: 7)")
    ap.add_argument("--drift", type=float, default=1.0,
                    help="drift szorzó (1 = a korong a képmező nagy részét bejárja, de nem lép ki)")
    ap.add_argument("--ca-px", type=float, default=1.2,
                    help="kromatikus aberráció: R/B csatorna sugárirányú eltolása a kép szélén, px (alap: 1.2)")
    ap.add_argument("--gamma", type=float, default=2.2,
                    help="gamma-kódolás kitevője (alap: 2.2; 1 = lineáris)")
    ap.add_argument("--dist-amp", type=float, default=None,
                    help="szenzor-torzítás amplitúdója px-ben (alap: a mérettel skálázódó régi érték, "
                         "1200 px-es képen 3 px)")
    ap.add_argument("--dist-form", default="quad", choices=["quad", "radial"],
                    help="torzítás alakja: quad (alap, a régi 2. fokú; ezt a homográfia "
                         "gyakorlatilag teljesen felszívja) vagy radial (sugárirányú, "
                         "valódi objektívtorzítás-szerű)")
    ap.add_argument("--exposure", type=float, default=1.0,
                    help="expozíció-szorzó a lineáris fényben (alap: 1; >1 telítettséget okoz, "
                         "a telítettségi maszk méréséhez)")
    ap.add_argument("--outliers", type=int, default=0,
                    help="kiugró kockák száma (felhő / sötét folt / sáv, ciklikusan; alap: 0 = nincs, "
                         "ilyenkor a régi anyag bitre azonos marad)")
    ap.add_argument("--jump-at", type=int, default=None,
                    help="ettől a kockától a Hold hirtelen elugrik (meglökött távcső); alap: nincs ugrás")
    ap.add_argument("--jump", type=str, default="300,-180",
                    help="az ugrás mértéke dx,dy px-ben (alap: 300,-180)")
    ap.add_argument("--blur-grad", type=float, default=0.0,
                    help="szenzorhoz kötött, helyfüggő többlet-elmosódás: a kép tetején 0, az alján "
                         "ennyi px Gauss-szigma (ferde telefon optikája; alap: 0 = nincs)")
    ap.add_argument("--swing", type=str, default=None,
                    help="kilengés: kezdo,db,dx,dy – ennyi kockára a Hold ekkora eltolással "
                         "kilendül (akár a képből is), utána visszatér; alap: nincs")
    a = ap.parse_args()

    if a.frames < 1:
        hiba(f"a --frames legalább 1 legyen, nem {a.frames}.")
    if a.size < 200:
        hiba(f"a --size legalább 200 legyen, nem {a.size}.")
    if not 100 <= a.diam < a.size:
        hiba(f"a --diam 100 és a --size ({a.size}) között legyen, nem {a.diam}.")
    if a.drift < 0:
        hiba(f"a --drift nem lehet negatív, nem {a.drift}.")
    if a.ca_px < 0:
        hiba(f"a --ca-px nem lehet negatív, nem {a.ca_px}.")
    if a.gamma <= 0:
        hiba(f"a --gamma pozitív legyen, nem {a.gamma}.")
    if a.dist_amp is not None and a.dist_amp < 0:
        hiba(f"a --dist-amp nem lehet negatív, nem {a.dist_amp}.")
    if a.exposure <= 0:
        hiba(f"a --exposure pozitív legyen, nem {a.exposure}.")
    if not 0 <= a.outliers <= a.frames // 2:
        hiba(f"a --outliers 0 és a kockaszám fele ({a.frames // 2}) között legyen, nem {a.outliers}.")

    jump_dx = jump_dy = 0.0
    if a.jump_at is not None:
        if not 0 < a.jump_at < a.frames:
            hiba(f"a --jump-at 1 és a kockaszám-1 ({a.frames - 1}) között legyen, nem {a.jump_at}.")
        try:
            jump_dx, jump_dy = (float(v) for v in a.jump.split(","))
        except ValueError:
            hiba(f"a --jump értéke dx,dy formájú legyen (pl. 300,-180), nem: {a.jump!r}.")
    swing = None
    if a.swing is not None:
        try:
            s0, sdb, sdx, sdy = a.swing.split(",")
            swing = (int(s0), int(sdb), float(sdx), float(sdy))
        except ValueError:
            hiba(f"a --swing értéke kezdo,db,dx,dy formájú legyen (pl. 45,5,900,0), nem: {a.swing!r}.")
        if not (0 <= swing[0] and swing[1] >= 1 and swing[0] + swing[1] <= a.frames):
            hiba(f"a --swing tartománya ({swing[0]}..{swing[0] + swing[1] - 1}) kívül esik "
                 f"a 0..{a.frames - 1} kockákon.")

    os.makedirs(a.out, exist_ok=True)
    # az igazság-fájlok külön mappába (különben a stackelő bemeneti képként olvasná őket)
    truth_dir = os.path.normpath(a.out) + "_truth"
    os.makedirs(truth_dir, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    S, D = a.size, a.diam
    R = D / 2.0
    skala = D / 850.0  # a részletméretek a korongátmérővel skálázódnak

    # ---- a Hold felszíne (saját koordinátákban, középpont = (S/2, S/2)) ----------------------
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    cx = cy = S / 2.0
    ux, uy = (xx - cx) / R, (yy - cy) / R
    r = np.hypot(ux, uy)
    inside = r < 1.0
    mu = np.sqrt(np.clip(1 - r ** 2, 0, 1))

    # albedo: felföld-alap, többszintű textúra (durvától a finomig)
    albedo = np.full((S, S), 0.86, np.float32)
    for sigma, amp in ((27, 0.045), (9, 0.04), (3, 0.035), (1.1, 0.028)):
        tex = cv2.GaussianBlur(rng.standard_normal((S, S)).astype(np.float32), (0, 0), sigma * skala)
        tex /= tex.std() + 1e-6
        albedo *= 1 + amp * tex

    # tengerek (maria): szabálytalan, több ellipszisből összeálló sötét foltok
    maria = []
    mare_mask = np.zeros((S, S), np.float32)
    for _ in range(9):
        while True:
            ang = rng.uniform(0, 2 * np.pi); rr = rng.uniform(0.0, 0.62) * R
            mx, my = cx + rr * np.cos(ang), cy + rr * np.sin(ang)
            if all(np.hypot(mx - m["x"], my - m["y"]) > 0.34 * R for m in maria):
                break
        rad = float(rng.uniform(0.13, 0.30) * R)
        depth = float(rng.uniform(0.34, 0.48))          # albedo-szorzó: 1 - depth
        blob = np.zeros((S, S), np.float32)
        for _ in range(rng.integers(3, 7)):
            bx = mx + rng.normal(0, 0.45 * rad); by = my + rng.normal(0, 0.45 * rad)
            br = rad * rng.uniform(0.45, 0.85)
            blob = np.maximum(blob, np.exp(-((xx - bx) ** 2 + (yy - by) ** 2) / (2 * (br / 1.7) ** 2)))
        blob = cv2.GaussianBlur(blob, (0, 0), 6 * skala)
        blob = np.clip(blob / (blob.max() + 1e-6), 0, 1)
        albedo *= 1 - depth * blob
        mare_mask = np.maximum(mare_mask, blob)
        maria.append(dict(x=float(mx), y=float(my), r=rad, depth=depth))

    # kráterek: sötét alj, világos perem, irányított árnyék (fény balról, -x felől)
    craters = []
    n_crater = int(round(95 * skala ** 2)) if skala > 0.6 else 60
    for _ in range(n_crater):
        for _try in range(40):
            ang = rng.uniform(0, 2 * np.pi); rr = np.sqrt(rng.uniform(0, 1)) * 0.90 * R
            kx, ky = cx + rr * np.cos(ang), cy + rr * np.sin(ang)
            # log-egyenletes méreteloszlás: sok kicsi, kevés nagy kráter
            kr = float(np.exp(rng.uniform(np.log(3), np.log(46))) * skala)
            if all(np.hypot(kx - c["x"], ky - c["y"]) > 0.75 * (kr + c["r"]) + 4
                   for c in craters):
                break
        depth = float(rng.uniform(0.16, 0.30))
        rim = float(rng.uniform(0.10, 0.22))
        w = int(np.ceil(2.6 * kr)) + 2
        x0, x1 = max(0, int(kx) - w), min(S, int(kx) + w + 1)
        y0, y1 = max(0, int(ky) - w), min(S, int(ky) + w + 1)
        py, px = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        dx, dy = px - kx, py - ky
        d = np.hypot(dx, dy)
        cos_t = dx / np.maximum(d, 1e-6)               # +1 jobbra (fény felőli belső fal)
        floor = np.clip((kr - d) / max(0.35 * kr, 1.0), 0, 1)
        floor = floor * floor * (3 - 2 * floor)        # sima átmenet az alj felé
        ring = np.exp(-((d - kr) ** 2) / (2 * max(0.16 * kr, 0.8) ** 2))
        halo = np.exp(-((d - 1.35 * kr) ** 2) / (2 * max(0.30 * kr, 1.2) ** 2))
        patch = (1 - depth * floor * (1 - 0.35 * cos_t)          # alj: bal oldalt árnyékosabb
                 + rim * ring * (1 - 0.55 * cos_t)               # perem: balról világosabb
                 - 0.45 * rim * halo * (0.5 + 0.5 * cos_t))      # külső árnyék jobbra
        if kr > 18 * skala:                                      # nagy kráternél központi csúcs
            patch += 0.10 * np.exp(-d ** 2 / (2 * (0.14 * kr) ** 2))
        albedo[y0:y1, x0:x1] *= patch.astype(np.float32)
        craters.append(dict(x=float(kx), y=float(ky), r=kr, depth=depth, rim=rim))

    # néhány világos kidobódási sugár (ray) a nagyobb kráterek körül:
    # külön rétegen, elmosva, hogy lágy világos sáv legyen, ne karcolás
    rays = np.zeros((S, S), np.float32)
    for c in [c for c in craters if c["r"] > 20 * skala][:4]:
        for _ in range(rng.integers(4, 9)):
            ang = rng.uniform(0, 2 * np.pi); length = rng.uniform(2.5, 5.0) * c["r"]
            ex, ey = c["x"] + length * np.cos(ang), c["y"] + length * np.sin(ang)
            cv2.line(rays, (int(c["x"]), int(c["y"])), (int(ex), int(ey)),
                     1.0, max(1, int(3 * skala)))
    rays = cv2.GaussianBlur(rays, (0, 0), 3 * skala)
    albedo *= 1 + 0.07 * np.clip(rays, 0, 1)
    albedo = cv2.GaussianBlur(albedo, (0, 0), 0.5)

    # megvilágítás: enyhe peremsötétedés + mérsékelt terminátor jobbra
    # (a korong jobb széle is jóval a korongfelismerés küszöbe fölött marad)
    term = np.clip((ux - 0.45) / 0.55, 0, 1)
    term = term * term * (3 - 2 * term)
    illum = (1 - 0.16 * (1 - mu)) * (1 - 0.42 * term)
    gray = np.where(inside, albedo * illum, 0).astype(np.float32)
    gray = cv2.GaussianBlur(gray, (0, 0), 0.6)         # perem anti-alias

    # finom színárnyalatok (BGR): tengerek kékesebbek, felföldek melegebbek,
    # plusz alacsony frekvenciájú „mineral” foltosság
    tint = cv2.GaussianBlur(rng.standard_normal((S, S)).astype(np.float32), (0, 0), 60 * skala)
    tint /= tint.std() + 1e-6
    moon = np.empty((S, S, 3), np.float32)
    moon[..., 0] = gray * (1.00 + 0.05 * mare_mask + 0.020 * tint)   # B
    moon[..., 1] = gray * (0.99 + 0.01 * mare_mask)                  # G
    moon[..., 2] = gray * (0.96 - 0.04 * mare_mask - 0.020 * tint)   # R
    moon = np.clip(moon, 0, 1)
    # A ground truth ugyanabban a gamma-térben van, mint a kockák (a Hold-modell
    # lineáris albedó; a telefon gamma-kódolva adja ki). Így a kiértékelő
    # fotometriai illesztése a stackelési hibát méri, nem a gamma-eltérést.
    gt_disp = np.clip(moon, 0, 1) ** (1.0 / a.gamma)
    cv2.imwrite(os.path.join(truth_dir, "ground_truth.png"),
                np.clip(gt_disp * 255, 0, 255).astype(np.uint8))

    # ---- szenzorhoz kötött hibák -----------------------------------------------------------------
    H = W = S
    sy_, sx_ = np.mgrid[0:H, 0:W].astype(np.float32)
    nx, ny = (sx_ - W / 2) / (W / 2), (sy_ - H / 2) / (H / 2)
    vign_amp, vign_cx, vign_cy = 0.12, 0.25, -0.1
    vign = (1 - vign_amp * ((nx - vign_cx) ** 2 + (ny - vign_cy) ** 2)).astype(np.float32)
    # szenzorhoz kötött torzítás: u = x + k * (2. fokú tag), a Nap-teszttel azonos alak
    dist_amp = 6.0 * S / 2400.0 if a.dist_amp is None else a.dist_amp

    def distort_map(ux_, uy_):
        a_ = (ux_ - W / 2) / (W / 2); b_ = (uy_ - H / 2) / (H / 2)
        if a.dist_form == "radial":
            # sugárirányú torzítás: a szélén dist_amp px, a középpontban 0;
            # a homográfia ezt nem tudja felszívni (nem affin jellegű)
            r2 = a_ * a_ + b_ * b_
            return (ux_ + dist_amp * r2 * a_ / 2, uy_ + dist_amp * r2 * b_ / 2)
        return (ux_ + dist_amp * (a_ * a_ - 0.4 * a_ * b_),
                uy_ + dist_amp * (0.5 * b_ * b_ + 0.3 * a_ * b_))

    # drift-amplitúdó: a korong járja be a mezőt, de ne lépjen ki belőle
    margin = max((S - D) / 2.0 - 12, 0.0)
    drift_x = min(0.20 * D, margin) * a.drift
    drift_y = min(0.12 * D, margin) * a.drift
    rot_total_deg = 0.4

    # kiugró kockák: külön véletlenforrásból, hogy --outliers 0 esetén a régi
    # anyag (kockák és truth.json) bitre azonos maradjon
    outlier_kind = {}
    if a.outliers:
        orng = np.random.default_rng(a.seed + 100003)
        chosen = sorted(orng.choice(a.frames, size=a.outliers, replace=False).tolist())
        kinds = ("cloud", "blob", "streak")
        outlier_kind = {int(k): kinds[j % len(kinds)] for j, k in enumerate(chosen)}
        outlier_rng = {int(k): np.random.default_rng(a.seed + 200011 + int(k)) for k in chosen}

    meta = []
    for k in range(a.frames):
        t = k / max(a.frames - 1, 1)
        tx = -drift_x + 2 * drift_x * t + rng.normal(0, 2)
        ty = -drift_y + 2 * drift_y * t + rng.normal(0, 2)
        if a.jump_at is not None and k >= a.jump_at:
            tx += jump_dx; ty += jump_dy
        kileng = swing is not None and swing[0] <= k < swing[0] + swing[1]
        if kileng:
            tx += swing[2]; ty += swing[3]
        rot = np.radians(rot_total_deg * t)
        blur = float(rng.choice([1.0, 1.4, 1.8, 2.4, 3.0], p=[0.15, 0.25, 0.25, 0.2, 0.15]))
        gain = float(rng.normal(1.0, 0.02))
        # seeing: sima véletlen eltolási mező
        wx = cv2.GaussianBlur(rng.standard_normal((H // 16, W // 16)).astype(np.float32), (0, 0), 2.5)
        wy = cv2.GaussianBlur(rng.standard_normal((H // 16, W // 16)).astype(np.float32), (0, 0), 2.5)
        wx = cv2.resize(wx / (wx.std() + 1e-6), (W, H)) * 1.2 * blur / 2
        wy = cv2.resize(wy / (wy.std() + 1e-6), (W, H)) * 1.2 * blur / 2
        # szenzor-pixel -> ideális szenzor (torzítás) -> Hold-koordináta (forgás + eltolás) + seeing
        dux, duy = distort_map(sx_, sy_)
        c, s_ = np.cos(rot), np.sin(rot)
        px = c * (dux - W / 2 - tx) + s_ * (duy - H / 2 - ty) + cx + wx
        py = -s_ * (dux - W / 2 - tx) + c * (duy - H / 2 - ty) + cy + wy
        # kromatikus aberráció: az R és B csatorna mintavétele sugárirányban
        # eltolódik (szenzorhoz kötött, a képközéptől mért távolsággal arányosan)
        rr_n = np.hypot(nx, ny)
        ca = a.ca_px * rr_n / np.sqrt(2.0)
        ux_r = nx / np.maximum(rr_n, 1e-6); uy_r = ny / np.maximum(rr_n, 1e-6)
        img = np.empty((H, W, 3), np.float32)
        for ch, sign in ((0, -1.0), (1, 0.0), (2, 1.0)):   # B befelé, G referencia, R kifelé
            img[..., ch] = cv2.remap(moon[..., ch],
                                     (px + sign * ca * ux_r).astype(np.float32),
                                     (py + sign * ca * uy_r).astype(np.float32),
                                     cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT,
                                     borderValue=0)
        img = cv2.GaussianBlur(img, (0, 0), blur)
        if a.blur_grad > 0:
            # többlet-szigma a sor szerint lineárisan 0 → blur_grad; szintenkénti elmosás és
            # sorsúlyos lineáris keverés (szintköz 0,25 px)
            ext = a.blur_grad * (np.arange(H, dtype=np.float32) / (H - 1))
            lv = np.linspace(0.0, a.blur_grad, max(2, int(np.ceil(a.blur_grad / 0.25)) + 1))
            pos = np.interp(ext, lv, np.arange(len(lv)))
            mix = np.zeros_like(img)
            for j, sg in enumerate(lv):
                wj = np.clip(1.0 - np.abs(pos - j), 0, 1)[:, None, None]
                if wj.max() > 0:
                    mix += wj * (img if sg == 0 else cv2.GaussianBlur(img, (0, 0), float(sg)))
            img = mix
        img = img * (vign * 0.92 * gain)[..., None]
        if k in outlier_kind:
            # kiugró kocka a lineáris fényben, zaj és gamma előtt (ahogy a valóságban)
            kind = outlier_kind[k]
            org = outlier_rng[k]
            if kind == "cloud":
                # átvonuló felhő: erős elmosás, sötétedés, fátyol
                img = cv2.GaussianBlur(img, (0, 0), 6 * skala) * 0.55 + 0.03
            elif kind == "blob":
                # helyi sötét folt (pl. madár, szennyeződés a látómező egy részén)
                bx, by = W / 2 + org.normal(0, 0.18 * W), H / 2 + org.normal(0, 0.18 * H)
                brx, bry = org.uniform(0.14, 0.22) * W, org.uniform(0.10, 0.18) * H
                d2 = ((sx_ - bx) / brx) ** 2 + ((sy_ - by) / bry) ** 2
                mask = np.exp(-d2 / 2).astype(np.float32)
                img = img * (1 - 0.78 * mask)[..., None]
            else:  # streak: sötét sáv átlósan (pl. vezeték, repülő nyoma)
                ang = org.uniform(0, np.pi)
                dist_line = np.abs((sx_ - W / 2) * np.sin(ang) - (sy_ - H / 2) * np.cos(ang)
                                   - org.normal(0, 0.15 * W))
                mask = np.exp(-(dist_line / (0.035 * W)) ** 2 / 2).astype(np.float32)
                img = img * (1 - 0.80 * mask)[..., None]
        if a.exposure != 1.0:
            img = img * a.exposure
        noise = rng.normal(0, 0.012, img.shape[:2]).astype(np.float32)
        img = img + (noise * np.sqrt(np.clip(img[..., 1], 0, 1)))[..., None]
        img = np.clip(img + 0.01, 0, 1) ** (1.0 / a.gamma)   # gamma-kódolás (telefon/JPEG)
        bgr = np.clip(img * 255 + rng.normal(0, 0.6, img.shape), 0, 255).astype(np.uint8)
        cv2.imwrite(os.path.join(a.out, f"frame_{k:03d}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        entry = dict(frame=k, tx=float(tx), ty=float(ty), rot_deg=float(np.degrees(rot)),
                     blur=blur, gain=gain)
        if k in outlier_kind:
            entry["outlier"] = outlier_kind[k]
        if a.jump_at is not None and k >= a.jump_at:
            entry["jump"] = True
        if kileng:
            entry["swing"] = True
        meta.append(entry)
        print(f"kocka {k + 1}/{a.frames} (elmosás {blur})", flush=True)

    truth = dict(size=S, diam=D, seed=a.seed, craters=craters, maria=maria, frames=meta,
                       distortion=dict(amp_px=dist_amp,
                                       form="u = x + amp*((x/W-0.5)*2)^2 - 0.4*amp*a*b; "
                                            "v = y + 0.5*amp*b^2 + 0.3*amp*a*b, a,b a [-1,1] normált koordináta"),
                       vignette=dict(amp=vign_amp, center_norm=[vign_cx, vign_cy],
                                     form="1 - amp*((nx-cx)^2 + (ny-cy)^2)"),
                       drift=dict(amp_x_px=float(drift_x), amp_y_px=float(drift_y),
                                  rot_total_deg=rot_total_deg),
                       chromatic_aberration=dict(ca_px=a.ca_px,
                                                 form="R kifelé, B befelé, sugárirányban, a kép szélén ca_px"),
                       gamma=a.gamma,
                       note="ground_truth.png: a Hold saját koordinátáiban (középpont S/2,S/2), "
                            "a 0. kocka forgatása 0; a kockák ehhez képest eltoltak/forgatottak, "
                            "szenzorhoz kötött torzítással és vinyettálással")
    if outlier_kind:
        truth["outliers"] = {str(k): v for k, v in sorted(outlier_kind.items())}
    if a.exposure != 1.0:
        truth["exposure"] = a.exposure
    if a.blur_grad > 0:
        truth["blur_grad"] = a.blur_grad
    if a.jump_at is not None:
        truth["jump"] = dict(at=a.jump_at, dx=jump_dx, dy=jump_dy)
    if swing is not None:
        truth["swing"] = dict(start=swing[0], count=swing[1], dx=swing[2], dy=swing[3])
    with open(os.path.join(truth_dir, "truth.json"), "w", encoding="utf-8") as fh:
        json.dump(truth, fh, ensure_ascii=False, indent=1)
    print("kész")


if __name__ == "__main__":
    main()

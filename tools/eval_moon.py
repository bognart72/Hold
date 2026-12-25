"""Hold-stack kiértékelése a szintetikus „igazsághoz” (ground truth) képest.

Használat: python tools/eval_moon.py <stack.tif> <truth_mappa> [--out ábra.png]
       vagy: python tools/eval_moon.py --run <bemenet> <truth_mappa> [--outdir mappa]
             (előbb lefuttatja a holdstack Hold-módját a bemeneten, majd értékeli)
A truth_mappa a make_moon_test.py által készített <kimenet>_truth mappa
(ground_truth.png + truth.json). Mér:
  - részlethűség: a DoG(σ1–σ6) részletsáv korrelációja az igazsággal a korong belsejében
  - kráterkontraszt-arány: kráterenként (környezet − alj)/környezet az eredményben
    és az igazságban; az arányok mediánja és minimuma (1 = tökéletes kontrasztmegőrzés)
  - fotometriai maradék hiba: lineáris illesztés (eredmény ≈ a·igazság + b) utáni
    RMSE a korong belsejében, a 95. percentilisre normált fényességskálán
  - hamis sötét foltok: sötét pöttyök (≥ 4% mély) az eredményben ott, ahol az
    igazságban nincs sötét részlet (pl. rosszul kezelt porszem, stackelési műtermék)
  - regisztrációs maradék hiba: csempénkénti fáziskorreláció az illesztett
    igazság és az eredmény között a korong belsejében; a helyi eltolások
    mediánja és RMS-e képpontban (a globális affin illesztés után maradó,
    helyfüggő hiba – torzítás-/AP-maradék). Korlát: a csempe-mérés az
    elmosódáskülönbségre is érzékeny, ezért ez felső becslés.
Kimenet: JSON összefoglaló + magyar ÖSSZEGZÉS és PASS/FAIL sor küszöbökkel
(kilépési kód 0 = PASS, 1 = FAIL, 2 = hibás bemenet). Hibás bemenetre
érthető magyar hibaüzenetet ad, traceback nélkül.
"""
import os
import sys
import json
import argparse
import glob
import subprocess
import time

import numpy as np
import cv2


def hiba(uzenet):
    print(f"Hiba: {uzenet}", file=sys.stderr)
    raise SystemExit(2)


def disc(img):
    """Korongmaszk, középpont és egyenértékű sugár a legnagyobb fényes komponensből."""
    m = (img > 0.3 * np.percentile(img, 99)).astype(np.uint8)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m)
    if n < 2 or stats[1:, cv2.CC_STAT_AREA].max() < 1000:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    mask = lab == k
    return mask, cent[k], float(np.sqrt(mask.sum() / np.pi))


def main():
    ap = argparse.ArgumentParser(
        description="Hold-stack kiértékelése a szintetikus igazsághoz képest.")
    ap.add_argument("stack", help="a stackelt kép (tif/png/jpg), --run esetén a holdstack bemenete")
    ap.add_argument("truth", help="truth mappa (ground_truth.png + truth.json)")
    ap.add_argument("--out", help="opcionális ábra: az eredmény a hamis foltok bejelölésével")
    ap.add_argument("--run", action="store_true",
                    help="előbb lefuttatja a holdstack Hold-módját a bemeneten")
    ap.add_argument("--outdir", default="eredmeny-hold-teszt",
                    help="--run esetén a holdstack kimeneti mappája")
    ap.add_argument("--min-corr", type=float, default=0.80, help="részlethűség-küszöb (alap: 0.80)")
    ap.add_argument("--min-crater-median", type=float, default=0.75,
                    help="kráterkontraszt-medián küszöb (alap: 0.75)")
    ap.add_argument("--max-rmse", type=float, default=0.06, help="fotometriai RMSE-küszöb (alap: 0.06)")
    ap.add_argument("--max-false-spots", type=int, default=0, help="hamis foltok küszöbe (alap: 0)")
    ap.add_argument("--max-reg-rms", type=float, default=1.5,
                    help="regisztrációs RMS-küszöb px-ben (alap: 1.5)")
    a = ap.parse_args()

    run_seconds = None
    if a.run:
        if not os.path.exists(a.stack):
            hiba(f"a bemenet nem található: {a.stack}")
        t0 = time.time()
        proc = subprocess.run([sys.executable, "-m", "holdstack", a.stack,
                               "-o", a.outdir, "--target", "moon"])
        run_seconds = time.time() - t0
        if proc.returncode != 0:
            hiba(f"a holdstack futása hibával állt meg (kód: {proc.returncode}).")
        stacks = sorted(glob.glob(os.path.join(a.outdir, "*_stack.tif")))
        if not stacks:
            hiba(f"a holdstack nem készített *_stack.tif fájlt a(z) {a.outdir} mappában.")
        a.stack = stacks[-1]

    if not os.path.isfile(a.stack):
        hiba(f"a stackfájl nem található: {a.stack}")
    gt_path = os.path.join(a.truth, "ground_truth.png")
    json_path = os.path.join(a.truth, "truth.json")
    if not os.path.isdir(a.truth):
        hiba(f"a truth mappa nem található: {a.truth} "
             "(a make_moon_test.py a <kimenet>_truth mappába írja az igazságot).")
    if not os.path.isfile(gt_path):
        hiba(f"hiányzik az igazságkép: {gt_path}")
    if not os.path.isfile(json_path):
        hiba(f"hiányzik az igazság-leírás: {json_path}")
    try:
        with open(json_path, encoding="utf-8") as fh:
            truth = json.load(fh)
    except (OSError, json.JSONDecodeError) as e:
        hiba(f"a truth.json nem olvasható ({json_path}): {e}")
    if "craters" not in truth:
        hiba("a truth.json nem tartalmaz kráteradatokat ('craters' kulcs) – "
             "ez nem a make_moon_test.py kimenete?")

    st = cv2.imread(a.stack, cv2.IMREAD_UNCHANGED)
    if st is None:
        hiba(f"a stackfájl nem olvasható képként: {a.stack}")
    st = st.astype(np.float32)
    st = st / (65535.0 if st.max() > 255 else 255.0)
    if st.ndim == 3 and st.shape[2] == 4:
        st = st[..., :3]
    g = cv2.cvtColor(st, cv2.COLOR_BGR2GRAY) if st.ndim == 3 else st
    gt_img = cv2.imread(gt_path, cv2.IMREAD_UNCHANGED)
    if gt_img is None:
        hiba(f"az igazságkép nem olvasható: {gt_path}")
    gt_img = gt_img.astype(np.float32) / (65535.0 if gt_img.max() > 255 else 255.0)
    gt = cv2.cvtColor(gt_img, cv2.COLOR_BGR2GRAY) if gt_img.ndim == 3 else gt_img

    dg_ = disc(g)
    dt_ = disc(gt)
    if dg_ is None:
        hiba("a stackben nem található Holdkorong (túl sötét vagy üres kép?).")
    if dt_ is None:
        hiba("az igazságképben nem található Holdkorong.")
    mg, cg, rg = dg_
    mt, ct, rt = dt_

    # kezdeti becslés: középpont és sugár → affin, majd ECC finomítás (GT -> eredmény)
    s = rg / rt
    warp = np.array([[s, 0, cg[0] - s * ct[0]], [0, s, cg[1] - s * ct[1]]], np.float32)
    gn = g / max(np.percentile(g[mg], 95), 1e-6)
    tn = gt / max(np.percentile(gt[mt], 95), 1e-6)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-7)
    for sc in (0.25, 0.5, 1.0):
        gs = cv2.resize(gn, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        tw = cv2.warpAffine(tn, warp, (g.shape[1], g.shape[0]), flags=cv2.INTER_LINEAR)
        ts = cv2.resize(tw, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        dW = np.eye(2, 3, dtype=np.float32)
        try:
            _, dW = cv2.findTransformECC(cv2.GaussianBlur(ts, (0, 0), 1.5),
                                         cv2.GaussianBlur(gs, (0, 0), 1.5), dW,
                                         cv2.MOTION_AFFINE, crit, None, 5)
        except cv2.error:
            continue  # az ECC elakadása nem végzetes: marad a korongalapú illesztés
        dW[:, 2] /= sc
        M = np.vstack([warp, [0, 0, 1]]); Dm = np.vstack([dW, [0, 0, 1]])
        warp = (Dm @ M)[:2].astype(np.float32)
    tw = cv2.warpAffine(tn, warp, (g.shape[1], g.shape[0]), flags=cv2.INTER_CUBIC)
    erode_k = max(5, int(round(0.05 * rg)))
    inner = cv2.erode(mg.astype(np.uint8),
                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                (2 * erode_k + 1, 2 * erode_k + 1))).astype(bool)
    if inner.sum() < 1000:
        hiba("a stack korongja túl kicsi a kiértékeléshez.")

    # részlethűség: DoG részletsáv korrelációja a korong belsejében. A sáv
    # FIZIKAI (natív px-ben mért) szélessége állandó: drizzle-kimenetnél a
    # szigmák a skálával szorzódnak, különben a finomabb rácsot eleve
    # magasabb frekvenciákon mérnénk, mint a natívot (tisztességtelen összevetés).
    def dog(x, phys=True):
        k = s if phys else 1.0
        return cv2.GaussianBlur(x, (0, 0), 1.0 * k) - cv2.GaussianBlur(x, (0, 0), 6.0 * k)
    corr = float(np.corrcoef(dog(gn)[inner], dog(tw)[inner])[0, 1])
    # másodlagos: rögzített (kimeneti px-es) sáv – drizzle-nél ez a natívnál
    # finomabb részleteket is mér, de az igazság felskálázása ott korlátot szab
    corr_hf = float(np.corrcoef(dog(gn, phys=False)[inner], dog(tw, phys=False)[inner])[0, 1])

    # fotometriai illesztés: eredmény ≈ a·igazság + b, maradék RMSE a korong belsejében
    xs, ys = tw[inner], gn[inner]
    A = np.vstack([xs, np.ones_like(xs)]).T
    (pa, pb), *_ = np.linalg.lstsq(A, ys, rcond=None)
    rmse = float(np.sqrt(np.mean((ys - (pa * xs + pb)) ** 2)))

    # kráterkontraszt: (környezet − alj) / környezet, kráterenként mindkét képen
    craters = []
    for cr in truth["craters"]:
        p = warp @ np.array([cr["x"], cr["y"], 1.0])
        x, y = int(round(p[0])), int(round(p[1]))
        r_px = cr["r"] * s
        if r_px < 3.5:
            continue  # a legkisebb kráterek kontrasztja a mintavételezés miatt nem mérhető megbízhatóan
        w = int(np.ceil(2.1 * r_px)) + 2
        if not (w <= x < g.shape[1] - w and w <= y < g.shape[0] - w):
            continue
        yy_, xx_ = np.mgrid[y - w:y + w, x - w:x + w]
        d_ = np.hypot(xx_ - x, yy_ - y)
        floor_m = d_ < 0.55 * r_px
        ring_m = (d_ > 1.35 * r_px) & (d_ < 1.95 * r_px)

        def contrast(img):
            box = img[y - w:y + w, x - w:x + w]
            env = np.median(box[ring_m])
            return float((env - np.median(box[floor_m])) / max(env, 1e-6))
        c_stack, c_truth = contrast(gn), contrast(tw)
        if c_truth < 0.03:
            continue  # tengerbe eső / gyenge kráter: az arány zajos lenne
        craters.append(dict(r=float(cr["r"]), contrast_stack=c_stack, contrast_truth=c_truth,
                            ratio=c_stack / c_truth))
    ratios = [c["ratio"] for c in craters]

    # hamis sötét foltok: sötét pöttyök az eredményben, amelyek az igazságban nincsenek
    bg = cv2.GaussianBlur(gn, (0, 0), 8)
    rel = gn / np.maximum(bg, 1e-3)
    relt = tw / np.maximum(cv2.GaussianBlur(tw, (0, 0), 8), 1e-3)
    cand = ((rel < 0.96) & inner).astype(np.uint8)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(cand)
    max_area = max(200, int(600 * s * s))
    false_spots = []
    for j in range(1, n):
        area = stats[j, cv2.CC_STAT_AREA]
        if area < 4 or area > max_area:
            continue
        cx_, cy_ = cent[j]
        x0, y0 = int(cx_), int(cy_)
        hw = max(10, int(round(10 * s)))
        win = relt[max(0, y0 - hw):y0 + hw + 1, max(0, x0 - hw):x0 + hw + 1]
        if win.size and win.min() < 0.97:
            continue  # az igazságban is van ott sötét részlet (kráter, tengerperem)
        false_spots.append(dict(x=float(cx_), y=float(cy_), area=int(area),
                                depth=float(1 - rel[lab == j].min())))

    # regisztrációs maradék hiba: csempénkénti fáziskorreláció (DoG-sávon)
    tile = max(96, int(round(0.22 * rg))) // 2 * 2  # páros: a szelet mérete egyezzen az ablakkal
    shifts = []
    dog_g, dog_t = dog(gn), dog(tw)
    ys, xs = np.nonzero(inner)
    if len(ys):
        for cy_ in range(int(ys.min()) + tile // 2, int(ys.max()) - tile // 2, tile // 2):
            for cx_ in range(int(xs.min()) + tile // 2, int(xs.max()) - tile // 2, tile // 2):
                sl = (slice(cy_ - tile // 2, cy_ + tile // 2),
                      slice(cx_ - tile // 2, cx_ + tile // 2))
                if inner[sl].mean() < 0.95:
                    continue
                win = cv2.createHanningWindow((tile, tile), cv2.CV_32F)
                (dx, dy), resp = cv2.phaseCorrelate(
                    np.ascontiguousarray(dog_t[sl], np.float32),
                    np.ascontiguousarray(dog_g[sl], np.float32), win)
                if resp > 0.15 and abs(dx) < tile / 4 and abs(dy) < tile / 4:
                    shifts.append((dx, dy))
    if shifts:
        sh = np.array(shifts)
        reg_med = float(np.median(np.hypot(sh[:, 0], sh[:, 1])))
        reg_rms = float(np.sqrt(np.mean(sh[:, 0] ** 2 + sh[:, 1] ** 2)))
    else:
        reg_med = reg_rms = None

    out = dict(detail_corr=corr, detail_corr_hf=corr_hf,
               crater_ratio_median=float(np.median(ratios)) if ratios else None,
               crater_ratio_min=float(np.min(ratios)) if ratios else None,
               craters_measured=len(craters),
               photometric_rmse=rmse, photometric_a=float(pa), photometric_b=float(pb),
               false_spots=len(false_spots), false_spot_list=false_spots[:20],
               registration_median_px=reg_med, registration_rms_px=reg_rms,
               registration_median_native_px=(reg_med / s if reg_med is not None else None),
               registration_rms_native_px=(reg_rms / s if reg_rms is not None else None),
               registration_tiles=len(shifts),
               disc_radius_stack_px=float(rg), scale=float(s),
               run_seconds=run_seconds)
    print(json.dumps({k: v for k, v in out.items() if k != "false_spot_list"},
                     ensure_ascii=False))
    if ratios:
        print(f"ÖSSZEGZÉS: részlethűség {corr:.3f}; kráterkontraszt-arány medián "
              f"{out['crater_ratio_median']:.3f}, min {out['crater_ratio_min']:.3f} "
              f"({len(craters)} kráter); fotometriai RMSE {rmse:.4f} "
              f"(a={pa:.3f}, b={pb:+.3f}); hamis sötét folt: {len(false_spots)}")
    else:
        print(f"ÖSSZEGZÉS: részlethűség {corr:.3f}; kráterkontraszt nem mérhető; "
              f"fotometriai RMSE {rmse:.4f} (a={pa:.3f}, b={pb:+.3f}); "
              f"hamis sötét folt: {len(false_spots)}")
    for f in false_spots[:10]:
        print(f"  HAMIS folt: ({f['x']:.0f},{f['y']:.0f}) terület {f['area']} px, "
              f"mélység {f['depth']:.3f}")
    if reg_rms is not None:
        print(f"  regisztrációs maradék hiba: medián {reg_med:.2f} px, RMS {reg_rms:.2f} px "
              f"(natív px-ben: {reg_med / s:.2f} / {reg_rms / s:.2f}; {len(shifts)} csempe)")
    checks = [
        ("részlethűség", corr >= a.min_corr, f"{corr:.3f} >= {a.min_corr}"),
        ("kráterkontraszt-medián",
         bool(ratios) and out["crater_ratio_median"] >= a.min_crater_median,
         f"{out['crater_ratio_median']} >= {a.min_crater_median}"),
        ("fotometriai RMSE", rmse <= a.max_rmse, f"{rmse:.4f} <= {a.max_rmse}"),
        ("hamis foltok", len(false_spots) <= a.max_false_spots,
         f"{len(false_spots)} <= {a.max_false_spots}"),
        ("regisztrációs RMS (natív px)",
         reg_rms is not None and reg_rms / s <= a.max_reg_rms,
         f"{(reg_rms / s if reg_rms is not None else None)} <= {a.max_reg_rms} natív px"),
    ]
    failed = [f"{name} ({detail})" for name, ok, detail in checks if not ok]
    if failed:
        print("FAIL: " + "; ".join(failed))
    else:
        print("PASS: minden küszöb teljesült.")
    if a.out:
        vis = cv2.cvtColor(np.clip(gn * 200, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        for f in false_spots:
            cv2.circle(vis, (int(f["x"]), int(f["y"])), 18, (0, 0, 255), 2)
        if not cv2.imwrite(a.out, vis):
            hiba(f"az ábra nem írható: {a.out}")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()

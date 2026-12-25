"""Minőségi regressziós teszt egy paranccsal: szintetikus Hold- és Nap-anyag ismert igazsággal.

Használat:
  python tools/regresszio.py              # minden eset; összevetés az alapállapottal
  python tools/regresszio.py --rogzit     # a mostani eredmény lesz az alapállapot
  python tools/regresszio.py --eset hold_alap hold_telitett   # csak a megadott esetek
  python tools/regresszio.py -- --no-sat-mask                 # extra holdstack-kapcsolók minden esetre

A hold_gradiens esetben (szenzorhoz kötött, helyfüggő elmosódás) az ÉLESÍTETT kép kerül
kiértékelésre - ez a helyfüggő PSF-es dekonvolúciót védi; a többi esetben a stack.
Esetenként: szintetikus anyag készül (egyszer, utána gyorsítótárból), lefut a holdstack, a
kiértékelő (tools/eval_moon.py, tools/eval_sun.py) méri a részlethűséget, a kráterkontrasztot /
foltmélységet, a fotometriai hibát, a hamis foltokat és az illesztési maradékot. Az eredmény
összevetése a tools/regresszio_alap.json alapállapottal, tűréssel:
  - nagyobb-jobb mutató: legfeljebb TUR_ABS-szal romolhat
  - kisebb-jobb mutató: legfeljebb 5%-kal (+ kis abszolút tűrés) nőhet
  - hamis foltok száma: nem nőhet
A kimeneti képek SHA-256 lenyomata is összevetésre kerül: „bitre azonos” vagy „eltér” (ez csak
tájékoztató – szándékos változtatásnál eltér, a mutatók döntenek).
Kilépési kód: 0 = minden eset rendben, 1 = romlás, 2 = futási hiba.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

GYOKER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MUNKA = os.path.join(GYOKER, "eredmeny", "_regresszio")
ALAP = os.path.join(GYOKER, "tools", "regresszio_alap.json")

# eset: generátor, generátor-kapcsolók, holdstack-kapcsolók, kiértékelő
ESETEK = {
    "hold_alap": dict(gen="make_moon_test.py", gen_args=["--seed", "7"],
                      run_args=["--target", "moon", "--half-box", "16"], ert="moon"),
    "hold_telitett": dict(gen="make_moon_test.py", gen_args=["--seed", "7", "--exposure", "1.8"],
                          run_args=["--target", "moon", "--half-box", "16"], ert="moon"),
    "hold_ugras": dict(gen="make_moon_test.py",
                       gen_args=["--seed", "7", "--diam", "700", "--drift", "0.3", "--jump-at", "20",
                                 "--jump", "180,-100", "--swing", "30,5,900,0"],
                       run_args=["--target", "moon", "--half-box", "16", "--ugras-kezeles"], ert="moon"),
    "hold_gradiens": dict(gen="make_moon_test.py", gen_args=["--seed", "7", "--blur-grad", "2.0"],
                          run_args=["--target", "moon", "--half-box", "16"], ert="moon", kep="elesitett"),
    "nap": dict(gen="make_sun_test.py", gen_args=["--seed", "7", "--gran", "0.006", "--drift", "0.25"],
                run_args=["--target", "sun"], ert="sun"),
}

# mutató: (irány, abszolút tűrés)   irány +1 = nagyobb a jobb, -1 = kisebb a jobb
MUTATOK = {
    "moon": {"detail_corr": (+1, 0.003), "crater_ratio_median": (+1, 0.01), "crater_ratio_min": (+1, 0.03),
             "photometric_rmse": (-1, 0.0005), "false_spots": (0, 0), "registration_rms_px": (-1, 0.05)},
    "sun": {"detail_corr": (+1, 0.003), "spot_depth_ratio_median": (+1, 0.01),
            "spot_depth_ratio_min": (+1, 0.03), "false_spots": (0, 0)},
}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:16]


def futtat(cmd, naplo, kod=None):
    """kod: más forrásfa (holdstack csomaggal) - A/B összevetéshez; a generátor és a kiértékelő
    mindig ebből a fából fut."""
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    if kod:
        env["PYTHONPATH"] = os.path.abspath(kod)
    with open(naplo, "w", encoding="utf-8") as f:
        p = subprocess.run(cmd, cwd=os.path.abspath(kod) if kod else GYOKER, stdout=f,
                           stderr=subprocess.STDOUT, env=env)
    return p.returncode


def eset_fut(nev, e, extra, kod=None, cimke=""):
    gen_dir = os.path.join(MUNKA, "anyag", nev)
    truth = gen_dir + "_truth"
    if not os.path.isdir(truth):
        print(f"  anyag készítése ({e['gen']})…", flush=True)
        rc = futtat([sys.executable, os.path.join("tools", e["gen"]), gen_dir] + e["gen_args"],
                    os.path.join(MUNKA, f"{nev}_gen.log"))
        if rc != 0:
            raise RuntimeError(f"a generátor hibával állt meg ({rc}), napló: {nev}_gen.log")
    out = os.path.join(MUNKA, "kimenet" + (f"_{cimke}" if cimke else ""), nev)
    t0 = time.time()
    rc = futtat([sys.executable, "-m", "holdstack", gen_dir, "-o", out] + e["run_args"] + extra,
                os.path.join(MUNKA, f"{nev}{'_' + cimke if cimke else ''}_holdstack.log"), kod)
    sec = time.time() - t0
    if rc != 0:
        raise RuntimeError(f"a holdstack hibával állt meg ({rc}), napló: {nev}_holdstack.log")
    base = os.path.basename(gen_dir)
    stack = os.path.join(out, f"{base}_{e.get('kep', 'stack')}.tif")   # kiértékelt kép
    ev = "eval_moon.py" if e["ert"] == "moon" else "eval_sun.py"
    p = subprocess.run([sys.executable, os.path.join("tools", ev), stack, truth], cwd=GYOKER,
                       capture_output=True, text=True, encoding="utf-8",
                       env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    js = [ln for ln in p.stdout.splitlines() if ln.startswith("{")]
    if not js:
        raise RuntimeError(f"a kiértékelő nem adott eredményt:\n{p.stdout[-800:]}\n{p.stderr[-800:]}")
    m = json.loads(js[0])
    lenyomat = {fn: sha(os.path.join(out, f"{base}_{fn}.tif"))
                for fn in ("stack", "elesitett") if os.path.exists(os.path.join(out, f"{base}_{fn}.tif"))}
    return dict(mutatok={k: m.get(k) for k in MUTATOK[e["ert"]]}, lenyomat=lenyomat, mp=round(sec, 1))


def osszevet(nev, e, most, alap):
    hibak, sorok = [], []
    for k, (irany, tur) in MUTATOK[e["ert"]].items():
        v, b = most["mutatok"].get(k), (alap or {}).get("mutatok", {}).get(k)
        if v is None:
            sorok.append(f"    {k:26s} nincs érték")
            continue
        if b is None:
            sorok.append(f"    {k:26s} {v:.5g}  (nincs alapállapot)")
            continue
        if irany > 0:
            rossz = v < b - tur
        elif irany < 0:
            rossz = v > b * 1.05 + tur
        else:
            rossz = v > b
        jel = "ROMLÁS" if rossz else ("jobb" if (irany > 0 and v > b + tur) or (irany < 0 and v < b - tur)
                                       or (irany == 0 and v < b) else "ok")
        sorok.append(f"    {k:26s} {v:.5g}  (alap {b:.5g})  {jel}")
        if rossz:
            hibak.append(k)
    if alap:
        azonos = most["lenyomat"] == alap.get("lenyomat")
        sorok.append(f"    kimenet: {'bitre azonos' if azonos else 'eltér'} az alapállapottól; "
                     f"{most['mp']} s (alap {alap.get('mp')} s)")
    return hibak, sorok


def main():
    ap = argparse.ArgumentParser(description="Minőségi regressziós teszt szintetikus anyagon.")
    ap.add_argument("--rogzit", action="store_true", help="a mostani eredmény legyen az alapállapot")
    ap.add_argument("--eset", nargs="*", help=f"csak ezek: {', '.join(ESETEK)}")
    ap.add_argument("--kod", help="más forrásfa holdstack csomaggal (A/B összevetéshez)")
    ap.add_argument("--cimke", default="", help="kimeneti alkönyvtár-címke (pl. a --kod változathoz)")
    ap.add_argument("extra", nargs="*", help="'--' után extra holdstack-kapcsolók")
    a = ap.parse_args()
    nevek = a.eset or list(ESETEK)
    ismeretlen = [n for n in nevek if n not in ESETEK]
    if ismeretlen:
        print(f"Ismeretlen eset: {', '.join(ismeretlen)}")
        return 2
    os.makedirs(MUNKA, exist_ok=True)
    alap = json.load(open(ALAP, encoding="utf-8")) if os.path.exists(ALAP) else {}
    eredm, romlott, hibas = {}, [], []
    for n in nevek:
        print(f"\n=== {n} " + (f"(extra: {' '.join(a.extra)})" if a.extra else ""), flush=True)
        try:
            eredm[n] = eset_fut(n, ESETEK[n], a.extra, a.kod, a.cimke)
        except RuntimeError as ex:
            print(f"  HIBA: {ex}")
            hibas.append(n)
            continue
        h, sorok = osszevet(n, ESETEK[n], eredm[n], alap.get(n))
        print("\n".join(sorok))
        if h:
            romlott.append(f"{n}: {', '.join(h)}")
    if a.rogzit:
        if hibas or a.extra or a.kod:
            print("\nNem rögzítem: " + ("hibás eset volt." if hibas else "extra kapcsolókkal futott."))
            return 2
        alap.update(eredm)
        json.dump(alap, open(ALAP, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        print(f"\nAlapállapot rögzítve: {os.path.relpath(ALAP, GYOKER)}")
        return 0
    print("\n" + ("ÖSSZEGZÉS: RENDBEN – nincs romlás." if not romlott and not hibas else
                  "ÖSSZEGZÉS: " + "; ".join((["ROMLÁS " + r for r in romlott]) + (["HIBA " + h for h in hibas]))))
    return 2 if hibas else (1 if romlott else 0)


if __name__ == "__main__":
    sys.exit(main())

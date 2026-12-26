"""Parancssor: python -m holdstack <videó vagy képmappa> -o <kimeneti mappa> [opciók]

--auto: előbb a felvételhez hangolja a paramétereket (holdstack.autotune), majd azokkal fut.
A kifejezetten megadott opciók (pl. --percent 25) a hangolt értéket is felülírják.
"""
import argparse
import sys

from .pipeline import Config, run
from .autotune import DEFAULTS


def _kimenet_biztonsag():
    """Fájlba/csőbe irányított kimenetnél a Windows alapkódolása (pl. cp1252) nem tud minden karaktert
    (pl. a naplóban szereplő σ-t) kiírni; ilyenkor a program ne álljon le, a karakter helyett ? kerüljön."""
    for folyam in (sys.stdout, sys.stderr):
        try:
            folyam.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass


def main():
    _kimenet_biztonsag()
    p = argparse.ArgumentParser(prog="holdstack", description="Hold-stackelő (lucky imaging, multi-AP, önkalibráló flat)")
    p.add_argument("input", help="videófájl vagy képeket tartalmazó mappa")
    p.add_argument("-o", "--out", default="eredmeny", help="kimeneti mappa")
    p.add_argument("--target", default="moon", choices=["moon", "hold", "sun", "nap"],
                   help="célpont: moon/hold (alap) vagy sun/nap (fehér fényű napszűrős felvétel)")
    p.add_argument("--dust", dest="dust", action="store_true", default=None,
                   help="szenzorhoz rögzített porszemek eltávolítása (Napnál alapból be)")
    p.add_argument("--no-dust", dest="dust", action="store_false", help="porszem-eltávolítás kikapcsolása")
    p.add_argument("--no-sun-enhance", action="store_true", help="Nap: a kiemelt (_nap_kiemelt) változat elhagyása")
    p.add_argument("--no-sun-detail", action="store_true",
                   help="Nap: a részlet-változat (_nap_reszlet: umbra–penumbra + fáklyamezők) elhagyása")
    p.add_argument("--facula", type=float, default=2.5,
                   help="Nap: fáklyamező-kiemelés erőssége (alap: 2.5; 0 = nincs)")
    p.add_argument("--auto",action="store_true", help="paraméterek hangolása ehhez a felvételhez a futás előtt")
    p.add_argument("--trial", action="store_true",
                   help="próbafuttatásos kalibráció (AP-box × arány mini-stackekkel), majd teljes futás a legjobbal")
    p.add_argument("--trial-only", action="store_true",
                   help="csak a próbafuttatásos kalibráció; az eredmény <név>_kalibracio.json, stack nem készül")
    # a hangolható opciók alapértéke None: így tudjuk, mit adott meg kifejezetten a felhasználó
    p.add_argument("--percent", type=float, help=f"AP-nként a legjobb %% (alap: {DEFAULTS['percent']})")
    p.add_argument("--min-frames", type=int, help=f"legalább ennyi kocka (alap: {DEFAULTS['min_frames']})")
    p.add_argument("--candidates", type=float, help=f"videónál a globálisan legjobb %% (alap: {DEFAULTS['candidates']})")
    p.add_argument("--half-box", type=int, help=f"AP-box félszélesség px-ben (alap: {DEFAULTS['half_box']})")
    p.add_argument("--step", type=int, default=0, help="AP-rácsosztás (0 = 1.5 * half-box)")
    p.add_argument("--search", type=int, help=f"lokális keresési sugár px-ben (alap: {DEFAULTS['search']})")
    p.add_argument("--no-refine", action="store_true", help="második (finomító) mérés kihagyása")
    p.add_argument("--no-flat", action="store_true", help="vinyettálás-korrekció kikapcsolása")
    p.add_argument("--flat-deg", type=int, default=3)
    p.add_argument("--no-gain", action="store_true")
    p.add_argument("--sharpen", type=str,
                   help=f"wavelet rétegerősségek, csak --sharpen-mode wavelet esetén (alap: {DEFAULTS['sharpen']})")
    p.add_argument("--sharpen-mode", default="auto", choices=["auto", "wavelet"],
                   help="auto (alap): dekonvolúció a Hold pereméből mért PSF-fel; wavelet: a régi kézi élesítés")
    p.add_argument("--no-distortion", action="store_true", help="torzítás-önkalibráció kikapcsolása")
    p.add_argument("--dist-deg", type=int, default=3, help="torzításpolinom foka (2-4)")
    p.add_argument("--stretch", action="store_true",
                   help="automatikus széthúzás fej-térrel (alapból ki: a fényesség = a bemenetével)")
    p.add_argument("--knee", type=float, help=f"lágy csúcsfény-levágás kezdete (alap: {DEFAULTS['knee']})")
    p.add_argument("--no-ca", action="store_true", help="kromatikus aberráció korrekciójának kikapcsolása")
    p.add_argument("--defringe", type=float, help=f"színszegély-csillapítás 0-1 (alap: {DEFAULTS['defringe']})")
    p.add_argument("--mineral", type=float, default=4.0,
                   help="'mineral moon' színerősítés (alap: 4; Holdnál mindig készül, 0 = mégse)")
    p.add_argument("--deconv-strength", type=float, default=0.7,
                   help="dekonvolúciós élesítés erőssége 0-1 (alap: 0.7; nagyobb = élesebb, de zajosabb)")
    p.add_argument("--no-feliratozas", dest="feliratozas", action="store_false",
                   help="ne készüljön _feliratozott (holdfelszíni alakzatok nevével ellátott) kép")
    p.add_argument("--ido", default="", help="a felvétel ideje, ha a metaadatból nem olvasható "
                   "(helyi idő: \"2026-12-24 20:15\", vagy ISO időzónával)")
    p.add_argument("--geometria", action=argparse.BooleanOptionalAction, default=True,
                   help="sugárirányú lencsetorzítás-modell a polinom helyett, a Hold vándorlásából mérve: "
                        "a Hold arányai is helyesek (Hold; alapból be; ha nem mérhető, marad a polinom)")
    p.add_argument("--no-kiegyenlites", dest="kiegyenlites", action="store_false",
                   help="ne készüljön a normalizált ág (_kiegyenlitett_stack/_elesitett/_wavelet/_mineral)")
    p.add_argument("--no-psf-helyfuggo", dest="psf_helyfuggo", action="store_false",
                   help="egyetlen PSF a dekonvolúcióhoz (alap: helyfüggő, a perem szektoronként mérve)")
    p.add_argument("--sigma-clip", type=float, default=None,
                   help="pixelenkénti kiugróérték-szűrés a stackben, szigmában (alap: 2.5; 0 = ki)")
    p.add_argument("--no-sigma-clip", action="store_true", help="sigma-clip kikapcsolása")
    p.add_argument("--linearize-gamma", type=float, default=None,
                   help="gamma-linearizálás a feldolgozás elején, visszaalakítás a végén "
                        "(pl. 2.2; 0 = ki)")
    p.add_argument("--no-linearize", action="store_true", help="gamma-linearizálás kikapcsolása")
    p.add_argument("--ecc-warm", action="store_true", default=None,
                   help="globális illesztés időbeli kezdőértékkel (előző kocka homográfiája)")
    p.add_argument("--no-ecc-warm", dest="ecc_warm", action="store_false",
                   help="időbeli ECC-kezdőérték kikapcsolása")
    p.add_argument("--drizzle", type=float, default=None,
                   help="finomabb rácsra stackelés (1 = ki; 1.5 vagy 2 = drizzle-skála)")
    p.add_argument("--drizzle-pixfrac", type=float, default=None,
                   help="drizzle cseppméret a natív pixelhez képest (alap: 0.7; 0 = nincs lábnyom-simítás)")
    p.add_argument("--sat-mask", action="store_true", default=None,
                   help="telített pixelek lesúlyozása az AP-minőségben és a stack-súlyokban (alapból be)")
    p.add_argument("--no-sat-mask", dest="sat_mask", action="store_false",
                   help="telítettségi maszk kikapcsolása")
    p.add_argument("--ugras-kezeles", action="store_true", default=None,
                   help="ugró/kilengő kockák kezelése: kilengők eldobása, domináns terület válogatása")
    p.add_argument("--no-ugras-kezeles", dest="ugras_kezeles", action="store_false",
                   help="ugráskezelés kikapcsolása")
    p.add_argument("--ref-point", type=str, default=None,
                   help="kijelölt referencia pont a legjobb kockán, x,y formában (bekapcsolja az ugráskezelést)")
    p.add_argument("--dominans-terulet", action="store_true", default=None,
                   help="ránagyított részlet: csak a domináns terület klaszterének kockái maradnak")
    p.add_argument("--klaszter-sugar", type=float, default=None,
                   help="domináns terület / referencia-ROI sugara px-ben (alap: a képszélesség negyede)")
    p.add_argument("--sat-level", type=float, default=None,
                   help="telítettségi küszöb 0-1 (alap: 0.98)")
    p.add_argument("--workers", type=int, default=0)
    a = p.parse_args()
    from .sysutil import disable_power_throttling
    disable_power_throttling()

    v = dict(DEFAULTS)
    if a.auto:
        from .autotune import analyse, suggest
        print("[  hangolás ] a felvétel előzetes elemzése…", flush=True)
        tuned, why = suggest(analyse(a.input))
        v.update(tuned)
        print("[  hangolás ] javasolt beállítások:", flush=True)
        for w in why:
            print("    - " + w, flush=True)
    for key, arg in (("percent", a.percent), ("min_frames", a.min_frames), ("candidates", a.candidates),
                     ("half_box", a.half_box), ("search", a.search), ("knee", a.knee),
                     ("defringe", a.defringe), ("sharpen", a.sharpen)):
        if arg is not None:
            v[key] = arg
    try:
        sharpen = tuple(float(x) for x in str(v["sharpen"]).split(","))
    except ValueError:
        p.error(f"a --sharpen értéke vesszővel elválasztott számokból álljon (pl. 2,1.5,1.2,1), nem: {v['sharpen']!r}")
    try:
        cfg = _config(a, v, sharpen)
    except ValueError as e:
        print(f"Hiba: {e}", file=sys.stderr)
        raise SystemExit(2)
    try:
        run(a.input, a.out, cfg)
    except ValueError as e:
        print(f"Hiba: {e}", file=sys.stderr)
        raise SystemExit(2)


def _config(a, v, sharpen):
    return Config(stack_percent=float(v["percent"]), min_frames=int(v["min_frames"]),
                 candidate_percent=float(v["candidates"]), half_box=int(v["half_box"]), step=a.step,
                 search=int(v["search"]), refine=not a.no_refine,
                 flat=v["flat"] and not a.no_flat, flat_deg=a.flat_deg, gain=not a.no_gain,
                 distortion=v["distortion"] and not a.no_distortion, dist_deg=a.dist_deg,
                 stretch=a.stretch, knee=float(v["knee"]), ca=not a.no_ca, defringe=float(v["defringe"]),
                 mineral=a.mineral, sharpen=sharpen,
                 trial=a.trial, trial_only=a.trial_only, workers=a.workers,
                 target="sun" if a.target in ("sun", "nap") else "moon", dust=a.dust,
                 sun_enhance=not a.no_sun_enhance, sun_detail=not a.no_sun_detail, facula_gain=a.facula,
                 sharpen_mode=a.sharpen_mode, deconv_strength=a.deconv_strength,
                 psf_helyfuggo=a.psf_helyfuggo, kiegyenlites=a.kiegyenlites, feliratozas=a.feliratozas, geometria=a.geometria, ido=a.ido,
                 **_extra(a))



def _extra(a):
    """A 3. lépés kapcsolói: csak a kifejezetten megadott érték írja felül a
    Config alapértékét, így az alapértelmezés egy helyen (a Config-ban) dől el."""
    out = {}
    if a.no_sigma_clip:
        out["sigma_clip"] = 0.0
    elif a.sigma_clip is not None:
        out["sigma_clip"] = a.sigma_clip
    if a.no_linearize:
        out["linearize_gamma"] = 0.0
    elif a.linearize_gamma is not None:
        out["linearize_gamma"] = a.linearize_gamma
    if a.ecc_warm is not None:
        out["ecc_warm"] = a.ecc_warm
    if a.drizzle is not None:
        out["drizzle"] = a.drizzle
    if a.drizzle_pixfrac is not None:
        out["drizzle_pixfrac"] = a.drizzle_pixfrac
    if a.sat_mask is not None:
        out["sat_mask"] = a.sat_mask
    if a.sat_level is not None:
        out["sat_level"] = a.sat_level
    if a.ugras_kezeles is not None:
        out["ugras_kezeles"] = a.ugras_kezeles
    if a.ref_point is not None:
        try:
            rx, ry = (float(v) for v in a.ref_point.split(","))
        except ValueError:
            raise ValueError(f"a --ref-point értéke x,y formájú legyen (pl. 600,550), nem: {a.ref_point!r}")
        out["ref_point"] = (rx, ry)
    if a.dominans_terulet is not None:
        out["dominans_terulet"] = a.dominans_terulet
    if a.klaszter_sugar is not None:
        out["klaszter_sugar"] = a.klaszter_sugar
    return out

if __name__ == "__main__":
    main()


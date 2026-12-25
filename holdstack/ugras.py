"""Ugró és kilengő kockák kezelése (meglökött távcső, ránagyított részlet).

A tools/prototipus_ugras.py tiszta függvényeinek pipeline-változata.
A pipeline az elemzés után, a jelöltválogatás előtt hívja, ha a
Config.ugras_kezeles be van kapcsolva:

- szegmensek(): a korongközéppont-sorozatból ugrásoknál szegmenshatárt
  jelez, a képből kilengő (középpontja a képmezőn kívül eső vagy
  hiányzó) kockákat eldobásra jelöli. A képben maradó ugrás utáni
  kockák megmaradnak: a globális illesztés a referenciához történik,
  így az ugrás önmagában nem veszít kockát.
- dominans_terulet(): pozíció-klaszterezés ránagyított részlethez.
  Referencia ponttal az akörüli kockák maradnak, anélkül a
  legsűrűbb klaszter (a videó által követett terület).
- valogatas(): a kettő együtt, naplózható eredménnyel.
"""
import numpy as np


def szegmensek(kozeppontok, kep_meret, korong_sugar, ugras_kuszob=None):
    """kozeppontok: (N,2) korongközéppont, NaN ha nincs korong a kockán.
    kep_meret: (W,H), korong_sugar px-ben.
    Visszaad: (megtartott indexek, szegmenshatárok, eldobott indexek)."""
    kp = np.asarray(kozeppontok, float)
    W, H = kep_meret
    if ugras_kuszob is None:
        ugras_kuszob = 0.5 * korong_sugar
    bent = np.isfinite(kp).all(1) & \
        (kp[:, 0] > -0.2 * korong_sugar) & (kp[:, 0] < W + 0.2 * korong_sugar) & \
        (kp[:, 1] > -0.2 * korong_sugar) & (kp[:, 1] < H + 0.2 * korong_sugar)
    hatarok, elozo = [], None
    for i in range(len(kp)):
        if not bent[i]:
            continue
        if elozo is not None and np.hypot(*(kp[i] - kp[elozo])) > ugras_kuszob:
            hatarok.append(i)
        elozo = i
    return np.nonzero(bent)[0], hatarok, np.nonzero(~bent)[0]


def dominans_terulet(poziciok, sugar, referencia=None):
    """Pozíciók (N,2): a kocka által mutatott terület középpontja.
    Sűrűség-alapú klaszter: minden pont körül megszámoljuk a sugar-on
    belüli szomszédokat, a legsűrűbb pont klasztere a domináns.
    Referencia ponttal az akörüli klaszter nyer.
    Visszaad: (indexek a bemeneti tömbbe, klaszterközéppont)."""
    poz = np.asarray(poziciok, float)
    if referencia is None:
        d = np.hypot(poz[:, None, 0] - poz[None, :, 0],
                     poz[:, None, 1] - poz[None, :, 1])
        cel = poz[int(np.argmax((d <= sugar).sum(1)))]
    else:
        cel = np.asarray(referencia, float)
    tav = np.hypot(poz[:, 0] - cel[0], poz[:, 1] - cel[1])
    return np.nonzero(tav <= sugar)[0], cel


def valogatas(kozeppontok, kep_meret, korong_sugar, ref_pont=None,
              ref_kozeppont=None, klaszter_sugar=None, ugras_kuszob=None,
              dominans=False, teruletek=None):
    """Teljes válogatás az elemzés középpont-sorozatára.

    ref_pont: (x,y) a felhasználó által kijelölt pont a referencia-
    kockán (teljes képkocka-koordinátában). Ilyenkor azok a kockák
    maradnak, amelyeken ez a felszíni pont a képmezőn belül van:
    a pont helye a kockán a korongközéppont eltolásával becsülhető
    (ref_kozeppont a referencia-kocka korongközéppontja). A ROI
    sugara klaszter_sugar (alap: a kép szélességének negyede):
    a pont körüli lényeges részletnek is a képen kell lennie, ezért
    a pontnak legalább ennyire a kép belsejében kell lennie.
    dominans=True esetén (ref_pont nélkül) domináns-terület
    klaszterezés fut ránagyított, vándorló részlethez. Alapból ki:
    képben maradó ugrásnál mindkét szegmens kockái megmaradnak.

    Visszaad: dict(megtartott=[...], eldobott_kilengo=[...],
    eldobott_klaszter=[...], szegmenshatarok=[...], info=str)."""
    kp = np.asarray(kozeppontok, float)
    W, H = kep_meret
    if klaszter_sugar is None:
        klaszter_sugar = 0.25 * W
    megtart, hatarok, kilengo = szegmensek(kp, kep_meret, korong_sugar, ugras_kuszob)
    if teruletek is not None:
        # kilengésnél a korong kimegy a képből: a maradék maszk-szelet
        # középpontja még képben lehet, de a területe a szokásos töredéke.
        # A mediánterület 35%-a alatti kocka kilengőnek számít; a
        # kétszeresénél nagyobb maszk sem korong (üres, sötét kockán a
        # maszk az egész képet lefedi), az is eldobandó.
        ter = np.asarray(teruletek, float)
        med = np.median(ter[ter > 0]) if (ter > 0).any() else 0
        kicsi = np.nonzero((ter < 0.35 * med) | (ter > 2.0 * med))[0] if med > 0 else np.array([], int)
        if len(kicsi):
            kilengo = np.unique(np.concatenate([kilengo, kicsi]))
            megtart = np.array([i for i in megtart if i not in set(kicsi.tolist())], int)
            # szegmenshatár csak megtartott kockánál értelmes
            hatarok = [h for h in hatarok if h in set(megtart.tolist())]
    info = (f"ugráskezelés: {len(hatarok) + 1} szegmens"
            + (f" (határok: {hatarok})" if hatarok else "")
            + f", kilengő/korong nélküli kocka eldobva: {len(kilengo)}")
    eldobott_klaszter = []
    if len(megtart) and ref_pont is not None:
        # a kijelölt felszíni pont helye minden kockán
        eltolas = np.asarray(ref_pont, float) - np.asarray(ref_kozeppont, float)
        pont = kp[megtart] + eltolas
        m = klaszter_sugar
        bent = (pont[:, 0] >= m) & (pont[:, 0] <= W - m) & \
               (pont[:, 1] >= m) & (pont[:, 1] <= H - m)
        eldobott_klaszter = megtart[~bent].tolist()
        megtart = megtart[bent]
        info += (f"; referencia pont ({ref_pont[0]:g},{ref_pont[1]:g}), "
                 f"ROI-sugár {m:g} px: {len(eldobott_klaszter)} kocka eldobva, "
                 f"mert a pont körüli részlet nincs a képen")
    elif dominans and len(megtart) > 2:
        idx, cel = dominans_terulet(kp[megtart], klaszter_sugar)
        if len(idx) < len(megtart):
            eldobott_klaszter = sorted(set(megtart.tolist()) - set(megtart[idx].tolist()))
            megtart = megtart[idx]
            info += (f"; domináns terület klasztere ({cel[0]:.0f},{cel[1]:.0f}) körül, "
                     f"sugár {klaszter_sugar:g} px: {len(eldobott_klaszter)} kocka eldobva")
    info += f"; marad {len(megtart)} kocka"
    return dict(megtartott=[int(i) for i in megtart],
                eldobott_kilengo=[int(i) for i in kilengo],
                eldobott_klaszter=[int(i) for i in eldobott_klaszter],
                szegmenshatarok=[int(i) for i in hatarok],
                info=info)

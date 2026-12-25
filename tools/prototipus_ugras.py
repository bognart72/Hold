"""Prototípus (kapcsolható funkció terve): ugró/kilengő kockák kezelése.

Nem része a pipeline-nak. Két tiszta függvény + szintetikus önteszt:
- szegmensek(): kockánkénti korongközéppont-sorozatból ugrásoknál vág,
  kilengő (képből kiment) kockákat eldobásra jelöl.
- dominans_terulet(): pozíció-klaszterezés ránagyított részlethez;
  a legnagyobb klaszter a követett terület, a többi eldobható.
Referencia pont esetén a klaszterközéppont helyett a felhasználó pontja
a cél, és a ROI-távolság dönt.
"""
import numpy as np


def szegmensek(kozeppontok, kep_meret, korong_sugar, ugras_kuszob=None):
    """kozeppontok: (N,2) korongközéppont vagy NaN, ha nincs korong.
    Visszaad: megtartott indexek, szegmenshatárok, eldobott indexek."""
    W, H = kep_meret
    if ugras_kuszob is None:
        ugras_kuszob = 0.5 * korong_sugar
    bent = np.isfinite(kozeppontok).all(1) & \
        (kozeppontok[:, 0] > -0.2 * korong_sugar) & \
        (kozeppontok[:, 0] < W + 0.2 * korong_sugar) & \
        (kozeppontok[:, 1] > -0.2 * korong_sugar) & \
        (kozeppontok[:, 1] < H + 0.2 * korong_sugar)
    hatarok, elozo = [], None
    for i in range(len(kozeppontok)):
        if not bent[i]:
            continue
        if elozo is not None and np.hypot(*(kozeppontok[i] - kozeppontok[elozo])) > ugras_kuszob:
            hatarok.append(i)
        elozo = i
    return np.nonzero(bent)[0], hatarok, np.nonzero(~bent)[0]


def dominans_terulet(poziciok, sugar, referencia=None):
    """Pozíciók (N,2): a kocka által mutatott terület középpontja a
    referencia-kocka koordinátáiban. Sűrűség-alapú klaszter: minden pont
    körül megszámoljuk a sugar-on belüli szomszédokat, a legsűrűbb pont
    klasztere a domináns. Referencia ponttal az akörüli klaszter nyer."""
    d = np.hypot(poziciok[:, None, 0] - poziciok[None, :, 0],
                 poziciok[:, None, 1] - poziciok[None, :, 1])
    if referencia is None:
        kozep = int(np.argmax((d <= sugar).sum(1)))
        cel = poziciok[kozep]
    else:
        cel = np.asarray(referencia, float)
    tav = np.hypot(poziciok[:, 0] - cel[0], poziciok[:, 1] - cel[1])
    return np.nonzero(tav <= sugar)[0], cel


if __name__ == "__main__":
    rng = np.random.default_rng(7)
    # 1. teszt: 60 kocka, ugrás a 30.-nál, kilengés 45-49
    kp = np.tile([600.0, 600.0], (60, 1)) + rng.normal(0, 3, (60, 2))
    kp[30:] += [350, -200]
    kp[45:50] = [2000, 600]
    megtart, hatar, eldob = szegmensek(kp, (1200, 1200), 425)
    assert hatar == [30], hatar
    assert list(eldob) == [45, 46, 47, 48, 49], eldob
    assert len(megtart) == 55
    print("ugras-teszt OK: hatar", hatar, "eldobva", list(eldob), "megtartva", len(megtart))
    # 2. teszt: ránagyított részlet, domináns terület + kilengések
    poz = np.vstack([rng.normal([0, 0], 15, (70, 2)),
                     rng.normal([500, 300], 20, (20, 2)),
                     rng.normal([-400, 100], 20, (10, 2))])
    idx, cel = dominans_terulet(poz, sugar=80)
    assert len(idx) == 70, len(idx)
    idx2, _ = dominans_terulet(poz, sugar=80, referencia=[500, 300])
    assert len(idx2) == 20, len(idx2)
    print("dominans-teszt OK: dominans", len(idx), "referencia-ponttal", len(idx2))

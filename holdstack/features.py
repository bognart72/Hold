"""Holdfelszíni alakzatok automatikus azonosítása és feliratozása.

1. Efemerisz (Meeus, Astronomical Algorithms 25., 47., 53. fejezet, rövidített sorok): a felvétel
   időpontjából a Föld- és a Nap-alatti szelenografikus pont (optikai libráció, megvilágítás).
   Geocentrikus számítás (a megfigyelő helyét nem használjuk): a hiba a perem közelében ~1°.
2. Tájolás: a képen a Hold elforgatása (alt-az távcső + telefon tetszőleges szögben) és egy esetleges
   tükrözés ismeretlen. A perem köréből (középpont, sugár) és a fenti geometriából egy modellképet
   számolunk (tengerek albedója × Lommel–Seeliger-megvilágítás), és azt az elforgatást/tükrözést
   keressük, amellyel a modell a képpel a legjobban korrelál. Bizonytalan illeszkedésnél nincs felirat.
3. Felirat: a táblázat alakzatai a látható, megvilágított oldalon, méret szerint, átfedés nélkül.

A koordináták kerekítettek (~0,5–1°), a feliratozás áttekintő jellegű, nem térképészeti pontosságú.
"""
import math
from datetime import datetime, timezone

import numpy as np
import cv2

R_MOON_KM = 1737.4

# (név, szél., hossz. [K +], átmérő km, fajta: M = tenger/síkság, C = kráter)
FEATURES = [
    ("Mare Imbrium", 33.0, -16.0, 1145, "M"),
    ("Oceanus Procellarum", 20.0, -57.0, 2500, "M"),
    ("Mare Serenitatis", 28.0, 17.5, 674, "M"),
    ("Mare Tranquillitatis", 8.5, 31.4, 873, "M"),
    ("Mare Crisium", 17.0, 59.1, 556, "M"),
    ("Mare Fecunditatis", -7.8, 51.3, 909, "M"),
    ("Mare Nectaris", -15.2, 35.5, 333, "M"),
    ("Mare Nubium", -21.3, -16.6, 715, "M"),
    ("Mare Humorum", -24.4, -38.6, 389, "M"),
    ("Mare Cognitum", -10.0, -23.1, 376, "M"),
    ("Mare Insularum", 7.5, -30.9, 513, "M"),
    ("Mare Vaporum", 13.3, 3.6, 245, "M"),
    ("Mare Frigoris", 56.0, 1.4, 1596, "M"),
    ("Mare Smythii", -1.3, 87.0, 373, "M"),
    ("Mare Marginis", 13.3, 86.1, 420, "M"),
    ("Mare Humboldtianum", 56.8, 81.5, 273, "M"),
    ("Mare Australe", -38.9, 93.0, 603, "M"),
    ("Sinus Iridum", 44.1, -31.5, 236, "M"),
    ("Sinus Medii", 2.4, 1.7, 335, "M"),
    ("Sinus Aestuum", 10.9, -8.8, 290, "M"),
    ("Sinus Roris", 54.0, -56.6, 202, "M"),
    ("Lacus Somniorum", 38.0, 29.2, 384, "M"),
    ("Palus Putredinis", 26.5, 0.4, 161, "M"),
    ("Copernicus", 9.6, -20.1, 96, "C"),
    ("Tycho", -43.3, -11.4, 85, "C"),
    ("Kepler", 8.1, -38.0, 31, "C"),
    ("Aristarchus", 23.7, -47.5, 40, "C"),
    ("Plato", 51.6, -9.4, 101, "C"),
    ("Archimedes", 29.7, -4.0, 81, "C"),
    ("Eratosthenes", 14.5, -11.3, 58, "C"),
    ("Aristoteles", 50.2, 17.3, 88, "C"),
    ("Eudoxus", 44.3, 16.2, 67, "C"),
    ("Posidonius", 31.9, 30.0, 95, "C"),
    ("Atlas", 46.7, 44.4, 87, "C"),
    ("Hercules", 46.7, 39.1, 69, "C"),
    ("Endymion", 53.9, 57.0, 123, "C"),
    ("Cleomedes", 27.7, 56.0, 125, "C"),
    ("Geminus", 34.5, 56.7, 85, "C"),
    ("Macrobius", 21.3, 46.0, 63, "C"),
    ("Proclus", 16.1, 46.8, 28, "C"),
    ("Langrenus", -8.9, 60.9, 132, "C"),
    ("Vendelinus", -16.4, 61.6, 147, "C"),
    ("Petavius", -25.3, 60.4, 177, "C"),
    ("Wrottesley", -23.9, 56.8, 57, "C"),
    ("Snellius", -29.3, 55.7, 82, "C"),
    ("Stevinus", -32.5, 54.2, 74, "C"),
    ("Furnerius", -36.0, 60.6, 125, "C"),
    ("Rheita", -37.1, 47.2, 70, "C"),
    ("Metius", -40.3, 43.3, 88, "C"),
    ("Fabricius", -42.9, 42.0, 78, "C"),
    ("Janssen", -44.9, 41.5, 190, "C"),
    ("Piccolomini", -29.7, 32.2, 88, "C"),
    ("Fracastorius", -21.5, 33.2, 112, "C"),
    ("Theophilus", -11.4, 26.3, 99, "C"),
    ("Cyrillus", -13.2, 24.0, 98, "C"),
    ("Catharina", -18.0, 23.6, 100, "C"),
    ("Hipparchus", -5.1, 5.2, 138, "C"),
    ("Albategnius", -11.2, 4.0, 131, "C"),
    ("Ptolemaeus", -9.2, -1.8, 154, "C"),
    ("Alphonsus", -13.4, -2.9, 108, "C"),
    ("Arzachel", -18.3, -1.9, 96, "C"),
    ("Purbach", -25.5, -2.3, 118, "C"),
    ("Regiomontanus", -28.3, -1.0, 126, "C"),
    ("Walter", -33.1, 0.7, 132, "C"),
    ("Stoefler", -41.1, 6.0, 126, "C"),
    ("Maurolycus", -41.8, 14.0, 114, "C"),
    ("Maginus", -50.0, -6.2, 194, "C"),
    ("Clavius", -58.4, -14.4, 225, "C"),
    ("Moretus", -70.6, -5.5, 111, "C"),
    ("Longomontanus", -49.6, -21.7, 157, "C"),
    ("Pitatus", -29.9, -13.5, 106, "C"),
    ("Bullialdus", -20.7, -22.2, 61, "C"),
    ("Gassendi", -17.6, -40.0, 110, "C"),
    ("Letronne", -10.8, -42.5, 119, "C"),
    ("Schickard", -44.3, -55.3, 206, "C"),
    ("Wargentin", -49.6, -60.2, 84, "C"),
    ("Bailly", -66.5, -69.1, 287, "C"),
    ("Grimaldi", -5.2, -68.6, 173, "C"),
    ("Riccioli", -3.0, -74.6, 139, "C"),
    ("Hevelius", 2.2, -67.6, 115, "C"),
    ("Reinhold", 3.3, -22.8, 42, "C"),
    ("Timocharis", 26.7, -13.1, 33, "C"),
    ("Pythagoras", 63.7, -63.0, 145, "C"),
    ("Manilius", 14.5, 9.1, 39, "C"),
    ("Menelaus", 16.3, 16.0, 26, "C"),
]

# híres, könnyen felismerhető alakzatok: a feliratozásban elsőbbséget kapnak
PRIORITY = {"Tycho", "Copernicus", "Kepler", "Aristarchus", "Plato", "Clavius", "Petavius", "Langrenus",
            "Theophilus", "Ptolemaeus", "Grimaldi", "Posidonius", "Archimedes", "Gassendi", "Schickard"}

# a modell sötét foltjai a tengereken kívül (sötét aljzatú kráterek)
_DARK_EXTRA = [("Grimaldi", -5.2, -68.6, 173), ("Plato", 51.6, -9.4, 101)]
# tengerek alakja tengelyarányokkal (fél-tengely fokban: szél. irányban, hossz. irányban)
_MARE_SHAPE = {
    "Oceanus Procellarum": [(28.0, -52.0, 16, 14), (8.0, -58.0, 13, 10), (-5.0, -45.0, 8, 8)],
    "Mare Frigoris": [(56.0, -20.0, 4.5, 24), (57.0, 20.0, 4.5, 22)],
    "Mare Fecunditatis": [(-7.8, 51.3, 11, 8)],
    "Mare Crisium": [(17.0, 59.1, 7, 9.5)],
}


# --------------------------------------------------------------------------- efemerisz ----------
def _jd(dt):
    """Julián-dátum egy UTC datetime-ból."""
    dt = dt.astimezone(timezone.utc)
    y, m = dt.year, dt.month
    d = dt.day + (dt.hour + (dt.minute + (dt.second + dt.microsecond * 1e-6) / 60.0) / 60.0) / 24.0
    if m <= 2:
        y -= 1
        m += 12
    a = y // 100
    b = 2 - a + a // 4
    return int(365.25 * (y + 4716)) + int(30.6001 * (m + 1)) + d + b - 1524.5


_L_TERMS = [(0, 0, 1, 0, 6288774), (2, 0, -1, 0, 1274027), (2, 0, 0, 0, 658314), (0, 0, 2, 0, 213618),
            (0, 1, 0, 0, -185116), (0, 0, 0, 2, -114332), (2, 0, -2, 0, 58793), (2, -1, -1, 0, 57066),
            (2, 0, 1, 0, 53322), (2, -1, 0, 0, 45758), (0, 1, -1, 0, -40923), (1, 0, 0, 0, -34720),
            (0, 1, 1, 0, -30383), (2, 0, 0, -2, 15327), (0, 0, 1, 2, -12528), (0, 0, 1, -2, 10980),
            (4, 0, -1, 0, 10675), (0, 0, 3, 0, 10034), (4, 0, -2, 0, 8548), (2, 1, -1, 0, -7888),
            (2, 1, 0, 0, -6766), (1, 0, -1, 0, -5163), (1, 1, 0, 0, 4987), (2, -1, 1, 0, 4036)]
_R_TERMS = [(0, 0, 1, 0, -20905355), (2, 0, -1, 0, -3699111), (2, 0, 0, 0, -2955968), (0, 0, 2, 0, -569925),
            (0, 1, 0, 0, 48888), (0, 0, 0, 2, -3149), (2, 0, -2, 0, 246158), (2, -1, -1, 0, -152138),
            (2, 0, 1, 0, -170733), (2, -1, 0, 0, -204586), (0, 1, -1, 0, -129620), (1, 0, 0, 0, 108743),
            (0, 1, 1, 0, 104755)]
_B_TERMS = [(0, 0, 0, 1, 5128122), (0, 0, 1, 1, 280602), (0, 0, 1, -1, 277693), (2, 0, 0, -1, 173237),
            (2, 0, -1, 1, 55413), (2, 0, -1, -1, 46271), (2, 0, 0, 1, 32573), (0, 0, 2, 1, 17198),
            (2, 0, 1, -1, 9266), (0, 0, 2, -1, 8822), (2, -1, 0, -1, 8216), (2, 0, -2, -1, 4324)]


def ephemeris(dt):
    """Szelenografikus Föld-alatti (l, b) és Nap-alatti (l0, b0) pont fokban, plusz a fázisszög.
    dt: időzónás datetime (UTC-re váltva)."""
    T = (_jd(dt) + 69.0 / 86400.0 - 2451545.0) / 36525.0
    r = math.radians
    Lp = 218.3164477 + 481267.88123421 * T
    D = 297.8501921 + 445267.1114034 * T
    M = 357.5291092 + 35999.0502909 * T
    Mp = 134.9633964 + 477198.8675055 * T
    F = 93.2720950 + 483202.0175233 * T
    E = 1 - 0.002516 * T

    def ssum(terms, fn):
        s = 0.0
        for d, m, mp, f, c in terms:
            s += c * (E ** abs(m)) * fn(r(d * D + m * M + mp * Mp + f * F))
        return s

    A1 = 119.75 + 131.849 * T
    A2 = 53.09 + 479264.290 * T
    A3 = 313.45 + 481266.484 * T
    sl = ssum(_L_TERMS, math.sin) + 3958 * math.sin(r(A1)) + 1962 * math.sin(r(Lp - F)) + 318 * math.sin(r(A2))
    sb = (ssum(_B_TERMS, math.sin) - 2235 * math.sin(r(Lp)) + 382 * math.sin(r(A3))
          + 175 * math.sin(r(A1 - F)) + 175 * math.sin(r(A1 + F)) + 127 * math.sin(r(Lp - Mp))
          - 115 * math.sin(r(Lp + Mp)))
    sr = ssum(_R_TERMS, math.cos)
    lam = Lp + sl / 1e6
    beta = sb / 1e6
    dist = 385000.56 + sr / 1000.0
    Om = 125.0445479 - 1934.1362891 * T
    # Nap (kis pontosságú)
    L0 = 280.46646 + 36000.76983 * T
    C = ((1.914602 - 0.004817 * T) * math.sin(r(M)) + (0.019993 - 0.000101 * T) * math.sin(r(2 * M))
         + 0.000289 * math.sin(r(3 * M)))
    lsun = L0 + C
    e = 0.016708634
    nu = M + C
    Rau = 1.000001018 * (1 - e * e) / (1 + e * math.cos(r(nu)))
    I = r(1.54242)

    def libr(lmb, bet):
        W = r(lmb - Om)
        bb = r(bet)
        A = math.degrees(math.atan2(math.sin(W) * math.cos(bb) * math.cos(I) - math.sin(bb) * math.sin(I),
                                    math.cos(W) * math.cos(bb)))
        lo = (A - F + 180.0) % 360.0 - 180.0
        la = math.degrees(math.asin(-math.sin(W) * math.cos(bb) * math.sin(I) - math.sin(bb) * math.cos(I)))
        return lo, la

    l, b = libr(lam, beta)
    k = dist / (Rau * 149597870.7)
    lamH = lsun + 180.0 + k * 57.296 * math.cos(r(beta)) * math.sin(r(lsun - lam))
    l0, b0 = libr(lamH, k * beta)
    # fázisszög: a Föld- és a Nap-irány szöge a Holdról
    ve = _vec(b, l)
    vs = _vec(b0, l0)
    phase = math.degrees(math.acos(float(np.clip(np.dot(ve, vs), -1, 1))))
    return dict(l=l, b=b, l0=l0, b0=b0, phase_angle=phase,
                illuminated=0.5 * (1 + math.cos(r(phase))))


def _vec(lat, lon):
    la, lo = math.radians(lat), math.radians(lon)
    return np.array([math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)])


def capture_time(path):
    """A felvétel ideje (UTC datetime) a videó/kép metaadataiból; None, ha nincs.
    Videó: ffprobe creation_time (UTC). Kép: EXIF DateTimeOriginal + OffsetTimeOriginal
    (eltolás nélkül a gép helyi időzónájával). A helyadatokat nem olvassuk."""
    import os
    import subprocess
    if os.path.isdir(path):
        ims = sorted(f for f in os.listdir(path) if f.lower().endswith((".jpg", ".jpeg", ".tif", ".tiff", ".png")))
        if not ims:
            return None
        path = os.path.join(path, ims[0])
    ext = os.path.splitext(path)[1].lower()
    if ext in (".jpg", ".jpeg", ".tif", ".tiff", ".png", ".webp"):
        try:
            from PIL import Image
            ex = Image.open(path).getexif()
            sub = ex.get_ifd(0x8769)
            s = sub.get(36867) or ex.get(306)
            if not s:
                return None
            dt = datetime.strptime(s.strip(), "%Y:%m:%d %H:%M:%S")
            off = sub.get(36881)
            if off:
                sg = 1 if off[0] == "+" else -1
                hh, mm = off[1:].split(":")
                from datetime import timedelta
                dt = dt.replace(tzinfo=timezone(sg * timedelta(hours=int(hh), minutes=int(mm))))
            else:
                dt = dt.astimezone()
            return dt.astimezone(timezone.utc)
        except Exception:
            return None
    try:
        out = subprocess.run(["ffprobe", "-v", "quiet", "-show_entries", "format_tags=creation_time",
                              "-of", "default=nw=1:nk=1", path], capture_output=True, text=True, timeout=30).stdout
        s = out.strip().splitlines()[0] if out.strip() else ""
        if not s:
            return None
        return datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(timezone.utc)
    except Exception:
        return None


def parse_time(s):
    """Kézi időpont: 'ÉÉÉÉ-HH-NN ÓÓ:PP' helyi idő, vagy ISO alak időzónával."""
    dt = datetime.fromisoformat(s.strip().replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.astimezone()
    return dt.astimezone(timezone.utc)


# --------------------------------------------------------------------------- modell + tájolás ---
def _albedo(lat, lon):
    """Durva albedó-modell: felföld 1, tengerek ~0,55, lágy (Gauss-szerű) peremmel."""
    A = np.ones_like(lat, np.float32)
    dark = np.zeros_like(lat, np.float32)
    blobs = []
    for name, la, lo, dkm, kind in FEATURES:
        if kind != "M":
            continue
        if name in _MARE_SHAPE:
            blobs += _MARE_SHAPE[name]
        else:
            rd = dkm / 2.0 / (R_MOON_KM * math.pi / 180.0)
            blobs.append((la, lo, rd, rd))
    for _, la, lo, dkm in _DARK_EXTRA:
        rd = dkm / 2.0 / (R_MOON_KM * math.pi / 180.0)
        blobs.append((la, lo, rd, rd))
    for la, lo, a_lat, a_lon in blobs:
        dlat = (lat - la) / a_lat
        dlon = (((lon - lo + 180.0) % 360.0) - 180.0) * np.cos(np.radians(la)) / max(a_lon * math.cos(math.radians(la)), 1e-3)
        d2 = dlat * dlat + dlon * dlon
        dark = np.maximum(dark, np.clip(1.6 - d2, 0, 1).astype(np.float32))
    return A - 0.45 * dark


def _view_basis(l, b):
    lr, br = math.radians(l), math.radians(b)
    e = np.array([math.cos(br) * math.cos(lr), math.cos(br) * math.sin(lr), math.sin(br)])
    rgt = np.array([-math.sin(lr), math.cos(lr), 0.0])
    up = np.cross(e, rgt)
    return e, rgt, up


def _project(X, Y, l, b):
    """Képernyő-koordináták (X jobbra, Y fel, holdsugár egységben) -> szél., hossz. és egységvektor."""
    e, rgt, up = _view_basis(l, b)
    Z = np.sqrt(np.clip(1 - X * X - Y * Y, 0, None))
    p = X[..., None] * rgt + Y[..., None] * up + Z[..., None] * e
    lat = np.degrees(np.arcsin(np.clip(p[..., 2], -1, 1)))
    lon = np.degrees(np.arctan2(p[..., 1], p[..., 0]))
    return lat, lon, p


def _model(X0, Y0, theta, mirror, eph, albedo_cache=None):
    c, s = math.cos(math.radians(theta)), math.sin(math.radians(theta))
    Xm = -X0 if mirror else X0
    X = c * Xm - s * Y0
    Y = s * Xm + c * Y0
    lat, lon, p = _project(X, Y, eph["l"], eph["b"])
    sv = _vec(eph["b0"], eph["l0"])
    e, _, _ = _view_basis(eph["l"], eph["b"])
    mu0 = p @ sv
    mu = np.clip(p @ e, 1e-3, None)
    shade = np.where(mu0 > 0, mu0 / (mu0 + mu), 0.0)
    return _albedo(lat, lon) * shade


def orient(L, cx, cy, R, eph, inside=0.96, target_R=110, sun_search=False):
    """Elforgatás (fok) és tükrözés keresése: a modell és a kép korrelációja maximális.
    Visszaad: dict(theta, mirror, corr, margin, ok)."""
    sc = min(1.0, target_R / R)
    Ls = cv2.resize(L.astype(np.float32), None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    Ls = cv2.GaussianBlur(Ls, (0, 0), max(1.0, 0.012 * target_R))
    h, w = Ls.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    X0 = (xx - cx * sc) / (R * sc)
    Y0 = -(yy - cy * sc) / (R * sc)
    sel = X0 * X0 + Y0 * Y0 < inside * inside
    if sel.sum() < 2000:
        return dict(ok=False, msg="a korong túl kicsi vagy kívül esik a képen")
    X0, Y0, img = X0[sel], Y0[sel], Ls[sel]
    img = (img - img.mean()) / (img.std() + 1e-9)

    e_v, _, _ = _view_basis(eph["l"], eph["b"])
    cache = {}

    def geo(th, mi):
        k = (round(th, 3), mi)
        if k not in cache:
            c, s_ = math.cos(math.radians(th)), math.sin(math.radians(th))
            Xm = -X0 if mi else X0
            lat, lon, p = _project(c * Xm - s_ * Y0, s_ * Xm + c * Y0, eph["l"], eph["b"])
            cache[k] = (_albedo(lat, lon), p, np.clip(p @ e_v, 1e-3, None))
        return cache[k]

    def score(th, mi, l0=None):
        A, p, mu = geo(th, mi)
        sv = _vec(eph["b0"], eph["l0"] if l0 is None else l0)
        mu0 = p @ sv
        m = A * np.where(mu0 > 0, mu0 / (mu0 + mu), 0.0)
        m = (m - m.mean()) / (m.std() + 1e-9)
        return float((m * img).mean())

    if sun_search:
        # időpont nélkül: a Nap-alatti hosszúságot is keressük (libráció 0); az albedó-geometria
        # elforgatásonként egyszer számolódik, a Nap-irány változtatása olcsó
        grid = [(score(th, mi, float(l0)), l0) for mi in (False, True) for th in range(0, 360, 8)
                for l0 in range(-170, 181, 15)]
        l0b = max(grid)[1]
        fine = [(score(th, mi, float(l0)), l0) for mi in (False, True) for th in range(0, 360, 8)
                for l0 in range(l0b - 12, l0b + 13, 3)]
        eph.update(l0=float(max(fine)[1]))
    res = []
    for mi in (False, True):
        for th in range(0, 360, 4):
            res.append((score(th, mi), th, mi))
    res.sort(reverse=True)
    best, th0, mi0 = res[0]
    # finomítás
    for step in (1.0, 0.25):
        cand = [(score(th0 + k * step, mi0), th0 + k * step) for k in range(-4, 5)]
        best, th0 = max(cand)
    # második legjobb, a legjobbtól >25°-ra (vagy a tükrözött változat)
    alt = max((r for r in res[1:] if r[2] != mi0 or abs(((r[1] - th0 + 180) % 360) - 180) > 25),
              default=(0.0, 0, False))
    margin = best - alt[0]
    ok = best > 0.35 and margin > 0.05
    return dict(theta=round(th0 % 360.0, 2), mirror=bool(mi0), corr=round(best, 3), margin=round(margin, 3),
                alt=dict(theta=float(alt[1]), mirror=bool(alt[2]), corr=round(alt[0], 3)),
                ok=bool(ok), msg="" if ok else "bizonytalan tájolás (gyenge vagy kétértelmű illeszkedés)")


def locate(features, cx, cy, R, eph, theta, mirror):
    """Alakzatok képpozíciója; csak a látható (Föld felé néző) oldal. Visszaad: lista dict-ekkel."""
    e, rgt, up = _view_basis(eph["l"], eph["b"])
    sv = _vec(eph["b0"], eph["l0"])
    c, s = math.cos(math.radians(theta)), math.sin(math.radians(theta))
    out = []
    for name, la, lo, dkm, kind in features:
        p = _vec(la, lo)
        mu = float(p @ e)
        if mu < 0.12:
            continue
        X, Y = float(p @ rgt), float(p @ up)
        # inverz forgatás, majd tükrözés vissza
        Xm = c * X + s * Y
        Y0 = -s * X + c * Y
        X0 = -Xm if mirror else Xm
        out.append(dict(name=name, kind=kind, x=cx + X0 * R, y=cy - Y0 * R, mu=mu, mu0=float(p @ sv),
                        size_px=dkm / (2 * R_MOON_KM) * R * 2, diam_km=dkm))
    return out


def draw_labels(img, items, cx, cy, R, scale=None):
    """Feliratok rajzolása a kép másolatára (8 bites BGR). Nagyobb alakzat előnyt kap; átfedés nincs."""
    out = img.copy()
    H, W = out.shape[:2]
    fs = scale or float(np.clip(R / 700.0, 0.45, 1.6))
    th = max(1, int(round(fs * 1.6)))
    boxes = []
    items = sorted(items, key=lambda d: (d["kind"] != "M", d["name"] not in PRIORITY, -d["diam_km"]))
    drawn = []
    for it in items:
        if it["mu0"] < -0.02:          # árnyékban (a terminátoron túl)
            continue
        if it["kind"] == "C" and it["size_px"] * it["mu"] < 14:
            continue
        x, y = int(round(it["x"])), int(round(it["y"]))
        if not (0 <= x < W and 0 <= y < H):
            continue
        txt = it["name"]
        f = fs * (1.15 if it["kind"] == "M" else 0.85)
        (tw, tht), base = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, f, th)
        if it["kind"] == "M":
            tx, ty = x - tw // 2, y + tht // 2
        else:
            rad = max(4, int(0.5 * it["size_px"] * max(it["mu"], 0.3)))
            tx, ty = x + rad + 4, y + tht // 2
        box = (tx - 3, ty - tht - 3, tx + tw + 3, ty + base + 3)
        if box[0] < 0 or box[1] < 0 or box[2] >= W or box[3] >= H:
            continue
        if any(not (box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3]) for b in boxes):
            continue
        boxes.append(box)
        col = (120, 200, 255) if it["kind"] == "M" else (90, 255, 255)
        if it["kind"] == "C":
            cv2.circle(out, (x, y), rad, (0, 0, 0), th + 2, cv2.LINE_AA)
            cv2.circle(out, (x, y), rad, col, th, cv2.LINE_AA)
        cv2.putText(out, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, f, (0, 0, 0), th + 3, cv2.LINE_AA)
        cv2.putText(out, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, f, col, th, cv2.LINE_AA)
        drawn.append(dict(name=it["name"], x=round(it["x"], 1), y=round(it["y"], 1)))
    return out, drawn


# --------------------------------------------------------------------------- helyi finomítás -----
def _img_dir(vec3, eph, theta, mirror):
    """Egy holdtest-irányvektor képernyő-vetülete képkoordinátában (x jobbra, y le), egységnyi R-rel."""
    e, rgt, up = _view_basis(eph["l"], eph["b"])
    c, s = math.cos(math.radians(theta)), math.sin(math.radians(theta))
    X, Y = float(vec3 @ rgt), float(vec3 @ up)
    Xm = c * X + s * Y
    Y0 = -s * X + c * Y
    X0 = -Xm if mirror else Xm
    return np.array([X0, -Y0])


def crater_template(la, lo, dkm, R, eph, theta, mirror, pad=1.7):
    """Kráter modellképe a képen: tál + perem magasságtér, Lambert-árnyalás a valódi Nap-iránnyal,
    a perem felé rövidülve. Visszaad: (sablon, középpont-eltolás) vagy None."""
    p = _vec(la, lo)
    lat, lon = math.radians(la), math.radians(lo)
    et = np.array([-math.sin(lon), math.cos(lon), 0.0])
    nt = np.array([-math.sin(lat) * math.cos(lon), -math.sin(lat) * math.sin(lon), math.cos(lat)])
    rk = dkm / 2.0 / R_MOON_KM
    J = np.stack([_img_dir(et, eph, theta, mirror), _img_dir(nt, eph, theta, mirror)], 1) * rk * R
    if abs(np.linalg.det(J)) < 4.0:
        return None
    half = int(math.ceil(pad * max(np.abs(J).sum(1))))
    if half < 6 or half > 400:
        return None
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1].astype(np.float64)
    uv = np.linalg.solve(J, np.stack([xx.ravel(), yy.ravel()]))
    u, v = uv[0].reshape(xx.shape), uv[1].reshape(xx.shape)
    rho2 = u * u + v * v
    rho = np.sqrt(rho2)
    depth, rim = 0.35, 0.12
    # magasság (kráter-sugár egységben) és gradiense
    hb = np.where(rho < 1, depth * (rho2 - 1), 0.0)
    gb = np.where(rho < 1, 2 * depth, 0.0)                      # dh/drho / rho
    hr = rim * np.exp(-((rho - 1) / 0.22) ** 2)
    gr = rim * np.exp(-((rho - 1) / 0.22) ** 2) * (-2 * (rho - 1) / 0.22 ** 2) / np.maximum(rho, 1e-6)
    gx, gy = (gb + gr) * u, (gb + gr) * v
    sv = _vec(eph["b0"], eph["l0"])
    N = p[None, None, :] - gx[..., None] * et - gy[..., None] * nt
    N /= np.linalg.norm(N, axis=2, keepdims=True)
    sh = np.clip(N @ sv, 0, None).astype(np.float32)
    # egyszerű vetett árnyék a Nappal szemközti belső falon: alacsony napnál erősebb
    return sh, half


def refine(L, items, cx, cy, R, eph, theta, mirror, search=0.10, min_ncc=0.35, min_inl=5):
    """A nagy kráterek helyi megkeresése sablonillesztéssel, majd RANSAC affin transzformáció a jósolt
    -> talált helyek között (a ferde telefon perspektíváját és a peremkör hibáját is kezeli).
    Visszaad: (2x3 mátrix vagy None, info)."""
    Lf = L.astype(np.float32)
    H, W = Lf.shape
    src, dst, names = [], [], []
    sr = int(search * R)
    for it in items:
        if it["kind"] != "C" or it["mu"] < 0.35 or it["mu0"] < 0.03:
            continue
        if it["size_px"] * it["mu"] < 18:
            continue
        name = it["name"]
        la, lo, dkm = next((f[1], f[2], f[3]) for f in FEATURES if f[0] == name)
        t = crater_template(la, lo, dkm, R, eph, theta, mirror)
        if t is None:
            continue
        tpl, half = t
        if tpl.std() < 1e-3:
            continue
        x, y = int(round(it["x"])), int(round(it["y"]))
        x0, y0 = x - half - sr, y - half - sr
        x1, y1 = x + half + sr + 1, y + half + sr + 1
        if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
            continue
        win = Lf[y0:y1, x0:x1]
        sig = max(1.0, 0.04 * half)
        res = cv2.matchTemplate(cv2.GaussianBlur(win, (0, 0), sig), cv2.GaussianBlur(tpl, (0, 0), sig),
                                cv2.TM_CCOEFF_NORMED)
        _, mx, _, ml = cv2.minMaxLoc(res)
        if mx < min_ncc:
            continue
        src.append([it["x"], it["y"]])
        dst.append([x0 + ml[0] + half, y0 + ml[1] + half])
        names.append((name, round(float(mx), 2)))
    info = dict(candidates=len(src))
    if len(src) < min_inl:
        info["msg"] = f"kevés illeszkedő kráter ({len(src)})"
        return None, info
    A, inl = cv2.estimateAffine2D(np.float32(src), np.float32(dst), method=cv2.RANSAC,
                                  ransacReprojThreshold=max(3.0, 0.012 * R), maxIters=5000, confidence=0.999)
    if A is None or inl is None or int(inl.sum()) < min_inl:
        info["msg"] = "nincs konzisztens transzformáció"
        return None, info
    inl = inl.ravel().astype(bool)
    # ésszerűségi korlát: kis torzítás és elmozdulás
    sv_ = np.linalg.svd(A[:, :2], compute_uv=False)
    shift = np.linalg.norm(A @ np.array([cx, cy, 1.0]) - np.array([cx, cy]))
    if sv_.max() > 1.15 or sv_.min() < 0.87 or shift > 0.2 * R:
        info["msg"] = "a transzformáció túl nagy, elvetve"
        return None, info
    d = np.float32(dst)[inl] - (np.float32(src)[inl] @ A[:, :2].T + A[:, 2])
    info.update(inliers=int(inl.sum()), rms_px=round(float(np.sqrt((d ** 2).sum(1).mean())), 1),
                scale=[round(float(x), 4) for x in sv_], shift_px=round(float(shift), 1),
                matched=[n for n, k in zip(names, inl) if k])
    return A, info


def render_model(shape, cx, cy, R, eph, theta, mirror):
    """Teljes modellkép a kép méretében: tenger-albedó x megvilágítás, a táblázat krátereinek
    árnyalt domborzatával (a sík felszínhez viszonyított relatív fényesség)."""
    H, W = shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    X0 = (xx - cx) / R
    Y0 = -(yy - cy) / R
    inside = X0 * X0 + Y0 * Y0 < 0.995
    m = np.zeros((H, W), np.float32)
    m[inside] = _model(X0[inside], Y0[inside], theta, mirror, eph)
    sv = _vec(eph["b0"], eph["l0"])
    for it in locate([f for f in FEATURES if f[4] == "C"], cx, cy, R, eph, theta, mirror):
        if it["mu0"] < 0.02:
            continue
        la, lo, dkm = next((f[1], f[2], f[3]) for f in FEATURES if f[0] == it["name"])
        t = crater_template(la, lo, dkm, R, eph, theta, mirror)
        if t is None:
            continue
        tpl, half = t
        flat = max(float(_vec(la, lo) @ sv), 1e-3)
        rel = tpl / flat                                    # 1 = sík felszín
        x, y = int(round(it["x"])), int(round(it["y"]))
        y0, y1, x0, x1 = y - half, y + half + 1, x - half, x + half + 1
        a0, b0 = max(0, -y0), max(0, -x0)
        y0c, x0c, y1c, x1c = max(0, y0), max(0, x0), min(H, y1), min(W, x1)
        if y1c <= y0c or x1c <= x0c:
            continue
        sub = rel[a0:a0 + (y1c - y0c), b0:b0 + (x1c - x0c)]
        m[y0c:y1c, x0c:x1c] *= sub
    return m


def refine_ecc(L, cx, cy, R, eph, theta, mirror, target_R=420, hp=0.06):
    """A modellkép perspektív (homográfia) illesztése a képhez ECC-vel (korreláció-alapú: a fényesség
    és a kontraszt mindegy). A ferde telefon miatt a stack a referencia-kocka perspektívájában van, a
    korong nem pontos kör: a homográfia ezt és a peremkör hibáját is kezeli (h001: ~75 px -> ~10 px).
    Visszaad: (3x3 mátrix a jósolt -> valódi képkoordinátára, info) vagy (None, info)."""
    sc = min(1.0, target_R / R)
    Ls = cv2.resize(L.astype(np.float32), None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    mod = render_model(Ls.shape, cx * sc, cy * sc, R * sc, eph, theta, mirror)
    lit = cv2.erode((mod > 0.02).astype(np.uint8), np.ones((5, 5), np.uint8))

    def band(a):
        a = cv2.GaussianBlur(a, (0, 0), 1.2)
        return a - cv2.GaussianBlur(a, (0, 0), hp * target_R * min(1.0, R * sc / target_R))

    info = {}
    w = np.eye(3, dtype=np.float32)
    try:
        cc, w = cv2.findTransformECC(band(mod), band(Ls), w, cv2.MOTION_HOMOGRAPHY,
                                     (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-6), lit, 5)
    except cv2.error as ex:
        info["msg"] = "ECC nem konvergált"
        return None, info
    S = np.diag([sc, sc, 1.0])
    Hm = np.linalg.inv(S) @ w.astype(np.float64) @ S
    Hm /= Hm[2, 2]
    # ésszerűség: a korong pontjainak elmozdulása és a helyi lépték
    ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    P = np.stack([cx + 0.8 * R * np.cos(ang), cy + 0.8 * R * np.sin(ang), np.ones_like(ang)])
    Q = Hm @ P
    Q = Q[:2] / Q[2]
    dmax = float(np.abs(Q - P[:2]).max())
    pc = np.array([cx, cy, 1.0])
    wc = float(Hm[2] @ pc)
    qc = (Hm[:2] @ pc) / wc
    J = (Hm[:2, :2] - np.outer(qc, Hm[2, :2])) / wc         # helyi lépték a korong közepén
    sv_ = np.linalg.svd(J, compute_uv=False)
    info.update(ecc=round(float(cc), 3), max_shift_px=round(dmax, 1), scale=[round(float(x), 4) for x in sv_])
    if dmax > 0.2 * R or cc < 0.2 or sv_.max() > 1.15 or sv_.min() < 0.87:
        info["msg"] = "az illesztés ésszerűtlen vagy gyenge, elvetve"
        return None, info
    return Hm, info


# ------------------------------------------------- fizikai finomítás (libráció + lencsetorzítás) ---
def _limb_points(L, cx, cy, R, step=2.0, tol=0.03):
    """A megvilágított perem élpontjai (sugárirányban a legmeredekebb hely), robusztusan szűrve."""
    a = np.radians(np.arange(0, 360, step))
    r = np.arange((1 - 2 * tol) * R, (1 + 2 * tol) * R, 0.5)
    xs = (cx + r[None] * np.cos(a[:, None])).astype(np.float32)
    ys = (cy + r[None] * np.sin(a[:, None])).astype(np.float32)
    sm = cv2.GaussianBlur(L.astype(np.float32), (0, 0), max(1.0, 0.002 * R))
    v = cv2.remap(sm, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=-1)
    g = -np.gradient(v, axis=1)
    g[cv2.dilate((v < 0).astype(np.uint8), np.ones((1, 9), np.uint8)) > 0] = 0
    i = g.argmax(1)
    k = np.arange(len(a))
    gm = g[k, i]
    ok = (gm > 0.35 * np.percentile(gm, 85)) & (i > 4) & (i < len(r) - 5) & (np.abs(r[i] / R - 1) < tol)
    # a szomszédokhoz képest kiugró sugár (hegy, terminátor) kimarad
    med = np.array([np.median(r[i][np.arange(j - 3, j + 4) % len(a)]) for j in k])
    ok &= np.abs(r[i] - med) < 0.004 * R
    return np.stack([xs[k, i], ys[k, i]], 1)[ok].astype(np.float64)


_PHYS_X = np.array([1.0, 1.0, 1.0, 0.01, 0.01, 0.01, 0.03, 0.2, 0.2])      # paraméter-léptékek


def phys_map(p, V, c0, S):
    """Holdtest-egységvektorok -> kép. p: l, b, theta, (cx, cy, R)/S a torzítatlan síkon, k1, a torzítás
    középpontja (dx, dy)/S a kép közepéhez (c0) képest. Radiális modell: w -> w (1 + k1 |w|^2)."""
    _, rgt, up = _view_basis(p[0], p[1])
    c, s = math.cos(math.radians(p[2])), math.sin(math.radians(p[2]))
    x, y = V @ rgt, V @ up
    u = np.stack([p[3] + (c * x + s * y) * p[5], p[4] - (-s * x + c * y) * p[5]], 1)
    return _phys_dist(p, u) * S + c0


def _phys_dist(p, u):
    w = u - p[7:9]
    return p[7:9] + w * (1 + p[6] * (w * w).sum(1)[:, None])


def _phys_limb_res(p, lp):
    """A mért perempontok előjeles távolsága a modell peremétől (S egységben)."""
    q = lp.copy()
    for _ in range(8):                                                       # a torzítás inverze
        w = q - p[7:9]
        q = p[7:9] + (lp - p[7:9]) / (1 + p[6] * (w * w).sum(1)[:, None])
    d = q - p[3:5]
    r = np.hypot(d[:, 0], d[:, 1])
    w2 = ((q - p[7:9]) ** 2).sum(1)
    return (r - p[5]) * (1 + 2 * p[6] * w2)


def refine_physical(L, cx, cy, R, eph, theta, mirror, target_R=500, search=0.12, lib_tol=0.8):
    """Fizikai modell illesztése: libráció (az efemeriszhez kötve, a helyi parallaxis ~1°), elforgatás,
    korong és radiális lencsetorzítás (szabad középponttal). Adat: a megvilágított perem pontjai és a
    katalógus-kráterek NCC-térképei EGYÜTT (nem egyenkénti csúcsok: a hamis egyezés nem dönt).
    Visszaad: (függvény: [(lat, lon)] -> Nx2 képpont, vagy None, info)."""
    sc = min(1.0, target_R / R)
    Ls = cv2.resize(L.astype(np.float32), None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    if mirror:                                                               # tükörkép: a modell sima képet lát
        Ls = Ls[:, ::-1].copy()
    H, W = Ls.shape
    x0 = (W - 1 - cx * sc) if mirror else cx * sc
    y0, S = cy * sc, R * sc
    c0 = np.array([(W - 1) / 2.0, (H - 1) / 2.0])
    lp = _limb_points(Ls, x0, y0, S)
    info = dict(limb_points=len(lp))
    if len(lp) < 25:
        info["msg"] = "kevés perempont"
        return None, info
    lp = (lp - c0) / S
    # NCC-térképek
    cat = {f[0]: f for f in FEATURES}
    V, maps, org, names, wt = [], [], [], [], []
    floor = 0.02 * float(np.percentile(Ls, 99))

    def detail(a, half):
        """Log-fényesség sávszűrve: a kráter-árnyalás arányként jelenik meg, a fényesség-lejtés kiesik."""
        a = np.log(np.maximum(cv2.GaussianBlur(a.astype(np.float32), (0, 0), 1.0), floor))
        return a - cv2.GaussianBlur(a, (0, 0), 0.6 * half)

    sr = int(search * S)
    for it in locate([f for f in FEATURES if f[4] == "C"], x0, y0, S, eph, theta, False):
        if it["mu"] < 0.3 or it["mu0"] < 0.03 or it["size_px"] * it["mu"] < 7:
            continue
        _, la, lo, dkm, _ = cat[it["name"]]
        t = crater_template(la, lo, dkm, S, eph, theta, False)
        if t is None or t[0].std() < 1e-3:
            continue
        tpl, half = t
        x, y = int(round(it["x"])), int(round(it["y"]))
        pad = half + sr
        win = cv2.copyMakeBorder(Ls, pad, pad, pad, pad, cv2.BORDER_REPLICATE)[y:y + 2 * pad + 1, x:x + 2 * pad + 1]
        if win.shape != (2 * pad + 1, 2 * pad + 1):
            continue
        m = cv2.matchTemplate(detail(win, half), detail(tpl, half), cv2.TM_CCOEFF_NORMED)
        V.append(_vec(la, lo))
        maps.append(np.nan_to_num(m).astype(np.float32))
        wt.append(1.05 - min(1.0, it["mu0"]))                                # alacsony nap: erős domborzat
        org.append((x - sr, y - sr))
        names.append(it["name"])
    info["craters"] = len(V)
    if len(V) < 8:
        info["msg"] = "kevés mérhető kráter"
        return None, info
    V, org, wt = np.array(V), np.array(org, float), np.array(wt)
    n = len(V)
    wt = wt / wt.mean()

    # kráterenként a legjobb néhány csúcs, a saját térkép zajához mért erősséggel (z): a kis sablonok
    # véletlenül is adnak magas NCC-t, az abszolút érték félrevezet
    K = 6
    pk, pz = np.zeros((n, K, 2)), np.zeros((n, K))
    for i, m in enumerate(maps):
        q = cv2.GaussianBlur(m, (0, 0), 1.0)
        z = (q - q.mean()) / (q.std() + 1e-9)
        for k in range(K):
            _, mx, _, ml = cv2.minMaxLoc(z)
            pk[i, k], pz[i, k] = np.array(ml) + org[i], max(0.0, mx - 2.0)
            cv2.circle(z, ml, max(3, int(0.012 * S)), -9.0, -1)

    def sample(sig, P):
        """Szavazat kráterenként: a jóslathoz közeli legerősebb csúcs, sig (px) tűréssel."""
        d2 = ((pk - P[:, None]) ** 2).sum(2)
        return (pz * np.exp(-0.5 * d2 / sig ** 2)).max(1)

    p0 = np.array([eph["l"], eph["b"], theta, (x0 - c0[0]) / S, (y0 - c0[1]) / S, 1.0, 0.0, 0.0, 0.0])

    def prior(p):
        return np.array([(p[0] - p0[0]) / lib_tol, (p[1] - p0[1]) / lib_tol, p[6] / 0.08, p[7] / 0.3, p[8] / 0.3])

    def rigid(p):
        """cx, cy, R a peremre illesztve, a többi paraméter rögzített."""
        p = p.copy()
        for _ in range(6):
            r = _phys_limb_res(p, lp)
            J = np.stack([(_phys_limb_res(p + h * np.eye(9)[k], lp) - r) / h for k in (3, 4, 5) for h in (1e-4,)], 1)
            w = 1 / np.maximum(1, np.abs(r) / 0.004)
            p[3:6] -= np.linalg.lstsq(J * w[:, None], r * w, rcond=None)[0]
        return p

    def total(p, ms):
        lr = np.abs(_phys_limb_res(p, lp)) / 0.003
        hub = np.where(lr < 1, 0.5 * lr * lr, lr - 0.5).mean()
        return float((wt * sample(ms, phys_map(p, V, c0, S))).sum() - 0.05 * n * hub - 0.25 * (prior(p) ** 2).sum())

    # durva keresés: elforgatás x k1 x középpont, a perem mindig illesztve
    ms = 0.020 * S
    cand = []
    for k1 in (-0.04, 0.0, 0.04, 0.08, 0.12):
        cs = (0.0,) if k1 == 0 else (-0.4, -0.2, 0.0, 0.2, 0.4)
        for dx in cs:
            for dy in cs:
                pr = rigid(np.r_[p0[:6], k1, dx, dy])
                for dt in np.arange(-6, 6.1, 0.75):
                    p = pr.copy()
                    p[2] += dt
                    cand.append((total(p, ms), len(cand), p))
    cand.sort(reverse=True)

    def climb(p, ms, step, iters):
        """Mintakereső hegymászás tanult irányokkal (Powell-szerű), deriválás nélkül."""
        best = total(p, ms)
        st = step * _PHYS_X
        dirs = [np.eye(9)[k] * st for k in range(9)]
        for _ in range(iters):
            pb, b0 = p.copy(), best
            for d in dirs:
                for sg in (1, -1):
                    t = 1.0
                    while t < 9:
                        v = total(p + sg * t * d, ms)
                        if v <= best:
                            break
                        p, best = p + sg * t * d, v
                        t *= 2
            mv = p - pb
            if best - b0 < 1e-3:
                dirs = [0.5 * d for d in dirs]
                if np.abs(dirs[0][0]) < 0.02 * step:
                    break
            elif np.abs(mv).max() > 0:
                dirs = dirs[:9] + [mv]
        return p, best

    tops = []
    for _, _, p in cand[:200]:                                                # eltérő kiindulók
        if all(np.abs((p - q) / _PHYS_X)[[2, 6, 7, 8]].max() > 0.9 for q in tops):
            tops.append(p)
        if len(tops) == 4:
            break
    ms2 = 0.010 * S
    runs = [climb(climb(p, ms, 0.7, 20)[0], ms2, 0.4, 25) for p in tops]
    p = max(runs, key=lambda t: t[1])[0]
    ms3 = 0.005 * S
    p, _ = climb(p, ms3, 0.25, 40)
    P = phys_map(p, V, c0, S)
    # ellenőrzés: a helyi csúcsok mekkora hányada esik a jóslat 0,012 R-es körébe, és véletlenül hány esne
    rad = 0.012 * S
    dev = np.hypot(*(pk[:, 0] - P).T)                                        # csak a legerősebb csúcs számít
    inl = dev < rad
    hit = int(inl.sum())
    chance = n * math.pi * rad ** 2 / (2 * sr + 1) ** 2                       # véletlen találatok várható száma
    lr = _phys_limb_res(p, lp)
    info.update(inliers=hit, chance=round(chance, 2), matched=[nm for nm, k in zip(names, inl) if k],
                inlier_rms_px=round(float(np.sqrt((dev[inl] ** 2).mean())) / sc, 1) if hit else None,
                limb_rms_px=round(float(np.sqrt(np.mean(np.minimum(np.abs(lr), 0.01) ** 2))) * S / sc, 1),
                k1=round(float(p[6]), 4), k1_center=[round(float(v), 3) for v in p[7:9]],
                libration=[round(float(p[0]), 2), round(float(p[1]), 2)], theta=round(float(p[2]), 2),
                score=round(total(p, ms3), 2))
    # a véletlen találatok várható száma ~0,1-0,4: 5-6 egyezés már nem lehet véletlen
    if hit < 4.5 + 3 * chance or abs(p[6]) > 0.2 or max(abs(p[0] - p0[0]), abs(p[1] - p0[1])) > 3 * lib_tol:
        info["msg"] = "nincs elég egyező kráter, elvetve"
        return None, info

    def apply(latlon):
        q = phys_map(p, np.array([_vec(a, o) for a, o in latlon]), c0, S)
        if mirror:
            q[:, 0] = W - 1 - q[:, 0]
        return (q + 0.5) / sc - 0.5
    return apply, info


def label_image(img_bgr01, mask, when, lum=None):
    """Teljes folyamat egy kész (0..1 float) képen. Visszaad: (8 bites feliratozott kép vagy None, info)."""
    from .sharpen import _limb_geom
    L = lum if lum is not None else (img_bgr01.mean(axis=2) if img_bgr01.ndim == 3 else img_bgr01)
    g = _limb_geom(L, mask)
    if g is None:
        return None, dict(ok=False, msg="a perem nem mérhető")
    cx, cy, R = g[0], g[1], g[2]
    # közeli (ránagyított) felvétel: ha a korong nagy része a képen kívül esik, a tájolás nem
    # határozható meg megbízhatóan - inkább nincs felirat, mint téves
    Hh, Ww = L.shape
    yy, xx = np.mgrid[0:64, 0:64]
    px = cx + R * ((xx + 0.5) / 32.0 - 1.0)
    py = cy + R * ((yy + 0.5) / 32.0 - 1.0)
    indisc = ((xx + 0.5) / 32.0 - 1.0) ** 2 + ((yy + 0.5) / 32.0 - 1.0) ** 2 < 1
    frac = float((indisc & (px >= 0) & (px < Ww) & (py >= 0) & (py < Hh)).sum() / indisc.sum())
    if frac < 0.6:
        return None, dict(ok=False, visible_fraction=round(frac, 2),
                          msg=f"közeli felvétel: a korongnak csak {frac:.0%}-a látszik, a tájolás nem megbízható")
    if when is None:
        # időpont nélkül: libráció 0, a Nap iránya a képből (pontatlanabb, a finomítás javít rajta)
        eph = dict(l=0.0, b=0.0, l0=0.0, b0=0.0, phase_angle=float("nan"), illuminated=float("nan"))
        o = orient(L, cx, cy, R, eph, sun_search=True)
        o["msg"] = ((o.get("msg") or "") + " (időpont nélkül: libráció 0, Nap-irány a képből; "
                    "a feliratok pontatlanabbak, kb. 0,05 R)").strip()
    else:
        eph = ephemeris(when)
        o = orient(L, cx, cy, R, eph)
    lib_tol = 0.8 if when else 4.0
    phys = None
    if not o["ok"] and o.get("alt") and o["corr"] > 0.35:
        # két, közel egyforma tájolás: a kráterek döntenek. Csak akkor fogadjuk el, ha pontosan az egyik
        # igazolható, vagy az egyik legalább kétszer annyi krátert talál el
        c2 = []
        for h in (o, o["alt"]):
            best = (0, None, {}, h)
            for dt in (0.0, -10.0, 10.0):                    # fényudvar/beégés 10-15°-ot is elvihet
                h1 = dict(h, theta=(h["theta"] + dt) % 360.0)
                fm, ri = refine_physical(L, cx, cy, R, eph, h1["theta"], h1["mirror"], lib_tol=lib_tol)
                if fm and ri["inliers"] > best[0]:
                    best = (ri["inliers"], fm, ri, h1)
                if best[0] >= 10:
                    break
            c2.append(best)
        c2.sort(key=lambda t: -t[0])
        if c2[0][0] >= 2 * max(1, c2[1][0]):
            phys = c2[0][1:3]
            o = dict(o, theta=c2[0][3]["theta"], mirror=c2[0][3]["mirror"], ok=True,
                     msg="kétértelmű tájolás, a kráterek döntöttek (%d : %d)" % (c2[0][0], c2[1][0]))
    info = dict(time_utc=when.strftime("%Y-%m-%d %H:%M:%S") if when else None, libration_l=round(eph["l"], 2),
                libration_b=round(eph["b"], 2), sun_l0=round(eph["l0"], 2), sun_b0=round(eph["b0"], 2),
                illuminated=round(eph["illuminated"], 3), limb=dict(cx=round(cx, 1), cy=round(cy, 1), R=round(R, 1)),
                **o)
    if not o["ok"]:
        return None, info
    base = np.clip(img_bgr01 * 255.0 + 0.5, 0, 255).astype(np.uint8)
    if base.ndim == 2:
        base = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
    items = locate(FEATURES, cx, cy, R, eph, o["theta"], o["mirror"])
    # elsőként a fizikai modell (perem + kráterek + lencsetorzítás); ha nem igazolható, a homográfia
    fmap, rinfo = phys or refine_physical(L, cx, cy, R, eph, o["theta"], o["mirror"], lib_tol=lib_tol)
    info["refine"] = dict(method="fizikai", **rinfo)
    A = None
    if fmap is not None:
        cat = {f[0]: f for f in FEATURES}
        for it, q in zip(items, fmap([cat[it["name"]][1:3] for it in items])):
            it["x"], it["y"] = float(q[0]), float(q[1])
    elif o["corr"] < 0.5:
        # gyenge tájolás ÉS a kráterek sem igazolják: téves nevek helyett inkább semmi
        info.update(ok=False, msg="gyenge tájolás, amelyet a kráterek nem igazolnak")
        return None, info
    else:
        A, einfo = refine_ecc(L, cx, cy, R, eph, o["theta"], o["mirror"])
        info["refine"] = dict(method="homografia" if A is not None else "nincs", fizikai=rinfo, **einfo)
    if A is not None:
        for it in items:
            q = A @ np.array([it["x"], it["y"], 1.0])
            it["x"], it["y"] = float(q[0] / q[2]), float(q[1] / q[2])
    out, drawn = draw_labels(base, items, cx, cy, R)
    info["labels"] = drawn
    return out, info

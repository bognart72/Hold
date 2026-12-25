"""Alignment pointok (AP): rács, lokális eltolásmérés, simítás, sűrű mezővé alakítás, súlyozás."""
import math
import warnings

import numpy as np
import cv2
from scipy.spatial import cKDTree

_SCALES = (1.0, 2.0, 4.0, 8.0)   # a Field simítási léptékei a finom (alap) σ többszörösei


def make_grid(ref_gray, ref_mask, half_box=32, step=0, min_cover=0.7, struct_rel=0.05, min_bright=0.05,
              fill_gaps=False, gap_floor=0.25, gap_dist=1.4):
    """Lépcsőzetes AP-rács a referencián. Visszaad: (N,2) int tömb (y, x) és a struktúra-értékek.

    fill_gaps: a struktúra-küszöb alatt maradt, de gap_floor*küszöb fölötti helyeket is felveszi, ha
    a közelükben (gap_dist*lépés) nincs AP - így a gyengén strukturált peremnél sem marad lyuk a
    lefedettségben (ott a mező kitöltésre szorulna). A sűrűn lefedett területen nem változtat."""
    H, W = ref_gray.shape
    step = step or int(round(1.5 * half_box))
    b = cv2.GaussianBlur(ref_gray, (0, 0), 1.5)
    gy = np.abs(np.diff(b, axis=0))
    gx = np.abs(np.diff(b, axis=1))
    cand, struct = [], []
    hb = half_box
    for r, y in enumerate(range(hb, H - hb, step)):
        x0 = hb + (step // 2 if r % 2 else 0)
        for x in range(x0, W - hb, step):
            mb = ref_mask[y - hb:y + hb, x - hb:x + hb]
            if mb.mean() < min_cover:
                continue
            box = b[y - hb:y + hb, x - hb:x + hb]
            mu = box.mean()
            if mu < min_bright:
                continue
            sy = gy[y - hb:y + hb - 1, x - hb:x + hb].mean() / mu
            sx = gx[y - hb:y + hb, x - hb:x + hb - 1].mean() / mu
            cand.append((y, x)); struct.append(min(sx, sy))
    cand = np.array(cand, int); struct = np.array(struct)
    if len(cand) == 0:
        raise RuntimeError("Nincs alkalmas alignment point (túl kicsi Hold vagy túl nagy AP-méret)")
    thr = struct_rel * struct.max()
    keep = struct >= thr
    if fill_gaps and keep.any():
        extra = np.nonzero(~keep & (struct >= gap_floor * thr))[0]
        if len(extra):
            extra = extra[np.argsort(-struct[extra])]        # a legerősebb szerkezetű jelölt előre
            have = cand[keep].astype(np.float64)
            dmin = cKDTree(have).query(cand[extra].astype(np.float64))[0]
            far = extra[dmin > gap_dist * step]
            added = []
            for j in far:                                    # mohó, hogy az újak se zsúfolódjanak
                p = cand[j].astype(np.float64)
                if all(np.hypot(*(p - cand[a])) > gap_dist * step for a in added):
                    added.append(j)
            if added:
                keep[np.array(added)] = True
    return cand[keep], struct[keep], step


def measure(warped, valid, ref_blur, aps, half_box, search, min_corr=0.5):
    """Lokális eltolás minden AP-n: a referencia-box keresése a (globálisan illesztett) képkockában.

    warped: a képkocka a referencia-koordinátákban (szürke, ugyanúgy elmosva, mint ref_blur).
    Visszaad: shifts (N,2) [dy,dx] — a ref p pontjának tartalma a warped p+shift helyén van; ok (N,) bool; corr (N,)."""
    N = len(aps)
    shifts = np.zeros((N, 2), np.float32)
    ok = np.zeros(N, bool)
    corr = np.zeros(N, np.float32)
    hb, s = half_box, search
    H, W = warped.shape
    for a, (y, x) in enumerate(aps):
        y0, y1, x0, x1 = y - hb - s, y + hb + s, x - hb - s, x + hb + s
        if y0 < 0 or x0 < 0 or y1 > H or x1 > W:
            continue
        if not valid[y0:y1, x0:x1].all():
            continue
        tpl = ref_blur[y - hb:y + hb, x - hb:x + hb]
        res = cv2.matchTemplate(warped[y0:y1, x0:x1], tpl, cv2.TM_CCOEFF_NORMED)
        _, mx, _, (px, py) = cv2.minMaxLoc(res)
        corr[a] = mx
        if mx < min_corr or px <= 0 or py <= 0 or px >= 2 * s or py >= 2 * s:
            continue
        # szubpixeles parabola-illesztés
        l, c, r = res[py, px - 1], res[py, px], res[py, px + 1]
        dxs = 0.5 * (l - r) / (l - 2 * c + r) if (l - 2 * c + r) < 0 else 0.0
        u, d = res[py - 1, px], res[py + 1, px]
        dys = 0.5 * (u - d) / (u - 2 * c + d) if (u - 2 * c + d) < 0 else 0.0
        shifts[a] = (py - s + dys, px - s + dxs)
        ok[a] = True
    return shifts, ok, corr


def _box_sums(img_int, y0, x0, h, w):
    """Téglalap-összegek integrálképből, vektorosan (y0, x0: tömbök)."""
    return (img_int[y0 + h, x0 + w] - img_int[y0, x0 + w] - img_int[y0 + h, x0] + img_int[y0, x0])


def local_quality_at(gray_frame, pts, half_box, sat_level=None):
    """AP-nkénti élesség az EREDETI (nem interpolált) képkockán: Laplace-var / átlag².
    pts: az AP-k helye a képkockában (N,2) [x, y].
    sat_level esetén a telített pixelek aránya a boxban büntet: q *= (1-frac)²,
    alsó korláttal (0,02), hogy teljesen telített anyagon se nullázódjon minden súly."""
    Hh, Ww = gray_frame.shape
    q = np.zeros(len(pts), np.float32)
    hb = half_box
    # csak az AP-k befoglaló téglalapján szűrünk (a Hold), nem a teljes képkockán
    pad = hb + 8
    X0 = int(max(0, np.floor(pts[:, 0].min()) - pad)); X1 = int(min(Ww, np.ceil(pts[:, 0].max()) + pad))
    Y0 = int(max(0, np.floor(pts[:, 1].min()) - pad)); Y1 = int(min(Hh, np.ceil(pts[:, 1].max()) + pad))
    if X1 <= X0 or Y1 <= Y0:
        return q
    gb = cv2.GaussianBlur(gray_frame[Y0:Y1, X0:X1], (0, 0), 1.5)
    lap = cv2.Laplacian(gb, cv2.CV_32F)
    # integrálképekkel az összes AP-box összege egyszerre (nincs Python-ciklus AP-nként)
    Ig = cv2.integral(gb, sdepth=cv2.CV_64F)
    Il = cv2.integral(lap, sdepth=cv2.CV_64F)
    Il2 = cv2.integral(lap * lap, sdepth=cv2.CV_64F)
    xi = np.round(pts[:, 0]).astype(np.int64) - X0
    yi = np.round(pts[:, 1]).astype(np.int64) - Y0
    T = 2 * hb
    inb = (yi - hb >= 0) & (xi - hb >= 0) & (yi + hb <= Y1 - Y0) & (xi + hb <= X1 - X0)
    a = np.nonzero(inb)[0]
    if len(a) == 0:
        return q
    by, bx = yi[a] - hb, xi[a] - hb
    n = float(T * T)
    mu = _box_sums(Ig, by, bx, T, T) / n
    ml = _box_sums(Il, by, bx, T, T) / n
    var = _box_sums(Il2, by, bx, T, T) / n - ml * ml
    good = mu > 1e-3
    q[a[good]] = (var[good] / (mu[good] ** 2)).astype(np.float32)
    if sat_level is not None:
        Is = cv2.integral((gray_frame[Y0:Y1, X0:X1] >= sat_level).astype(np.float32),
                          sdepth=cv2.CV_64F)
        frac = _box_sums(Is, by, bx, T, T) / n
        # alsó korlát: ha minden box telített, a rangsor megmarad, nem nullázódik minden
        pen = np.maximum((1.0 - frac) ** 2, 0.02)
        q[a] = (q[a] * pen).astype(np.float32)
    return q


class Neighbors:
    def __init__(self, aps, step, radius=2.6):
        tree = cKDTree(aps)
        lists = tree.query_ball_point(aps, r=radius * step)
        K = max(len(l) for l in lists)
        self.idx = np.full((len(aps), K), -1, int)
        for a, l in enumerate(lists):
            l = [j for j in l if j != a]
            self.idx[a, :len(l)] = l


def smooth(shifts, ok, nb: Neighbors, tol=1.5):
    """Kiugró AP-eltolások kiszűrése a szomszédok mediánja alapján (képkockánként).
    A kiugrót a mediánra cseréli és megbízhatatlannak jelöli. Visszaad: (shifts, ok)."""
    shifts = shifts.copy(); ok = ok.copy()
    idx = nb.idx
    has = idx >= 0
    for f in range(shifts.shape[0]):
        s = shifts[f]; o = ok[f]
        vals = np.where((has & o[np.maximum(idx, 0)])[..., None], s[np.maximum(idx, 0)], np.nan)
        cnt = np.sum(~np.isnan(vals[..., 0]), axis=1)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(vals, axis=1)
        enough = cnt >= 3
        dev = np.hypot(*(s - med).T)
        bad = enough & o & (dev > tol)
        s[bad] = med[bad]; o[bad] = False
        # sikertelen mérés helyére is a szomszédok mediánja (a mezőhöz), de megbízhatatlan marad
        fill = enough & ~ok[f]
        s[fill] = med[fill]
        shifts[f] = s; ok[f] = o
    return shifts, ok


def soft_select(q, ok, percent, min_frames):
    """AP-nként a legjobb képkockák lágy (cosinus) kiválasztása. q, ok: (F, N). Visszaad: (F, N) súly."""
    F, N = q.shape
    Wt = np.zeros((F, N), np.float32)
    for a in range(N):
        v = np.nonzero(ok[:, a])[0]
        if len(v) == 0:
            continue
        keep = min(len(v), max(min_frames, int(math.ceil(percent / 100.0 * F))))
        order = v[np.argsort(-q[v, a])]
        ranks = np.arange(len(order))
        w = max(1.0, 0.25 * keep)
        t = np.clip((ranks - (keep - 0.5 - w / 2)) / w, 0, 1)
        Wt[order, a] = 0.5 * (1 + np.cos(np.pi * t))
    return Wt


def soft_select_global(score, percent, min_frames):
    F = len(score)
    keep = min(F, max(min_frames, int(math.ceil(percent / 100.0 * F))))
    order = np.argsort(-score)
    ranks = np.empty(F); ranks[order] = np.arange(F)
    w = max(1.0, 0.25 * keep)
    t = np.clip((ranks - (keep - 0.5 - w / 2)) / w, 0, 1)
    return (0.5 * (1 + np.cos(np.pi * t))).astype(np.float32)


class Field:
    """AP-értékekből sima, sűrű mező normált konvolúcióval (durva rácson), majd felskálázás."""

    def __init__(self, aps, shape, step):
        self.H, self.W = shape
        # Durva rács: lépés/4 (2..8 px). A σ = 0.75·lépés simítású mező lineáris felskálázási hibája
        # ~ A·f²/(8σ²): lépés/4 rácsnál ~0.02 px alatt marad (minőség az első; a 8 px-es felső korlát
        # csak nagy AP-lépésnél lép életbe, ahol a hiba így is elhanyagolható).
        self.f = int(np.clip(step // 4, 2, 8))
        self.hs = math.ceil(self.H / self.f); self.ws = math.ceil(self.W / self.f)
        # bilineáris szétosztás a 4 szomszédos durva cellára (pontos AP-hely, nincs kerekítési hiba)
        fy = (aps[:, 0] - (self.f - 1) / 2) / self.f
        fx = (aps[:, 1] - (self.f - 1) / 2) / self.f
        y0 = np.floor(fy).astype(int); x0 = np.floor(fx).astype(int)
        wy = (fy - y0).astype(np.float32); wx = (fx - x0).astype(np.float32)
        self._iy = [np.clip(y0, 0, self.hs - 1), np.clip(y0 + 1, 0, self.hs - 1)]
        self._ix = [np.clip(x0, 0, self.ws - 1), np.clip(x0 + 1, 0, self.ws - 1)]
        self._wy = [1 - wy, wy]; self._wx = [1 - wx, wx]
        self.yi = np.clip(np.round(fy).astype(int), 0, self.hs - 1)
        self.xi = np.clip(np.round(fx).astype(int), 0, self.ws - 1)
        self.sigma = 0.75 * step / self.f
        # többléptékű simítás: finom (lefedett terület) -> durva (a lefedettség határán túl)
        self.dens = self._blur_all(self._scatter(np.ones(len(aps), np.float32)))
        den = self.dens[0]
        self.den = den
        self.D0 = float(np.median(den[self.yi, self.xi]))
        self.cover = np.clip(den / self.D0, 0, 1)
        # a súlyok AP-alapú -> globális átmenete széles és sima (kb. 3 AP-lépés), nem éles varrat
        t = np.clip(self.dens[2] / (0.6 * self.D0), 0, 1)
        self.cover_w = (t * t * (3 - 2 * t)).astype(np.float32)

    def _scatter(self, vals):
        g = np.zeros((self.hs, self.ws), np.float32)
        for a in range(2):
            for b in range(2):
                np.add.at(g, (self._iy[a], self._ix[b]), vals * self._wy[a] * self._wx[b])
        return g

    def _blur_all(self, g):
        return [cv2.GaussianBlur(g, (0, 0), self.sigma * s) for s in _SCALES]

    def _conv(self, vals):
        return cv2.GaussianBlur(self._scatter(vals), (0, 0), self.sigma)

    def _fill(self, num, den):
        """Normált konvolúció többléptékű kitöltéssel: ahol a finom léptékben kevés az AP, a
        durvább lépték értéke veszi át (sima átmenettel) - a lefedettségen túl a legközelebbi AP-k
        mezője folytatódik, nem halványul nullára."""
        v = num[-1] / np.maximum(den[-1], 1e-9)
        for k in range(len(num) - 2, -1, -1):
            t = np.clip(den[k] / (0.5 * self.D0), 0, 1)
            c = t * t * (3 - 2 * t)
            v = c * (num[k] / np.maximum(den[k], 1e-9)) + (1 - c) * v
        return v

    def up(self, coarse):
        big = cv2.resize(coarse, (self.ws * self.f, self.hs * self.f), interpolation=cv2.INTER_LINEAR)
        return big[:self.H, :self.W]

    def shift(self, vals, valid):
        """Eltolási mező (durva rácson). Kevés AP-nál a durvább léptékű mezőből töltődik ki (a
        legközelebbi AP-k eltolása folytatódik), nem halványul nullára, ami a lefedettség szélén
        elmosódást és varratot adna."""
        w = valid.astype(np.float32)
        num = self._blur_all(self._scatter(vals * w))
        den = self._blur_all(self._scatter(w))
        return self._fill(num, den)

    def weight(self, ap_w, glob_w):
        """Súlytérkép (durva rácson): AP-lefedett helyen az AP-súlyok (a lefedettségen túl a
        környező AP-k súlyának kitöltött folytatása), a lefedettségtől távol a globális súly,
        széles, sima átmenettel."""
        num = self._blur_all(self._scatter(ap_w.astype(np.float32)))
        wap = self._fill(num, self.dens)
        return self.cover_w * wap + (1 - self.cover_w) * glob_w

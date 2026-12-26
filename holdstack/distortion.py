"""Szenzorhoz rögzített geometriai torzítás önkalibrációja.

Modell:
  u = U(x) = x + s * sum_m c_m * phi_m((x - c) / s)      (torzított szenzor-px -> torzítatlan)
  x = D(u) = U^-1(u)                                     (fixpontos iterációval)
A Hold merev test, így két képkocka torzítatlan koordinátái között egy homográfia áll fenn:
  U(x_k) = G_k( U(x_ref) )
A phi_m a 2..deg fokú monomok (a 0. és 1. fokú, valamint a projektív rész a G_k-ba olvad).
A c együtthatókat "variable projection" módszerrel becsüljük: adott c mellett minden képkockára
zárt alakban illesztünk homográfiát, és a maradékot minimalizáljuk (robusztus, Huber).

A megfelelő pontpárok a már megmért AP-eltolásokból jönnek: a ref p pontja a k. képkockában
H_k(p + d_k(p)) helyen látszik. A Hold driftje miatt a pontok a szenzor különböző részein
látszanak, ebből válik becsülhetővé a torzítás.
"""
import numpy as np
import cv2
from scipy import ndimage
from scipy.optimize import least_squares


_CLIP = 1.5   # a normált koordináták korlátja a polinom kiértékelésekor


def _terms(deg):
    return [(i, d - i) for d in range(2, deg + 1) for i in range(d + 1)]


class Distortion:
    def __init__(self, coef, deg, W, H):
        self.coef = np.asarray(coef, np.float64).reshape(2, -1)  # [x-komponens; y-komponens]
        self.deg = deg
        self.W, self.H = W, H
        self.cx, self.cy = W / 2.0, H / 2.0
        self.s = max(W, H) / 2.0
        self.terms = _terms(deg)
        self._dmap = None
        self._w = None          # lecsengetési súlytérkép (set_support); None: nincs lecsengetés
        self._wP = self._wstep = 0
        self.margin = 0.0
        self.support = None

    def __getstate__(self):
        # a nagy, újraszámolható D-táblázat ne utazzon a folyamatok között
        st = self.__dict__.copy()
        st["_dmap"] = None
        return st

    def _delta(self, x, y):
        # A szenzoron kívüli (extrapolált) tartományban a polinom nem mérésen alapul, és a D fixpontos
        # iterációja ott szétfuthatna (túlcsordulás). A normált koordinátákat ezért korlátozzuk: a
        # szenzoron és a dense_D 6%-os peremén belül (|a|,|b| <= ~1,1) semmi sem változik.
        a = np.clip((x - self.cx) / self.s, -_CLIP, _CLIP)
        b = np.clip((y - self.cy) / self.s, -_CLIP, _CLIP)
        dx = np.zeros_like(a); dy = np.zeros_like(a)
        for (i, j), cx_, cy_ in zip(self.terms, self.coef[0], self.coef[1]):
            m = a ** i * b ** j
            dx += cx_ * m; dy += cy_ * m
        k = self.s
        if self._w is not None:
            k = self.s * self._weight(x, y)
        return dx * k, dy * k

    # --- a mért területen kívüli lecsengetés -------------------------------------------------------
    def set_support(self, pts, margin=0.15, step=16):
        """A korrekció csak a mérési pontok konvex burkában teljes; azon kívül a burok szélétől
        számított margin*s távolságon sima (smoothstep) átmenettel nullára cseng le. A burkon belül
        a súly 1, tehát az illesztett modell ott változatlan; kívül a polinom nem mérésen alapul."""
        pts = np.asarray(pts, np.float64).reshape(-1, 2)
        self.margin = float(margin) * self.s
        P = int(np.ceil(self.margin)) + 2 * step
        gw = (self.W + 2 * P) // step + 2
        gh = (self.H + 2 * P) // step + 2
        hull = cv2.convexHull(((pts + P) / step).astype(np.float32))
        mask = np.zeros((gh, gw), np.uint8)
        cv2.fillConvexPoly(mask, np.round(hull).astype(np.int32), 1)
        dt = cv2.distanceTransform((mask == 0).astype(np.uint8), cv2.DIST_L2, 5) * step
        t = np.clip(dt / self.margin, 0.0, 1.0)
        self._w = (1.0 - t * t * (3.0 - 2.0 * t)).astype(np.float32)
        self._wP, self._wstep = P, step
        self.support = (hull[:, 0, :] * step - P).tolist()
        return self

    def _weight(self, x, y):
        gx = (np.asarray(x, np.float64) + self._wP) / self._wstep
        gy = (np.asarray(y, np.float64) + self._wP) / self._wstep
        return ndimage.map_coordinates(self._w, [gy, gx], order=1, mode="nearest")

    def U(self, pts):
        dx, dy = self._delta(pts[:, 0], pts[:, 1])
        return np.stack([pts[:, 0] + dx, pts[:, 1] + dy], 1)

    def D(self, pts, iters=12):
        x = pts.astype(np.float64).copy()
        for _ in range(iters):
            dx, dy = self._delta(x[:, 0], x[:, 1])
            x = np.stack([pts[:, 0] - dx, pts[:, 1] - dy], 1)
        return x

    def D_xy(self, ux, uy, iters=12):
        """D tetszőleges alakú koordináta-tömbökre."""
        x, y = ux.copy(), uy.copy()
        for _ in range(iters):
            dx, dy = self._delta(x, y)
            x, y = ux - dx, uy - dy
        return x, y

    def dense_D(self):
        """D előre kiszámolva egy kissé kibővített rácson (remap-pel kombinálható)."""
        if self._dmap is None:
            P = int(0.06 * max(self.W, self.H))
            ys, xs = np.mgrid[-P:self.H + P, -P:self.W + P].astype(np.float32)
            x, y = xs.copy(), ys.copy()
            for _ in range(12):
                dx, dy = self._delta(x, y)
                x = (xs - dx).astype(np.float32); y = (ys - dy).astype(np.float32)
            self._dmap = (x, y, P)
        return self._dmap

    def max_shift(self):
        ys, xs = np.mgrid[0:self.H:32, 0:self.W:32].astype(np.float64)
        dx, dy = self._delta(xs, ys)
        return float(np.hypot(dx, dy).max())

    def to_dict(self):
        return dict(deg=self.deg, coef=self.coef.tolist(), max_shift_px=self.max_shift(),
                    fade_margin_px=self.margin, support_hull=self.support)


class FrameMap:
    """Kimeneti (referencia) koordináta -> képkocka pixel. G: homográfia (torzítatlan térben),
    dist: Distortion vagy None (ekkor G maga a torzított terű homográfia)."""

    def __init__(self, G, dist=None):
        self.G = np.asarray(G, np.float64)
        self.dist = dist

    def points(self, pts):
        p = cv2.perspectiveTransform(pts.astype(np.float64)[None], self.G)[0]
        return p if self.dist is None else self.dist.D(p)

    def grid(self, xs, ys):
        h = self.G
        z = h[2, 0] * xs + h[2, 1] * ys + h[2, 2]
        mx = ((h[0, 0] * xs + h[0, 1] * ys + h[0, 2]) / z).astype(np.float32)
        my = ((h[1, 0] * xs + h[1, 1] * ys + h[1, 2]) / z).astype(np.float32)
        if self.dist is not None:
            Dx, Dy, P = self.dist.dense_D()
            px, py = mx + P, my + P
            mx = cv2.remap(Dx, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            my = cv2.remap(Dy, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return mx, my

    def map_xy(self, xs, ys):
        """Leképezés tetszőleges (pl. durva rácsú) koordináta-tömbökre, float64 pontossággal."""
        h = self.G
        z = h[2, 0] * xs + h[2, 1] * ys + h[2, 2]
        mx = (h[0, 0] * xs + h[0, 1] * ys + h[0, 2]) / z
        my = (h[1, 0] * xs + h[1, 1] * ys + h[1, 2]) / z
        if self.dist is not None:
            if np.size(mx) > 4096:
                # nagy tömbre: az előre kiszámolt sűrű D-táblázatból bilineáris kiolvasás (sima mező,
                # 1 px-es rácson a hiba elhanyagolható), az iteratív inverz helyett
                Dx, Dy, P = self.dist.dense_D()
                px = (mx + P).astype(np.float32); py = (my + P).astype(np.float32)
                mx = cv2.remap(Dx, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float64)
                my = cv2.remap(Dy, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float64)
            else:
                mx, my = self.dist.D_xy(mx, my)
        return mx, my

    def inv_map_xy(self, x, y):
        """Fordított irány: képkocka (szenzor) pixel -> kimeneti vászon koordináta."""
        if self.dist is not None:
            dx, dy = self.dist._delta(x, y)
            x, y = x + dx, y + dy          # U: torzított -> torzítatlan
        Gi = np.linalg.inv(self.G)
        z = Gi[2, 0] * x + Gi[2, 1] * y + Gi[2, 2]
        return (Gi[0, 0] * x + Gi[0, 1] * y + Gi[0, 2]) / z, (Gi[1, 0] * x + Gi[1, 1] * y + Gi[1, 2]) / z

    def warp(self, img, W, H, coarse=None, interp=cv2.INTER_LINEAR, border=-1.0):
        """A képkocka a kimeneti vászonra (W x H). Torzítás nélkül pontos warpPerspective;
        torzítással a leképezés a durva rácson (coarse: CoarseGrid) számolódik és felskálázódik."""
        if self.dist is None:
            return cv2.warpPerspective(img, self.G, (W, H), flags=interp | cv2.WARP_INVERSE_MAP,
                                       borderMode=cv2.BORDER_CONSTANT, borderValue=border)
        mx, my = coarse.up_map(*self.map_xy(coarse.xc, coarse.yc))
        return cv2.remap(img, mx, my, interp, borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def _span(vmin, vmax, n, pad, reflect):
    """A [vmin, vmax] koordinátákból interpolációval (köbös: floor-1..floor+2) olvasott pixelindexek
    félig nyitott tartománya [lo, hi) a 0..n-1 képen; reflect=True esetén a BORDER_REFLECT
    tükrözött indexeit is lefedi. Ésszerűtlen (képen messze túli) tartománynál a teljes kép."""
    if not (np.isfinite(vmin) and np.isfinite(vmax)):
        return 0, n
    lo_i, hi_i = int(np.floor(vmin)) - pad, int(np.floor(vmax)) + pad
    if lo_i < -n or hi_i > 2 * n - 1:
        return 0, n
    lo, hi = max(lo_i, 0), min(hi_i, n - 1)
    if reflect:
        if lo_i < 0:
            hi = max(hi, min(n - 1, -lo_i - 1))
        if hi_i > n - 1:
            lo = min(lo, max(0, 2 * n - hi_i - 1))
    if hi < lo:
        return 0, 0
    return lo, hi + 1


def src_box(maps_xy, img_h, img_w, pad=3, reflect=False):
    """Forrás-téglalap (y0, y1, x0, x1): a leképezések (mx, my párok listája) által olvasott pixelek.
    A téglalapon kívüli pixeleket a vetemítés nem olvassa, ezért a korrekciót elég ezen elvégezni
    (az eredmény bitre azonos a teljes képkockán végzettel)."""
    xmin = min(float(np.min(m[0])) for m in maps_xy); xmax = max(float(np.max(m[0])) for m in maps_xy)
    ymin = min(float(np.min(m[1])) for m in maps_xy); ymax = max(float(np.max(m[1])) for m in maps_xy)
    x0, x1 = _span(xmin, xmax, img_w, pad, reflect)
    y0, y1 = _span(ymin, ymax, img_h, pad, reflect)
    return y0, y1, x0, x1


def box_union(a, b):
    if a[1] <= a[0] or a[3] <= a[2]:
        return b
    if b[1] <= b[0] or b[3] <= b[2]:
        return a
    return min(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), max(a[3], b[3])


def warp_box(fm, W, H, coarse, img_h, img_w, pad=3):
    """A FrameMap.warp (W x H kimenet) által olvasott forrás-téglalap. Torzítás nélkül a homográfia
    a kimeneti téglalapot négyszögbe viszi, ennek befoglalója a sarkokból adódik; torzítással a durva
    rács leképezéséből (a felskálázott térkép a durva értékek konvex kombinációja)."""
    if fm.dist is None:
        c = np.array([[[0, 0], [W - 1, 0], [0, H - 1], [W - 1, H - 1]]], np.float64)
        h = fm.G
        z = h[2, 0] * c[0, :, 0] + h[2, 1] * c[0, :, 1] + h[2, 2]
        if np.any(z <= 1e-9) or not np.all(np.isfinite(z)):
            return 0, img_h, 0, img_w
        p = cv2.perspectiveTransform(c, h)[0]
        return src_box([(p[:, 0], p[:, 1])], img_h, img_w, pad)
    mx, my = fm.map_xy(coarse.xc, coarse.yc)
    return src_box([(mx, my)], img_h, img_w, pad)


def pts_box(pts, pad, img_h, img_w):
    """A pontok körüli (±pad) téglalap, a local_quality_at kerekítésével azonosan."""
    if len(pts) == 0:
        return 0, 0, 0, 0
    x0 = int(max(0, np.floor(pts[:, 0].min()) - pad)); x1 = int(min(img_w, np.ceil(pts[:, 0].max()) + pad))
    y0 = int(max(0, np.floor(pts[:, 1].min()) - pad)); y1 = int(min(img_h, np.ceil(pts[:, 1].max()) + pad))
    return y0, max(y0, y1), x0, max(x0, x1)


class CoarseGrid:
    """Durva rács a kimeneti vásznon: a (j+0.5)*f-0.5 pixelközéppontok, ami pontosan megfelel a
    cv2.resize(INTER_LINEAR) felskálázásnak. A homográfia, a torzítás és az AP-eltolási mező is
    sima, így a durva rácson számolt, majd lineárisan felskálázott leképezés hibája elhanyagolható
    (<0.01 px), a számítás pedig f²-szer kevesebb."""

    def __init__(self, W, H, f):
        self.W, self.H, self.f = W, H, f
        self.ws, self.hs = -(-W // f), -(-H // f)
        xc = (np.arange(self.ws) + 0.5) * f - 0.5
        yc = (np.arange(self.hs) + 0.5) * f - 0.5
        self.yc, self.xc = np.meshgrid(yc, xc, indexing="ij")

    def up(self, a):
        big = cv2.resize(a.astype(np.float32), (self.ws * self.f, self.hs * self.f), interpolation=cv2.INTER_LINEAR)
        return big[:self.H, :self.W]

    def up_map(self, mx, my):
        return self.up(mx), self.up(my)


def calibrate(corr, W, H, deg=3, ridge=1e-4, max_pts=600, seed=0):
    """corr: lista (x_ref (N,2), x_k (N,2)) teljes felbontású px-ben, képkockánként.
    Visszaad: (Distortion | None, info dict)."""
    rng = np.random.default_rng(seed)
    data = []
    allpts = []
    for xr, xk in corr:
        if len(xr) < 30:
            continue
        allpts += [np.asarray(xr, np.float64), np.asarray(xk, np.float64)]   # a burokhoz a teljes mérés
        if len(xr) > max_pts:
            sel = rng.choice(len(xr), max_pts, replace=False)
            xr, xk = xr[sel], xk[sel]
        data.append((xr.astype(np.float64), xk.astype(np.float64)))
    if len(data) < 3:
        return None, dict(enabled=False, msg="kevés képkocka megfelelő pontpárokkal")
    M = len(_terms(deg))
    probe = Distortion(np.zeros(2 * M), deg, W, H)

    def resid(c):
        probe.coef = c.reshape(2, -1)
        out = []
        for xr, xk in data:
            ur = probe.U(xr); uk = probe.U(xk)
            G, _ = cv2.findHomography(ur, uk, 0)
            if G is None:
                out.append(np.full(2 * len(xr), 50.0)); continue
            pred = cv2.perspectiveTransform(ur[None], G)[0]
            out.append((pred - uk).ravel())
        out.append(np.sqrt(ridge * sum(len(d[0]) for d in data)) * probe.s * c)
        return np.concatenate(out)

    c0 = np.zeros(2 * M)
    r0 = resid(c0)[:-2 * M]
    sol = least_squares(resid, c0, loss="huber", f_scale=1.0, x_scale=1e-3, diff_step=1e-6, max_nfev=200)
    r1 = resid(sol.x)[:-2 * M]
    rms = lambda r: float(np.sqrt(np.mean(r ** 2)))
    med = lambda r: float(np.median(np.hypot(r[0::2], r[1::2])))
    dist = Distortion(sol.x, deg, W, H).set_support(np.vstack(allpts))
    info = dict(enabled=True, frames=len(data), points=int(sum(len(d[0]) for d in data)),
                rms_before=rms(r0), rms_after=rms(r1), median_before=med(r0), median_after=med(r1),
                **dist.to_dict(), msg="ok")
    # csak akkor használjuk, ha érdemben javít
    if not (info["rms_after"] < 0.95 * info["rms_before"]):
        info.update(enabled=False, msg="a torzításmodell nem javított érdemben")
        return None, info
    return dist, info


class RadialDistortion(Distortion):
    """Sugárirányú (párnás/hordó) lencsetorzítás: v = c + w (1 + k1 |w|^2) S, w = (u - c) / (S m).
    u: torzítatlan, v: szenzor-koordináta. Az `m` nagyítás a Hold méretét tartja meg a vásznon.
    Ugyanaz a felület, mint a Distortion-é (U: szenzor -> torzítatlan, D: torzítatlan -> szenzor)."""
    CLAMP = 4.0                 # ezen a |w|^2-en túl (a kép sarkai) a korrekció nem nő tovább

    def __init__(self, k1, center, S, W, H, mag=1.0):
        super().__init__(np.zeros(2 * len(_terms(2))), 2, W, H)
        self.k1, self.c, self.S, self.mag = float(k1), np.asarray(center, float), float(S), float(mag)

    def _fwd(self, ux, uy):
        wx, wy = (ux - self.c[0]) / (self.S * self.mag), (uy - self.c[1]) / (self.S * self.mag)
        f = (1 + self.k1 * np.minimum(wx * wx + wy * wy, self.CLAMP)) * self.S
        return self.c[0] + wx * f, self.c[1] + wy * f

    def _delta(self, x, y):
        vx, vy = (x - self.c[0]) / self.S, (y - self.c[1]) / self.S
        r2 = vx * vx + vy * vy
        t = np.ones_like(np.asarray(r2, np.float64))
        for _ in range(30):                                   # w = v t;  t = 1 / (1 + k1 |v|^2 t^2)
            t = 0.5 * (t + 1 / (1 + self.k1 * np.minimum(r2 * t * t, self.CLAMP)))
        s = t * self.mag - 1
        return vx * self.S * s, vy * self.S * s

    def D(self, pts, iters=12):
        return np.stack(self._fwd(pts[:, 0].astype(np.float64), pts[:, 1].astype(np.float64)), 1)

    def D_xy(self, ux, uy, iters=12):
        return self._fwd(ux, uy)

    def dense_D(self):
        if self._dmap is None:
            P = int(0.06 * max(self.W, self.H))
            ys, xs = np.mgrid[-P:self.H + P, -P:self.W + P].astype(np.float64)
            x, y = self._fwd(xs, ys)
            self._dmap = (x.astype(np.float32), y.astype(np.float32), P)
        return self._dmap

    def local_scale(self, ux, uy):
        """Szenzor-px / vászon-px a (ux, uy) torzítatlan helyen: (sugárirányú, érintőirányú)."""
        a = self.S * self.mag
        r2 = np.minimum(((ux - self.c[0]) / a) ** 2 + ((uy - self.c[1]) / a) ** 2, self.CLAMP)
        return (1 + 3 * self.k1 * r2) / self.mag, (1 + self.k1 * r2) / self.mag

    def to_dict(self):
        return dict(model="radialis", k1=self.k1, center=self.c.tolist(), radius_px=self.S, magnification=self.mag)


def _homography_residual(A, B, m, S):
    """A legjobb A -> B homográfia maradéka px-ben (lineáris, normált megoldás; gyors)."""
    X, Y = (A - m) / S, (B - m) / S
    P = np.c_[X, np.ones(len(X))]
    z = np.zeros_like(P)
    M = np.r_[np.c_[P, z, -Y[:, :1] * X], np.c_[z, P, -Y[:, 1:] * X]]
    h = np.linalg.lstsq(M, np.r_[Y[:, 0], Y[:, 1]], rcond=None)[0]
    Z = P @ np.r_[h, 1.0].reshape(3, 3).T
    return ((Z[:, :2] / Z[:, 2:] - Y) * S).ravel()


def calibrate_radial(corr, W, H, center, R, max_pts=200, seed=0):
    """Radiális torzítás a Hold vándorlásából: a szenzorhoz kötött torzítás a mozgó Holdat
    kockánként másképp torzítja, így a kockák közti homográfia maradéka megadja k1-et.
    corr: mint a calibrate-nél; center, R: a Hold közepe és sugara a referencia-kockán (px).
    A középpontot a mérés gyengén köti meg, ezért a kép közepéhez lágyan kötött.
    Visszaad: (RadialDistortion | None, info)."""
    rng = np.random.default_rng(seed)
    data = []
    for xr, xk in corr:
        if len(xr) < 30:
            continue
        s = rng.choice(len(xr), min(max_pts, len(xr)), replace=False)
        data.append((np.asarray(xr, np.float64)[s], np.asarray(xk, np.float64)[s]))
    if len(data) < 6:
        return None, dict(enabled=False, model="radialis", msg="kevés képkocka megfelelő pontpárokkal")
    c0 = np.array([W / 2.0, H / 2.0])

    def res(z, frames):
        d = RadialDistortion(z[0], c0 + z[1:] * R, R, W, H)
        return np.concatenate([_homography_residual(d.U(a), d.U(b), c0, R) for a, b in frames])

    def fit(frames, z0=(0.03, 0.0, 0.0)):
        return least_squares(lambda z: np.r_[res(z, frames), 30.0 * z[1:]], z0, loss="huber", f_scale=1.0,
                             x_scale=[0.02, 0.1, 0.1], diff_step=1e-3, max_nfev=25,
                             bounds=([-0.07, -0.6, -0.6], [0.25, 0.6, 0.6])).x

    z = fit(data)
    half = [float(fit(data[k::2], z)[0]) for k in (0, 1)]       # két független fél: megismételhető-e
    rms = lambda r: float(np.sqrt(np.mean(np.minimum(r ** 2, 9.0))))
    r0, r1 = rms(res(np.zeros(3), data)), rms(res(z, data))
    k1, c = float(z[0]), c0 + z[1:] * R
    probe = RadialDistortion(k1, c, R, W, H)
    ang = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    limb = np.asarray(center, float) + R * np.stack([np.cos(ang), np.sin(ang)], 1)
    ul = probe.U(limb)
    mag = float(R / np.mean(np.hypot(*(ul - ul.mean(0)).T)))     # a korong mérete megmarad
    dist = RadialDistortion(k1, c, R, W, H, mag=mag)
    info = dict(enabled=True, frames=len(data), points=int(sum(len(d[0]) for d in data)), rms_before=r0, rms_after=r1,
                k1_halves=half, **dist.to_dict(), msg="ok")
    if not (r1 < 0.95 * r0):
        info.update(enabled=False, msg="a radiális modell nem javított érdemben (kevés vándorlás?)")
        return None, info
    if abs(half[0] - half[1]) > max(0.03, 0.5 * abs(k1)):
        info.update(enabled=False, msg="a radiális torzítás mérése nem megismételhető")
        return None, info
    return dist, info


def frame_homography(dist, H_dist, pts_ref):
    """A torzított terű H (ref->frame) átírása torzítatlan terű G-re a Hold mintapontjain."""
    xk = cv2.perspectiveTransform(pts_ref.astype(np.float64)[None], H_dist)[0]
    G, _ = cv2.findHomography(dist.U(pts_ref), dist.U(xk), 0)
    return G


def max_shift_in(dist, mask):
    """A torzítási korrekció legnagyobb értéke a maszkon (a Hold által bejárt területen) belül."""
    ys, xs = np.nonzero(mask[::16, ::16])
    if len(xs) == 0:
        return 0.0
    u = np.stack([xs * 16, ys * 16], 1).astype(np.float64)
    return float(np.hypot(*(dist.D(u) - u).T).max())


def draw_field(dist, W, H, mask=None, step=160, gain=20.0):
    """A torzítási mező nyilas ábrája (gain-szeres nagyítással), csak a maszkon (Hold-terület) belül;
    azon kívül a polinom csak extrapolál, ott nincs mérési adat."""
    img = np.full((H // 2, W // 2, 3), 255, np.uint8)
    if mask is not None:
        img[cv2.resize(mask.astype(np.uint8), (W // 2, H // 2), interpolation=cv2.INTER_NEAREST) > 0] = (235, 245, 235)
    for y in range(step // 2, H, step):
        for x in range(step // 2, W, step):
            if mask is not None and not mask[y, x]:
                continue
            u = np.array([[x, y]], np.float64)
            d = dist.D(u)[0] - u[0]
            p0 = (int(x / 2), int(y / 2))
            p1 = (int((x + gain * d[0]) / 2), int((y + gain * d[1]) / 2))
            cv2.arrowedLine(img, p0, p1, (40, 40, 200), 2, tipLength=0.25)
    mx = max_shift_in(dist, mask) if mask is not None else dist.max_shift()
    cv2.putText(img, f"torzitas x{gain:.0f}, max a Hold teruleten {mx:.1f} px", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    return img

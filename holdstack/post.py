"""Utófeldolgozás: többszintű (Registax/PSS-stílusú) wavelet-élesítés, fényességkezelés, mentés.

Fényesség-elv: a stack súlyozott ÁTLAG, ezért az eredmény fényessége megegyezik a bemenetével.
Semmilyen automatikus széthúzás nincs (csak kérésre), az élesítés túllövéseit pedig lágy
csúcsfény-levágás (roll-off) kezeli, hogy a fényes részek ne égjenek be.
"""
import numpy as np
import cv2


def wavelet_sharpen(img, amounts=(2.0, 1.5, 1.2, 1.0), base_sigma=1.0, luminance_only=True):
    """Gauss-piramisos részletrétegek erősítése. amount=1 -> változatlan réteg.
    Színes képnél csak a fényességet élesíti (a színzaj nem erősödik), a színarány megmarad."""
    img = img.astype(np.float32)
    if luminance_only and img.ndim == 3:
        L = 0.0722 * img[..., 0] + 0.7152 * img[..., 1] + 0.2126 * img[..., 2]
        Ls = wavelet_sharpen(L, amounts, base_sigma, False)
        ratio = (np.maximum(Ls, 0) + 1e-4) / (L + 1e-4)
        return img * ratio[..., None]
    layer = img
    out = np.zeros_like(layer)
    for i, a in enumerate(amounts):
        g = cv2.GaussianBlur(layer, (0, 0), base_sigma * (2 ** i))
        out += a * (layer - g)
        layer = g
    return out + layer


def soft_clip(x, knee=0.85):
    """Lágy csúcsfény-levágás: knee alatt lineáris, felette tanh-görbével közelít 1-hez."""
    y = x.copy()
    hi = x > knee
    r = 1.0 - knee
    y[hi] = knee + r * np.tanh((x[hi] - knee) / r)
    return np.clip(y, 0.0, 1.0)


def stretch(img, mask, black_pct=0.05, white_pct=99.9, white_level=0.92):
    """Opcionális széthúzás fej-térrel: a white_pct percentilis white_level-re kerül (nem 1-re)."""
    lo = np.percentile(img, black_pct)
    sel = img[mask] if mask is not None and mask.any() else img
    hi = np.percentile(sel, white_pct)
    return (img - lo) / max(hi - lo, 1e-6) * white_level


def clipped_fraction(img, mask=None, level=0.98):
    L = img if img.ndim == 2 else (0.0722 * img[..., 0] + 0.7152 * img[..., 1] + 0.2126 * img[..., 2])
    sel = L[mask] if mask is not None and mask.any() else L
    return float((sel >= level).mean())


def sun_enhance(img, mask, bins=256, gain=1.6):
    """Nap: a szélsötétedés (limb darkening) kiegyenlítése és enyhe helyi kontrasztkiemelés.

    A korong fényességének sugárirányú profilját (a foltokat kizáró, felső-medián statisztikával)
    kiszámolja és leosztja vele a képet, így a perem közeli fáklyamezők és a foltok egyforma
    láthatóságúak lesznek. Utána finom (σ≈30 px) helyi kontraszterősítés. A színarány marad.
    Ez megjelenítési változat; a mérésre/archiválásra a _stack.tif való."""
    im = img.astype(np.float32)
    L = im if im.ndim == 2 else (0.0722 * im[..., 0] + 0.7152 * im[..., 1] + 0.2126 * im[..., 2])
    ys, xs = np.nonzero(mask)
    if len(xs) < 100:
        return np.clip(im, 0, 1)
    cx, cy = xs.mean(), ys.mean()
    R = np.sqrt(len(xs) / np.pi)
    yy, xx = np.mgrid[0:L.shape[0], 0:L.shape[1]]
    r = np.hypot(xx - cx, yy - cy) / R
    idx = np.clip((r * bins).astype(int), 0, bins - 1)
    prof = np.zeros(bins, np.float32)
    for b in range(bins):
        v = L[(idx == b) & mask]
        prof[b] = np.percentile(v, 60) if v.size > 20 else np.nan
    good = np.isfinite(prof)
    prof = np.interp(np.arange(bins), np.nonzero(good)[0], prof[good]).astype(np.float32)
    prof = cv2.GaussianBlur(prof[None, :], (0, 0), 2)[0]
    # a kiegyenlítés erőssége korlátozott (a legszélső, nagyon sötét sávban az osztás zajt erősítene),
    # és a perem utolsó ~3%-ában fokozatosan elhalványul
    pc = float(np.median(prof[: bins // 4]))
    gainmap = pc / np.maximum(prof, pc / 2.2)
    fade = np.clip((0.995 - r) / 0.03, 0, 1)
    corr = 1 + (gainmap[idx] - 1) * fade
    flat = np.where(mask, L * corr / pc, 0)
    # helyi kontraszt: a részlet erősítése a környezethez képest
    # normált konvolúció: a korongon kívüli sötét ég ne húzza le a peremnél a helyi átlagot
    mf = mask.astype(np.float32)
    base = cv2.GaussianBlur(flat * mf, (0, 0), 30) / np.maximum(cv2.GaussianBlur(mf, (0, 0), 30), 1e-3)
    det = flat - base
    out = np.where(mask, base + gain * det, 0)
    med = float(np.median(out[mask]))
    out = out * (0.72 / max(med, 1e-4))
    ratio = out / np.maximum(L, 1e-4)
    res = im * ratio[..., None] if im.ndim == 3 else out
    return soft_clip(np.clip(res, 0, None).astype(np.float32), 0.85)


def save16(path, img):
    cv2.imwrite(path, np.clip(img * 65535.0 + 0.5, 0, 65535).astype(np.uint16))


def save8(path, img):
    cv2.imwrite(path, np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8))


def _mtf(x, m):
    """Középtónus-átviteli függvény (0->0, 1->1, m->0.5), monoton; m<0.5 világosít."""
    return ((m - 1.0) * x) / ((2.0 * m - 1.0) * x - m)


def tone_params(img, mask, white=0.92, white_pct=99.8, mid_target=0.30, max_gain=6.0, wb=True,
                warm=(0.93, 1.0, 1.05)):
    """A vizuális normalizálás paraméterei (fényesség + színhőmérséklet) egy lineáris stackből:
    1. fekete pont: az égi háttér csatornánkénti mediánja (a kék/zöld égi fátyol eltűnik);
    2. színegyensúly: a korong közép-fényes pixeleinek csatorna-mediánjai a zöldhöz igazítva, enyhén
       meleg célra (warm: B,G,R arány - a Hold valódi színe enyhén sárgás-barnás, a tökéletes szürke
       hidegzöldesnek hat); a sötét és a telített pixelek kimaradnak;
    3. fényesség: a korong white_pct percentilise white-ra (fej-tér, nincs beégés), legfeljebb max_gain;
       ha a korong mediánja ezután is mid_target alatt, középtónus-görbe (csak a lineáris lépések után,
       az élesítés után alkalmazva, mert a dekonvolúció lineáris adatot vár)."""
    x = np.clip(img.astype(np.float32), 0, None)
    color = x.ndim == 3
    m = mask if mask is not None and mask.any() else np.ones(x.shape[:2], bool)
    P = dict(black=None, wb=None, gain=1.0, mtf=None)
    bg = ~cv2.dilate(m.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    if bg.sum() > 1000:
        blk = np.median(x[bg], axis=0) if color else float(np.median(x[bg]))
        P["black"] = np.atleast_1d(np.asarray(blk, np.float32))
        x = np.clip(x - np.asarray(blk, np.float32), 0, None)
    if color and wb:
        L0 = x.mean(axis=2)
        lo, hi = np.percentile(L0[m], [30, 99])
        sel = m & (L0 >= lo) & (L0 <= hi) & (x.max(axis=2) < 0.95)
        if sel.sum() > 500:
            med = np.median(x[sel], axis=0)
            g = med[1] * np.asarray(warm, np.float32) / np.maximum(med, 1e-6)
            P["wb"] = np.clip(g, 0.5, 2.0).astype(np.float32)
            x = x * P["wb"]
    L = _lum(x)
    p = float(np.percentile(L[m], white_pct))
    P["gain"] = float(np.clip(white / max(p, 1e-6), 0.2, max_gain))
    med = float(np.median(L[m])) * P["gain"]
    if 1e-4 < med < mid_target:
        P["mtf"] = med * (mid_target - 1.0) / (2.0 * med * mid_target - med - mid_target)
    P["median_before"] = float(np.median(_lum(np.clip(img.astype(np.float32), 0, None))[m]))
    return P


def _lum(x):
    return (0.0722 * x[..., 0] + 0.7152 * x[..., 1] + 0.2126 * x[..., 2]) if x.ndim == 3 else x


def tone_linear(img, P):
    """A normalizálás lineáris része (fekete pont, színegyensúly, erősítés) - élesítés előtt."""
    x = np.clip(img.astype(np.float32), 0, None)
    if P["black"] is not None:
        x = np.clip(x - (P["black"] if x.ndim == 3 else P["black"][0]), 0, None)
    if P["wb"] is not None and x.ndim == 3:
        x = x * P["wb"]
    return x * np.float32(P["gain"])


def tone_finish(x, P):
    """A normalizálás nemlineáris része (középtónus-görbe a fénysűrűségen, színtartó csúcsfény-kezelés,
    lágy levágás) - élesítés után. Kimenet: [0,1]."""
    x = np.clip(x.astype(np.float32), 0, None)
    L = _lum(x)
    if P["mtf"] is not None:
        Lt = np.where(L > 1, L, _mtf(np.clip(L, 0, 1), P["mtf"]))
    else:
        Lt = L
    if x.ndim == 3:
        y = x * (Lt / np.maximum(L, 1e-6))[..., None]
        mx = y.max(axis=2, keepdims=True)
        y = np.where(mx > 1, y / np.maximum(mx, 1e-6), y)
    else:
        y = Lt
    return soft_clip(np.clip(y, 0, None), 0.9)


def tone_info(P, out, mask):
    m = mask if mask is not None and mask.any() else np.ones(out.shape[:2], bool)
    return dict(gain=round(P["gain"], 3), median_before=round(P["median_before"], 4),
                median_after=round(float(np.median(_lum(out)[m])), 4),
                mtf=None if P["mtf"] is None else round(float(P["mtf"]), 4),
                black=None if P["black"] is None else np.round(P["black"], 4).tolist(),
                wb_gains_bgr=None if P["wb"] is None else np.round(P["wb"], 3).tolist())


def tone_balance(img, mask, **kw):
    """Kivilágosítás + színegyensúly egy lépésben (eszközökhöz; a pipeline a két részt külön használja,
    közöttük az élesítéssel). Visszaad: (kép, info)."""
    P = tone_params(img, mask, **kw)
    out = tone_finish(tone_linear(img, P), P)
    return out, tone_info(P, out, mask)

"""Zero-API local customizer for Bohra Kurta Saya Studio.

Provides:
1. Automatic extraction of clean RGBA `strip.png` (collar/cuff border) and upright
   `paan.png` (heart/betel-leaf back motif with lobes on TOP and tip pointing DOWN)
   from uploaded embroidery reference photos.
2. Automatic local garment zone detection (collars, cuffs anchored to white sleeves,
   upper-chest makhi lines strictly stopping at chest/placket level, inner kurta
   placket, and centered back paan) with zero API calls.
3. Photorealistic local compositing of embroidery strips, upright back paan, and
   authentic scalloped hand-stitched makhi piping with cloth fold shading transfer.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------
# 1. Embroidery Asset Extraction (Strip + Upright Heart/Paan)
# ---------------------------------------------------------------------------

def _trim_transparent(bgra: np.ndarray, pad: int = 2) -> np.ndarray:
    alpha = bgra[:, :, 3]
    ys, xs = np.where(alpha > 16)
    if len(xs) == 0:
        return bgra
    h, w = bgra.shape[:2]
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(w, int(xs.max()) + pad + 1)
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(h, int(ys.max()) + pad + 1)
    return bgra[y0:y1, x0:x1]


def _refine_embroidery_alpha(crop_bgr: np.ndarray, region_mask: np.ndarray, is_strip: bool = False) -> np.ndarray:
    """Create clean RGBA with soft edges and translucent white-cloth gaps so garment folds show through."""
    alpha = cv2.GaussianBlur(region_mask, (3, 3), 0).astype(np.float32)

    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    cloth_like = (hsv[:, :, 1] < 38) & (hsv[:, :, 2] > 175)
    dist_in = cv2.distanceTransform((region_mask > 127).astype(np.uint8), cv2.DIST_L2, 5)
    outer_cloth = cloth_like & (dist_in < (2.5 if is_strip else 3.5))
    alpha[outer_cloth] *= 0.12

    inner_cloth = cloth_like & (~outer_cloth)
    alpha[inner_cloth] *= 0.68

    bgra = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2BGRA)
    bgra[:, :, 3] = np.clip(alpha, 0, 255).astype(np.uint8)
    return _trim_transparent(bgra, pad=2)


def _orient_paan_upright(bgr: np.ndarray, contour: np.ndarray) -> np.ndarray:
    """Extract paan motif and orient it UPRIGHT: two rounded lobes on TOP, pointed tip straight DOWN."""
    h, w = bgr.shape[:2]
    cmask = np.zeros((h, w), np.uint8)
    cv2.drawContours(cmask, [contour], -1, 255, -1)

    M = cv2.moments(cmask)
    if M["m00"] <= 1e-5:
        x, y, bw, bh = cv2.boundingRect(contour)
        return _refine_embroidery_alpha(bgr[y:y + bh, x:x + bw], cmask[y:y + bh, x:x + bw])

    cx = M["m10"] / M["m00"]
    cy = M["m01"] / M["m00"]
    pts = contour.reshape(-1, 2).astype(np.float64)
    dists = np.linalg.norm(pts - np.array([cx, cy]), axis=1)

    max_d = float(np.max(dists))
    tip = pts[int(np.argmax(dists))]

    # Vector centroid -> pointed tip; rotate so tip points straight DOWN (+90 deg in image coords)
    vec_ang = math.degrees(math.atan2(tip[1] - cy, tip[0] - cx))
    rot_base = vec_ang - 90.0

    rad = int(math.ceil(max_d)) + 12
    S = rad * 2
    T = np.array([[1.0, 0.0, rad - cx], [0.0, 1.0, rad - cy]], dtype=np.float32)
    patch_bgr = cv2.warpAffine(bgr, T, (S, S), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    patch_m = cv2.warpAffine(cmask, T, (S, S), flags=cv2.INTER_LINEAR)

    # Refine within +/-18 degrees around rot_base by maximizing bilateral vertical symmetry
    best_ang = rot_base
    best_score = -1.0
    for delta in range(-18, 19, 1):
        ang = rot_base + delta
        R = cv2.getRotationMatrix2D((rad, rad), ang, 1.0)
        rm = cv2.warpAffine(patch_m, R, (S, S), flags=cv2.INTER_LINEAR) > 127
        inter = int(np.logical_and(rm, rm[:, ::-1]).sum())
        union = int(np.logical_or(rm, rm[:, ::-1]).sum())
        iou = inter / max(1, union)
        if iou > best_score:
            best_score = iou
            best_ang = ang

    R = cv2.getRotationMatrix2D((rad, rad), best_ang, 1.0)
    rb = cv2.warpAffine(patch_bgr, R, (S, S), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    rm = cv2.warpAffine(patch_m, R, (S, S), flags=cv2.INTER_LINEAR)

    ys, xs = np.where(rm > 127)
    if len(xs) == 0:
        return _refine_embroidery_alpha(patch_bgr, patch_m)

    x0, x1 = max(0, int(xs.min()) - 3), min(S, int(xs.max()) + 4)
    y0, y1 = max(0, int(ys.min()) - 3), min(S, int(ys.max()) + 4)
    cb = rb[y0:y1, x0:x1]
    cm = rm[y0:y1, x0:x1]

    # Double-verify rounded lobes (wider) are at TOP and pointed tip (narrower) at BOTTOM
    ch = cm.shape[0]
    top_band = cm[int(ch * 0.14):int(ch * 0.32), :]
    bot_band = cm[int(ch * 0.72):int(ch * 0.90), :]
    top_w = float(np.mean(np.sum(top_band > 127, axis=1))) if top_band.size else 0.0
    bot_w = float(np.mean(np.sum(bot_band > 127, axis=1))) if bot_band.size else 0.0
    if top_w < bot_w * 0.92:
        cb = cv2.rotate(cb, cv2.ROTATE_180)
        cm = cv2.rotate(cm, cv2.ROTATE_180)

    # Gently level the two top lobe peaks if photographed at a perspective tilt
    ch, cw = cm.shape[:2]
    left_half = cm[:int(ch * 0.45), :cw // 2]
    right_half = cm[:int(ch * 0.45), cw // 2:]
    ly, lx = np.where(left_half > 127)
    ry, rx = np.where(right_half > 127)
    if len(ly) > 10 and len(ry) > 10:
        l_top_idx = int(np.argmin(ly))
        r_top_idx = int(np.argmin(ry))
        l_pt = (float(lx[l_top_idx]), float(ly[l_top_idx]))
        r_pt = (float(rx[r_top_idx] + cw // 2), float(ry[r_top_idx]))
        tilt = math.degrees(math.atan2(r_pt[1] - l_pt[1], max(1.0, r_pt[0] - l_pt[0])))
        if 1.0 < abs(tilt) <= 14.0:
            R2 = cv2.getRotationMatrix2D((cw / 2.0, ch / 2.0), tilt * 0.65, 1.0)
            cb = cv2.warpAffine(cb, R2, (cw, ch), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            cm = cv2.warpAffine(cm, R2, (cw, ch), flags=cv2.INTER_LINEAR)

    return _refine_embroidery_alpha(cb, cm, is_strip=False)


def _extract_strip_rect(bgr: np.ndarray, contour: np.ndarray) -> np.ndarray:
    """Deskew an elongated border embroidery contour into a clean horizontal RGBA strip."""
    h, w = bgr.shape[:2]
    cmask = np.zeros((h, w), np.uint8)
    cv2.drawContours(cmask, [contour], -1, 255, -1)

    rect = cv2.minAreaRect(contour)
    (cx, cy), (rw, rh), angle = rect
    if rw < rh:
        rw, rh = rh, rw
        angle += 90.0

    M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    rot_bgr = cv2.warpAffine(bgr, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    rot_m = cv2.warpAffine(cmask, M, (w, h), flags=cv2.INTER_LINEAR)

    trim_x = max(0, int(rw * 0.04)) if rw > 120 else 0
    x0 = max(0, int(round(cx - rw / 2 + trim_x)))
    x1 = min(w, int(round(cx + rw / 2 - trim_x)))
    y0 = max(0, int(round(cy - rh / 2 - 2)))
    y1 = min(h, int(round(cy + rh / 2 + 2)))
    if x1 <= x0 + 6 or y1 <= y0 + 4:
        x0 = max(0, int(round(cx - rw / 2)))
        x1 = min(w, int(round(cx + rw / 2)))

    cb = rot_bgr[y0:y1, x0:x1]
    cm = rot_m[y0:y1, x0:x1]
    return _refine_embroidery_alpha(cb, cm, is_strip=True)


def _synthesize_paan_from_strip(strip_bgra: np.ndarray) -> np.ndarray:
    """If an uploaded embroidery image only has a border strip, craft a matching upright heart/paan motif."""
    sh, sw = strip_bgra.shape[:2]
    size = 240
    scale = max(1.0, 54.0 / max(1, sh))
    tile = cv2.resize(strip_bgra, (max(4, int(sw * scale)), max(4, int(sh * scale))), interpolation=cv2.INTER_CUBIC)
    th, tw = tile.shape[:2]
    tiled = np.tile(tile, (int(math.ceil(size / th)) + 1, int(math.ceil(size / tw)) + 1, 1))[:size, :size].copy()

    ys, xs = np.mgrid[0:size, 0:size].astype(np.float32)
    nx = (xs - size * 0.5) / (size * 0.42)
    ny = -(ys - size * 0.44) / (size * 0.42)
    ny_adj = np.where(ny < 0, ny * 0.90, ny * 1.08)
    val = (nx * nx + ny_adj * ny_adj - 1.0) ** 3 - (nx * nx) * (ny_adj ** 3)
    heart = (val <= 0).astype(np.uint8) * 255

    vis = tiled[:, :, 3] > 120
    border_col = np.median(tiled[:, :, :3][vis], axis=0) * 0.72 if np.any(vis) else np.array([40, 60, 110])
    eroded = cv2.erode(heart, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    outline = cv2.subtract(heart, eroded)
    tiled[outline > 0, :3] = np.clip(border_col, 0, 255).astype(np.uint8)
    tiled[outline > 0, 3] = 245

    soft = cv2.GaussianBlur(heart, (5, 5), 0).astype(np.float32) / 255.0
    tiled[:, :, 3] = np.clip(tiled[:, :, 3].astype(np.float32) * soft, 0, 255).astype(np.uint8)
    return _trim_transparent(tiled, pad=4)


def extract_embroidery_assets(src_path: Path, strip_out: Path, paan_out: Path) -> dict[str, Any]:
    """Extract clean horizontal border `strip.png` and upright `paan.png` from an uploaded embroidery photo."""
    im = Image.open(src_path)
    has_alpha = im.mode in ("RGBA", "LA") or ("transparency" in im.info)

    if has_alpha:
        rgba = np.array(im.convert("RGBA"))
        bgra = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
        if np.any(bgra[:, :, 3] < 240):
            trimmed = _trim_transparent(bgra, pad=2)
            th, tw = trimmed.shape[:2]
            ar = tw / max(1, th)
            if ar >= 2.0:
                strip_bgra = trimmed
                paan_bgra = _synthesize_paan_from_strip(strip_bgra)
            else:
                paan_bgra = trimmed
                strip_bgra = trimmed
            cv2.imwrite(str(strip_out), strip_bgra)
            cv2.imwrite(str(paan_out), paan_bgra)
            return {"ok": True, "mode": "alpha", "has_strip": True, "has_paan": True}

    rgb = np.array(im.convert("RGB"))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    # Strict pure-white cloth detection (low saturation, high brightness) — avoids beige walls/pillows!
    white = ((hsv[:, :, 1] < 45) & (hsv[:, :, 2] > 165)).astype(np.uint8) * 255
    white_frac = float(np.count_nonzero(white)) / max(1, h * w)

    strip_bgra: Optional[np.ndarray] = None
    paan_bgra: Optional[np.ndarray] = None

    if white_frac > 0.14:
        n, labels, stats, _ = cv2.connectedComponentsWithStats(white, 8)
        if n > 1:
            largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            cloth = (labels == largest).astype(np.uint8) * 255
            # Fill interior holes strictly enclosed by white cloth
            inv = 255 - cloth
            n2, lab2, _, _ = cv2.connectedComponentsWithStats(inv, 8)
            border_labels = set(
                np.unique(np.concatenate([lab2[0, :], lab2[-1, :], lab2[:, 0], lab2[:, -1]]))
            )
            cloth_filled = cloth.copy()
            for lb in range(1, n2):
                if lb not in border_labels:
                    cloth_filled[lab2 == lb] = 255
            k_close = max(19, min(47, int(min(h, w) * 0.085) | 1))
            cloth_hull = cv2.morphologyEx(
                cloth_filled,
                cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close)),
            )

            emb = (
                (cloth_hull > 0) & ((hsv[:, :, 2] < 152) | (hsv[:, :, 1] > 58))
            ).astype(np.uint8) * 255
            emb = cv2.morphologyEx(emb, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
            emb = cv2.morphologyEx(emb, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

            cnts, _ = cv2.findContours(emb, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cnts = sorted(cnts, key=cv2.contourArea, reverse=True)

            min_area = h * w * 0.004
            for c in cnts[:10]:
                area = cv2.contourArea(c)
                if area < min_area:
                    continue
                bx, by, bw, bh = cv2.boundingRect(c)
                # Reject anything touching the image boundary (background furniture/wallpaper/logo)
                if bx <= 2 or by <= 2 or (bx + bw) >= w - 2 or (by + bh) >= h - 2:
                    continue
                # Verify candidate is genuinely surrounded by white cloth (not background wallpaper!)
                cm = np.zeros((h, w), np.uint8)
                cv2.drawContours(cm, [c], -1, 255, -1)
                ring = cv2.subtract(
                    cv2.dilate(cm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))),
                    cv2.dilate(cm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))),
                )
                ring_px = int(np.count_nonzero(ring))
                white_ring_px = int(np.count_nonzero((ring > 0) & (cloth > 0)))
                if ring_px > 0 and (white_ring_px / ring_px) < 0.58:
                    continue

                rect = cv2.minAreaRect(c)
                rw, rh = rect[1]
                if min(rw, rh) < 8:
                    continue
                ar = max(rw, rh) / max(1e-5, min(rw, rh))
                if ar >= 2.35 and strip_bgra is None:
                    strip_bgra = _extract_strip_rect(bgr, c)
                elif 0.65 <= ar <= 1.85 and paan_bgra is None:
                    paan_bgra = _orient_paan_upright(bgr, c)

    if strip_bgra is None and paan_bgra is None:
        work = cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE) if h > w * 1.4 else bgr
        m = np.full(work.shape[:2], 255, dtype=np.uint8)
        strip_bgra = _refine_embroidery_alpha(work, m, is_strip=True)

    if strip_bgra is None and paan_bgra is not None:
        ph, pw = paan_bgra.shape[:2]
        band = paan_bgra[int(ph * 0.28):int(ph * 0.56), int(pw * 0.14):int(pw * 0.86)]
        strip_bgra = band if band.size > 0 else paan_bgra

    if paan_bgra is None and strip_bgra is not None:
        paan_bgra = _synthesize_paan_from_strip(strip_bgra)

    assert strip_bgra is not None and paan_bgra is not None
    cv2.imwrite(str(strip_out), strip_bgra)
    cv2.imwrite(str(paan_out), paan_bgra)
    return {
        "ok": True,
        "mode": "auto_extracted",
        "has_strip": True,
        "has_paan": True,
        "strip_size": [int(strip_bgra.shape[1]), int(strip_bgra.shape[0])],
        "paan_size": [int(paan_bgra.shape[1]), int(paan_bgra.shape[0])],
    }


def flip_paan_asset(paan_path: Path) -> bool:
    """Rotate saved paan asset 180 degrees (manual override if needed)."""
    if not paan_path.is_file():
        return False
    im = cv2.imread(str(paan_path), cv2.IMREAD_UNCHANGED)
    if im is None:
        return False
    im = cv2.rotate(im, cv2.ROTATE_180)
    cv2.imwrite(str(paan_path), im)
    return True


# ---------------------------------------------------------------------------
# 2. Automatic Local Garment Zone Detection (Zero API Calls)
# ---------------------------------------------------------------------------

def _clamp01(v: float) -> float:
    return float(max(0.0, min(1.0, v)))


def _pt_norm(x: float, y: float, w: int, h: int) -> list[float]:
    return [round(_clamp01(x / max(1, w)), 4), round(_clamp01(y / max(1, h)), 4)]


def _segment_garment_blob(rgb: np.ndarray, seed_x: float, seed_y: float, y_min: int) -> np.ndarray:
    """Segment the connected pale/white Kurta Saya garment anchored at (seed_x, seed_y)."""
    h, w = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    # Sample cloth brightness/color right at the upper chest/back seed patch
    sx0, sx1 = max(0, int(seed_x - w * 0.06)), min(w, int(seed_x + w * 0.06))
    sy0, sy1 = max(y_min, int(seed_y)), min(h, int(seed_y + h * 0.12))
    patch = rgb[sy0:sy1, sx0:sx1]
    if patch.size == 0:
        return np.zeros((h, w), np.uint8)
    cloth_rgb = np.percentile(patch.reshape(-1, 3), 75, axis=0).astype(np.float32)

    # Estimate wall color from top corners
    corners = np.concatenate([
        rgb[:max(8, h // 15), :max(8, w // 12)].reshape(-1, 3),
        rgb[:max(8, h // 15), -max(8, w // 12):].reshape(-1, 3),
    ], axis=0)
    bg_rgb = np.median(corners, axis=0).astype(np.float32)
    wall_close_to_cloth = float(np.linalg.norm(cloth_rgb - bg_rgb)) < 26.0

    # Pale fabric matching cloth tone
    dist_cloth = np.linalg.norm(rgb.astype(np.float32) - cloth_rgb[None, None, :], axis=2)
    dist_bg = np.linalg.norm(rgb.astype(np.float32) - bg_rgb[None, None, :], axis=2)

    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    if wall_close_to_cloth:
        # When wall is also off-white, rely on cloth being brighter/neutral and exclude outer margin
        cand = (sat < 42) & (val > 135) & (dist_cloth < 68) & ((dist_bg > 11) | (val > float(bg_rgb.mean()) + 6))
    else:
        cand = (sat < 52) & (val > 125) & (dist_cloth < 78) & (dist_bg > 16)

    cand[:max(0, y_min), :] = False
    m = cand.astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    # Keep ONLY the connected component containing the chest/back seed point!
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return m
    seed_lab = int(labels[min(h - 1, max(0, int((sy0 + sy1) * 0.5))), min(w - 1, max(0, int(seed_x)))])
    if seed_lab == 0:
        # Fallback to largest component overlapping the seed patch
        sub = labels[sy0:sy1, sx0:sx1]
        nz = sub[sub > 0]
        if len(nz) > 0:
            vals, counts = np.unique(nz, return_counts=True)
            seed_lab = int(vals[np.argmax(counts)])
        else:
            seed_lab = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (labels == seed_lab).astype(np.uint8) * 255


def default_zones(view: str = "front") -> dict[str, Any]:
    """Safe normalized fallback garment zones (0..1) if image analysis fails."""
    if view == "back":
        return {
            "back_collar": [[0.43, 0.17], [0.57, 0.17], [0.58, 0.21], [0.42, 0.21]],
            "back_paan": [0.50, 0.31, 0.14, 0.16],
            "makhi_collar": [[0.43, 0.168], [0.57, 0.168]],
            "makhi_width": 0.0050,
            "calibrated": False,
        }
    return {
        "collar_left": [[0.43, 0.17], [0.48, 0.18], [0.48, 0.215], [0.425, 0.205]],
        "collar_right": [[0.52, 0.18], [0.57, 0.17], [0.575, 0.205], [0.52, 0.215]],
        "cuff_left": [[0.27, 0.49], [0.36, 0.49], [0.36, 0.525], [0.27, 0.525]],
        "cuff_right": [[0.64, 0.49], [0.73, 0.49], [0.73, 0.525], [0.64, 0.525]],
        "makhi_left": [[0.47, 0.215], [0.455, 0.29], [0.45, 0.365]],
        "makhi_right": [[0.53, 0.215], [0.545, 0.29], [0.55, 0.365]],
        "makhi_placket": [[0.498, 0.205], [0.498, 0.275], [0.498, 0.34]],
        "makhi_cuff_left": [[0.27, 0.528], [0.36, 0.528]],
        "makhi_cuff_right": [[0.64, 0.528], [0.73, 0.528]],
        "makhi_width": 0.0052,
        "calibrated": False,
    }


def detect_garment_zones(im: Image.Image, view: str = "front") -> dict[str, Any]:
    """Automatically estimate garment embroidery & makhi zones (normalized 0..1)."""
    try:
        rgb = np.asarray(im.convert("RGB"))
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        if view == "back":
            return _detect_back_zones(rgb, gray)
        return _detect_front_zones(rgb, gray)
    except Exception:
        return default_zones(view)


def _detect_face_box_fallback(rgb: np.ndarray) -> Optional[tuple[float, float, float, float]]:
    """Cascade-free upper-center skin-blob face locator (works in OpenCV 4 & OpenCV 5 headless)."""
    h, w = rgb.shape[:2]
    ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    cr, cb = ycrcb[:, :, 1], ycrcb[:, :, 2]
    skin = ((cr >= 133) & (cr <= 176) & (cb >= 77) & (cb <= 129)).astype(np.uint8) * 255
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))

    # Search upper-center region for face skin
    x0, x1 = int(w * 0.25), int(w * 0.75)
    y0, y1 = int(h * 0.01), int(h * 0.30)
    roi = skin[y0:y1, x0:x1]
    n, labels, stats, _ = cv2.connectedComponentsWithStats(roi, 8)
    if n <= 1:
        return None
    best = None
    best_score = -1.0
    mid_x = (x1 - x0) * 0.5
    for lb in range(1, n):
        area = float(stats[lb, cv2.CC_STAT_AREA])
        if area < (w * h * 0.0015):
            continue
        bx = float(stats[lb, cv2.CC_STAT_LEFT])
        by = float(stats[lb, cv2.CC_STAT_TOP])
        bw = float(stats[lb, cv2.CC_STAT_WIDTH])
        bh = float(stats[lb, cv2.CC_STAT_HEIGHT])
        if bw < w * 0.05 or bw > w * 0.36:
            continue
        bcx = bx + bw * 0.5
        center_bonus = 1.0 - min(0.75, abs(bcx - mid_x) / max(1.0, w * 0.35))
        score = area * center_bonus
        if score > best_score:
            best_score = score
            # Approximate full face height (beard may cover lower half of face)
            est_fh = max(bh * 1.15, bw * 1.05)
            best = (x0 + bx, y0 + by, bw, est_fh)
    return best


def _detect_front_zones(rgb: np.ndarray, gray: np.ndarray) -> dict[str, Any]:
    h, w = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

    # 1. Locate face / head center & scale (safe across OpenCV 4 & OpenCV 5 headless!)
    top_faces = []
    if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
        try:
            cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
            if not cascade.empty():
                faces = cascade.detectMultiScale(gray, 1.1, 4, minSize=(30, 30))
                top_faces = [f for f in faces if f[1] < h * 0.36]
        except Exception:
            top_faces = []

    if top_faces:
        fx, fy, fw, fh = map(float, max(top_faces, key=lambda f: f[2] * f[3]))
        cx = fx + fw * 0.5
    else:
        fb = _detect_face_box_fallback(rgb)
        if fb is not None:
            fx, fy, fw, fh = fb
            cx = fx + fw * 0.5
        else:
            fw = w * 0.145
            fh = fw * 1.12
            cx = w * 0.50
            fy = h * 0.06

    # 2. Find exact standing collar top Y (transition from beard/jaw to white cotton collar)
    collar_top_y = fy + fh * 1.28
    scan_y0 = int(max(0, fy + fh * 0.90))
    scan_y1 = int(min(h - 1, fy + fh * 1.95))

    found_rows = []
    for offset in (-0.42, -0.34, 0.34, 0.42):
        sx = int(np.clip(cx + offset * fw, 0, w - 1))
        col_val = hsv[scan_y0:scan_y1, sx, 2]
        col_sat = hsv[scan_y0:scan_y1, sx, 1]
        idxs = np.where((col_val > 165) & (col_sat < 48))[0]
        if len(idxs) > 4:
            found_rows.append(scan_y0 + int(idxs[0]))
    if found_rows:
        collar_top_y = float(np.median(found_rows))

    # Measure actual neck width right at collar top to prevent oversized boxy collar strips
    collar_h = max(12.0, fh * 0.28)
    collar_bot_y = collar_top_y + collar_h

    c_in_x = fw * 0.14
    c_out_x = fw * 0.48
    # Natural Mandarin standing collar shape: follows neck curve inward toward throat
    collar_left = [
        _pt_norm(cx - c_out_x, collar_top_y - collar_h * 0.12, w, h),
        _pt_norm(cx - c_in_x, collar_top_y + collar_h * 0.16, w, h),
        _pt_norm(cx - c_in_x * 0.95, collar_bot_y + collar_h * 0.18, w, h),
        _pt_norm(cx - c_out_x * 1.04, collar_bot_y - collar_h * 0.05, w, h),
    ]
    collar_right = [
        _pt_norm(cx + c_in_x, collar_top_y + collar_h * 0.16, w, h),
        _pt_norm(cx + c_out_x, collar_top_y - collar_h * 0.12, w, h),
        _pt_norm(cx + c_out_x * 1.04, collar_bot_y - collar_h * 0.05, w, h),
        _pt_norm(cx + c_in_x * 0.95, collar_bot_y + collar_h * 0.18, w, h),
    ]

    # 3. Upper-chest Saya opening edges & inner kurta placket (STRICTLY stops at chest/placket level!)
    chest_y_top = collar_bot_y + collar_h * 0.10
    chest_y_mid = chest_y_top + fh * 0.72
    chest_y_end = chest_y_top + fh * 1.48  # Stops at chest/upper-torso level — NEVER down to hem!
    placket_y_end = chest_y_top + fh * 1.22

    def _find_seam_x(x_start: float, x_end: float, default_x: float) -> float:
        y0 = int(max(0, chest_y_top + fh * 0.12))
        y1 = int(min(h - 1, chest_y_end - fh * 0.10))
        x0 = int(max(0, min(x_start, x_end)))
        x1 = int(min(w - 1, max(x_start, x_end)))
        if x1 <= x0 + 4 or y1 <= y0 + 10:
            return default_x
        roi = gray[y0:y1, x0:x1].astype(np.float32)
        gx = np.abs(cv2.Sobel(roi, cv2.CV_32F, 1, 0, ksize=3))
        profile = gx.mean(axis=0)
        if float(profile.max()) < 4.5:
            return default_x
        return float(x0 + int(np.argmax(profile)))

    left_edge_x = _find_seam_x(cx - fw * 0.54, cx - fw * 0.18, cx - fw * 0.34)
    right_edge_x = _find_seam_x(cx + fw * 0.18, cx + fw * 0.54, cx + fw * 0.34)
    placket_x = cx - fw * 0.03

    makhi_left = [
        _pt_norm(cx - c_in_x * 1.30, chest_y_top, w, h),
        _pt_norm(left_edge_x, chest_y_mid, w, h),
        _pt_norm(left_edge_x - fw * 0.02, chest_y_end, w, h),
    ]
    makhi_right = [
        _pt_norm(cx + c_in_x * 1.30, chest_y_top, w, h),
        _pt_norm(right_edge_x, chest_y_mid, w, h),
        _pt_norm(right_edge_x + fw * 0.02, chest_y_end, w, h),
    ]
    makhi_placket = [
        _pt_norm(placket_x, chest_y_top - collar_h * 0.18, w, h),
        _pt_norm(placket_x, (chest_y_top + placket_y_end) * 0.5, w, h),
        _pt_norm(placket_x, placket_y_end, w, h),
    ]

    # 4. Sleeve cuffs: find exact white-sleeve-above-skin-hand wrist boundary on left & right!
    garment = _segment_garment_blob(rgb, cx, collar_bot_y + fh * 0.35, int(max(0, collar_top_y - fh * 0.2)))
    ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    skin_mask = ((ycrcb[:, :, 1] >= 133) & (ycrcb[:, :, 1] <= 176) & (ycrcb[:, :, 2] >= 77) & (ycrcb[:, :, 2] <= 129)).astype(np.uint8)
    skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    cuff_h = max(14.0, fh * 0.26)
    cuff_default_w = max(24.0, fw * 0.60)

    def _sleeve_cuff_quad(side: str) -> tuple[list[list[float]], list[list[float]]]:
        sign = -1.0 if side == "left" else 1.0
        y_lo = int(max(0, fy + fh * 2.8))
        y_hi = int(min(h - 20, fy + fh * 5.6))
        if side == "left":
            x_lo = int(max(0, cx - fw * 2.8))
            x_hi = int(max(1, cx - fw * 0.95))
        else:
            x_lo = int(min(w - 1, cx + fw * 0.95))
            x_hi = int(min(w, cx + fw * 2.8))

        hcx = cx + sign * fw * 1.52
        bot_y = fy + fh * 4.25
        half = cuff_default_w * 0.5

        if x_hi > x_lo + 12 and y_hi > y_lo + 20:
            # Find wrist transitions: pixel where white sleeve is directly above (y-18..y-3) and skin hand below (y+3..y+28)
            best_score = 0.0
            best_pos = None
            step = max(2, int(fw * 0.06))
            for ty in range(y_lo + 20, y_hi - 25, step):
                # Score each X column in ROI for white-above + skin-below
                g_above = garment[ty - 20:ty - 2, x_lo:x_hi].mean(axis=0) / 255.0
                s_below = skin_mask[ty + 3:ty + 28, x_lo:x_hi].mean(axis=0)
                col_score = g_above * s_below
                # Smooth horizontally over hand width (~0.4*fw)
                kw = max(5, int(fw * 0.35) | 1)
                smooth = cv2.blur(col_score.astype(np.float32)[None, :], (kw, 1))[0]
                peak_idx = int(np.argmax(smooth))
                peak_val = float(smooth[peak_idx])
                if peak_val > best_score and peak_val > 0.14:
                    best_score = peak_val
                    best_pos = (x_lo + peak_idx, ty)

            if best_pos is not None:
                wx, wy = best_pos
                bot_y = float(wy)
                # Measure exact white sleeve width just above the wrist (ty - cuff_h*0.55)
                probe_y = int(np.clip(bot_y - cuff_h * 0.50, 0, h - 1))
                p_x0 = max(0, int(wx - cuff_default_w * 0.95))
                p_x1 = min(w, int(wx + cuff_default_w * 0.95))
                # Find contiguous white garment run around wx
                g_row = garment[probe_y, p_x0:p_x1] > 0
                rel_wx = wx - p_x0
                if len(g_row) > 6 and 0 <= rel_wx < len(g_row):
                    # Expand left & right from nearest white pixel to rel_wx
                    nz = np.where(g_row)[0]
                    if len(nz) > 8:
                        seed = int(nz[np.argmin(np.abs(nz - rel_wx))])
                        lx, rx = seed, seed
                        while lx > 0 and g_row[lx - 1]:
                            lx -= 1
                        while rx < len(g_row) - 1 and g_row[rx + 1]:
                            rx += 1
                        if (rx - lx) >= fw * 0.25:
                            sleeve_w = min(fw * 0.76, float(rx - lx))
                            # Anchor center near wrist wx so sleeve never spills onto adjacent torso cloth
                            raw_cx = float(p_x0 + (lx + rx) * 0.5)
                            if abs(raw_cx - wx) > fw * 0.28:
                                hcx = float(wx)
                                half = min(fw * 0.36, cuff_default_w * 0.50)
                            else:
                                hcx = raw_cx
                                half = sleeve_w * 0.49
                        else:
                            hcx = float(wx)
                    else:
                        hcx = float(wx)
                else:
                    hcx = float(wx)

        top_y = bot_y - cuff_h
        quad = [
            _pt_norm(hcx - half, top_y, w, h),
            _pt_norm(hcx + half, top_y, w, h),
            _pt_norm(hcx + half * 1.02, bot_y, w, h),
            _pt_norm(hcx - half * 1.02, bot_y, w, h),
        ]
        makhi_line = [
            _pt_norm(hcx - half * 1.02, bot_y + cuff_h * 0.06, w, h),
            _pt_norm(hcx + half * 1.02, bot_y + cuff_h * 0.06, w, h),
        ]
        return quad, makhi_line

    cuff_left, makhi_cuff_left = _sleeve_cuff_quad("left")
    cuff_right, makhi_cuff_right = _sleeve_cuff_quad("right")

    return {
        "collar_left": collar_left,
        "collar_right": collar_right,
        "cuff_left": cuff_left,
        "cuff_right": cuff_right,
        "makhi_left": makhi_left,
        "makhi_right": makhi_right,
        "makhi_placket": makhi_placket,
        "makhi_cuff_left": makhi_cuff_left,
        "makhi_cuff_right": makhi_cuff_right,
        "makhi_width": 0.0052,
        "calibrated": False,
    }


def _detect_back_zones(rgb: np.ndarray, gray: np.ndarray) -> dict[str, Any]:
    """Detect back standing collar and centered upright back paan anchored to the dark head/neck silhouette."""
    h, w = rgb.shape[:2]

    # Exclude any dark vertical screenshot pillarboxes on left/right edges
    col_lum = gray.mean(axis=0)
    vx_idx = np.where(col_lum > 24)[0]
    vx0 = int(vx_idx[0]) if len(vx_idx) > 10 else 0
    vx1 = int(vx_idx[-1]) + 1 if len(vx_idx) > 10 else w
    vw = max(1, vx1 - vx0)

    # 1. Locate the dark back-of-head / hair / neck blob in upper-center zone (immune to wall lighting gradients!)
    search_x0 = vx0 + int(vw * 0.22)
    search_x1 = vx0 + int(vw * 0.78)
    search_y0 = int(h * 0.01)
    search_y1 = int(h * 0.42)

    roi_g = gray[search_y0:search_y1, search_x0:search_x1]
    dark = (roi_g < 105).astype(np.uint8) * 255
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    n, labels, stats, _ = cv2.connectedComponentsWithStats(dark, 8)
    head_box = None
    if n > 1:
        # Prefer the largest dark component near the horizontal center
        best_score = -1.0
        mid_x = (search_x1 - search_x0) * 0.5
        for lb in range(1, n):
            area = float(stats[lb, cv2.CC_STAT_AREA])
            if area < (vw * h * 0.002):
                continue
            bx = float(stats[lb, cv2.CC_STAT_LEFT])
            by = float(stats[lb, cv2.CC_STAT_TOP])
            bw = float(stats[lb, cv2.CC_STAT_WIDTH])
            bh = float(stats[lb, cv2.CC_STAT_HEIGHT])
            bcx = bx + bw * 0.5
            center_pen = 1.0 - min(0.8, abs(bcx - mid_x) / max(1.0, vw * 0.5))
            score = area * center_pen
            if score > best_score:
                best_score = score
                head_box = (search_x0 + bx, search_y0 + by, bw, bh)

    if head_box is not None:
        hx, hy, hw, hh = head_box
        cx = hx + hw * 0.5
        # Scan right along center cx below head dark region to find exact top of bright white back garment/collar
        neck_bot_y = hy + hh
        # Refine collar_top_y: on a plain dressed back photo, white collar starts right at neck_bot_y
        collar_w = hw * 0.90
        collar_h = max(14.0, hw * 0.24)
        # Collar sits right at the base of the dark neck/hair (beard sides extend slightly lower)
        collar_top_y = neck_bot_y - collar_h * 0.58
        collar_bot_y = collar_top_y + collar_h
        shoulder_w = hw * 2.85
    else:
        cx = vx0 + vw * 0.50
        shoulder_w = vw * 0.42
        collar_w = shoulder_w * 0.30
        collar_h = max(14.0, collar_w * 0.25)
        collar_top_y = h * 0.17
        collar_bot_y = collar_top_y + collar_h

    back_collar = [
        _pt_norm(cx - collar_w * 0.46, collar_top_y + collar_h * 0.06, w, h),
        _pt_norm(cx + collar_w * 0.46, collar_top_y + collar_h * 0.06, w, h),
        _pt_norm(cx + collar_w * 0.53, collar_bot_y, w, h),
        _pt_norm(cx - collar_w * 0.53, collar_bot_y, w, h),
    ]

    # Back Paan box: centered neatly on upper back between shoulder blades, right below shoulder yoke
    paan_w = max(36.0, shoulder_w * 0.24)
    paan_h = paan_w * 1.10
    paan_cy = collar_bot_y + shoulder_w * 0.36

    back_paan = [
        round(_clamp01(cx / w), 4),
        round(_clamp01(paan_cy / h), 4),
        round(_clamp01(paan_w / w), 4),
        round(_clamp01(paan_h / h), 4),
    ]

    makhi_collar = [
        _pt_norm(cx - collar_w * 0.48, collar_top_y + collar_h * 0.04, w, h),
        _pt_norm(cx + collar_w * 0.48, collar_top_y + collar_h * 0.04, w, h),
    ]

    return {
        "back_collar": back_collar,
        "back_paan": back_paan,
        "makhi_collar": makhi_collar,
        "makhi_width": 0.0050,
        "calibrated": False,
    }


def zones_to_zoom_anchors(zones: dict[str, Any], view: str) -> dict[str, dict[str, float]]:
    """Derive crisp zoom focal points directly from garment zones."""
    if view == "back":
        bp = zones.get("back_paan") or [0.5, 0.30, 0.14, 0.16]
        bc = zones.get("back_collar") or [[0.43, 0.18], [0.57, 0.18], [0.57, 0.22], [0.43, 0.22]]
        bc_y = sum(p[1] for p in bc) / max(1, len(bc))
        return {
            "embroidery": {"x": round(float(bp[0]), 3), "y": round(float((bp[1] + bc_y) * 0.5), 3), "scale": 2.45},
            "makhi": {"x": round(float(bp[0]), 3), "y": round(float(bc_y), 3), "scale": 2.65},
        }

    cl = zones.get("collar_left") or [[0.42, 0.18], [0.48, 0.18], [0.48, 0.22], [0.42, 0.22]]
    cr = zones.get("collar_right") or [[0.52, 0.18], [0.58, 0.18], [0.58, 0.22], [0.52, 0.22]]
    col_x = sum(p[0] for p in cl + cr) / max(1, len(cl) + len(cr))
    col_y = sum(p[1] for p in cl + cr) / max(1, len(cl) + len(cr))

    ml = zones.get("makhi_left") or [[0.45, 0.22], [0.45, 0.38]]
    mr = zones.get("makhi_right") or [[0.55, 0.22], [0.55, 0.38]]
    mk_x = sum(p[0] for p in ml + mr) / max(1, len(ml) + len(mr))
    mk_y = sum(p[1] for p in ml + mr) / max(1, len(ml) + len(mr))

    return {
        "embroidery": {"x": round(float(col_x), 3), "y": round(float(col_y), 3), "scale": 2.65},
        "makhi": {"x": round(float(mk_x), 3), "y": round(float(mk_y), 3), "scale": 2.40},
    }


# ---------------------------------------------------------------------------
# 3. Photorealistic Local Compositing (Embroidery Strip, Upright Paan, Makhi)
# ---------------------------------------------------------------------------

def _hex_to_bgr(hex_color: str) -> np.ndarray:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return np.array([b, g, r], dtype=np.float32)


def _compute_garment_shading(base_bgr: np.ndarray) -> np.ndarray:
    """Compute relative luminance map (around 1.0 on lit white cloth, <1.0 in folds/shadows)."""
    gray = cv2.cvtColor(base_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape
    torso = gray[int(h * 0.15):int(h * 0.78), int(w * 0.22):int(w * 0.78)]
    ref = float(np.percentile(torso, 88)) if torso.size else 220.0
    ref = max(120.0, min(250.0, ref))
    smooth = cv2.GaussianBlur(gray, (5, 5), 0)
    return np.clip(smooth / ref, 0.58, 1.08)


def _blend_bgra_with_shading(
    canvas_bgr: np.ndarray,
    shading: np.ndarray,
    patch_bgra: np.ndarray,
    x0: int,
    y0: int,
    opacity: float = 0.96,
) -> None:
    """Alpha-blend BGRA patch into canvas_bgr at (x0, y0) with cloth fold shading transfer."""
    ph, pw = patch_bgra.shape[:2]
    H, W = canvas_bgr.shape[:2]
    cx0, cy0 = max(0, x0), max(0, y0)
    cx1, cy1 = min(W, x0 + pw), min(H, y0 + ph)
    if cx1 <= cx0 or cy1 <= cy0:
        return

    px0, py0 = cx0 - x0, cy0 - y0
    px1, py1 = px0 + (cx1 - cx0), py0 + (cy1 - cy0)

    p = patch_bgra[py0:py1, px0:px1]
    a = (p[:, :, 3:4].astype(np.float32) / 255.0) * opacity
    if not np.any(a > 0.005):
        return

    sh = shading[cy0:cy1, cx0:cx1, None]
    fg = np.clip(p[:, :, :3].astype(np.float32) * sh, 0, 255)
    roi = canvas_bgr[cy0:cy1, cx0:cx1].astype(np.float32)

    shadow_a = cv2.GaussianBlur(a[:, :, 0], (5, 5), 0)
    shadow_ring = np.clip(shadow_a - a[:, :, 0], 0.0, 1.0)[:, :, None] * 0.20
    roi = roi * (1.0 - shadow_ring)

    blended = roi * (1.0 - a) + fg * a
    canvas_bgr[cy0:cy1, cx0:cx1] = np.clip(blended, 0, 255).astype(np.uint8)


def _warp_strip_to_quad(
    canvas_bgr: np.ndarray,
    shading: np.ndarray,
    strip_bgra: np.ndarray,
    quad_norm: list[list[float]],
    arch: float = 0.0,
) -> None:
    """Warp a repeating horizontal embroidery strip seamlessly onto a 4-corner quad (with optional curve)."""
    if not quad_norm or len(quad_norm) != 4:
        return
    H, W = canvas_bgr.shape[:2]
    dst = np.array([[p[0] * W, p[1] * H] for p in quad_norm], dtype=np.float32)

    top_len = float(np.linalg.norm(dst[1] - dst[0]))
    bot_len = float(np.linalg.norm(dst[2] - dst[3]))
    left_len = float(np.linalg.norm(dst[3] - dst[0]))
    right_len = float(np.linalg.norm(dst[2] - dst[1]))
    qw = max(4.0, (top_len + bot_len) * 0.5)
    qh = max(4.0, (left_len + right_len) * 0.5)

    sh, sw = strip_bgra.shape[:2]
    unit_w = max(8.0, sw * (qh / max(1.0, float(sh))))
    reps = max(1, int(math.ceil(qw / unit_w)))

    if reps > 1:
        tiled = np.tile(strip_bgra, (1, reps, 1))
        need_src_w = int(min(tiled.shape[1], max(8, round(qw * (sh / qh)))))
        src_strip = tiled[:, :need_src_w]
    else:
        need_src_w = int(min(sw, max(8, round(qw * (sh / qh)))))
        x_start = max(0, (sw - need_src_w) // 2)
        src_strip = strip_bgra[:, x_start:x_start + need_src_w]

    n_seg = 6 if abs(arch) > 0.001 else 1
    src_h, src_w = src_strip.shape[:2]

    for i in range(n_seg):
        t0 = i / n_seg
        t1 = (i + 1) / n_seg

        def _interp(p_a: np.ndarray, p_b: np.ndarray, t: float) -> np.ndarray:
            pt = p_a * (1.0 - t) + p_b * t
            if abs(arch) > 0.001:
                pt = pt.copy()
                pt[1] += arch * qh * (4.0 * t * (1.0 - t))
            return pt

        q_sub = np.array([
            _interp(dst[0], dst[1], t0),
            _interp(dst[0], dst[1], t1),
            _interp(dst[3], dst[2], t1),
            _interp(dst[3], dst[2], t0),
        ], dtype=np.float32)

        sx0 = t0 * (src_w - 1)
        sx1 = t1 * (src_w - 1)
        src_pts = np.array([[sx0, 0], [sx1, 0], [sx1, src_h - 1], [sx0, src_h - 1]], dtype=np.float32)

        x0 = max(0, int(math.floor(float(q_sub[:, 0].min()))) - 2)
        y0 = max(0, int(math.floor(float(q_sub[:, 1].min()))) - 2)
        x1 = min(W, int(math.ceil(float(q_sub[:, 0].max()))) + 3)
        y1 = min(H, int(math.ceil(float(q_sub[:, 1].max()))) + 3)
        if x1 <= x0 or y1 <= y0:
            continue

        q_local = q_sub - np.array([x0, y0], dtype=np.float32)
        M = cv2.getPerspectiveTransform(src_pts, q_local)
        warped = cv2.warpPerspective(
            src_strip,
            M,
            (x1 - x0, y1 - y0),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0),
        )
        _blend_bgra_with_shading(canvas_bgr, shading, warped, x0, y0, opacity=0.95)


def _stamp_paan_to_box(
    canvas_bgr: np.ndarray,
    shading: np.ndarray,
    paan_bgra: np.ndarray,
    box_norm: list[float],
) -> None:
    """Composite upright heart/paan motif centered in box_norm=[cx, cy, w, h] with natural aspect ratio."""
    if not box_norm or len(box_norm) != 4:
        return
    H, W = canvas_bgr.shape[:2]
    cx, cy, bw, bh = box_norm
    target_w = max(12, int(round(bw * W)))
    target_h = max(12, int(round(bh * H)))

    ph, pw = paan_bgra.shape[:2]
    scale = min(target_w / max(1, pw), target_h / max(1, ph))
    nw = max(8, int(round(pw * scale)))
    nh = max(8, int(round(ph * scale)))

    resized = cv2.resize(paan_bgra, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC)
    x0 = int(round(cx * W - nw * 0.5))
    y0 = int(round(cy * H - nh * 0.5))
    _blend_bgra_with_shading(canvas_bgr, shading, resized, x0, y0, opacity=0.96)


def _build_makhi_stitch_tile(hex_color: str, thickness_px: int) -> np.ndarray:
    """Synthesize a crisp, authentic hand-stitched Bohra Makhi scalloped/beaded trim tile (BGRA)."""
    bgr = _hex_to_bgr(hex_color)
    th = max(8, thickness_px * 2)
    tw = max(16, int(round(th * 2.2)))
    tile = np.zeros((th, tw, 4), dtype=np.float32)

    ys, xs = np.mgrid[0:th, 0:tw].astype(np.float32)
    u = xs / tw
    v = (ys - th * 0.5) / (th * 0.5)

    scallop_top = 0.42 + 0.48 * np.abs(np.sin(u * math.pi * 2.0)) ** 0.75
    scallop_bot = 0.42 + 0.48 * np.abs(np.cos(u * math.pi * 2.0)) ** 0.75
    inside = (v >= -scallop_top) & (v <= scallop_bot)

    edge_dist = np.minimum(v + scallop_top, scallop_bot - v)
    alpha = np.clip(edge_dist * 3.2, 0.0, 1.0)
    alpha = np.where(inside, alpha, 0.0)

    twist = 0.88 + 0.16 * np.sin((u * 4.0 + v * 1.4) * math.pi * 2.0)
    ridge = 0.78 + 0.30 * np.clip(1.0 - (v * v), 0.0, 1.0)
    pin = 0.86 + 0.14 * np.cos(u * math.pi * 4.0)
    lum_mod = twist * ridge * pin

    col = bgr[None, None, :] * lum_mod[:, :, None]
    spec = np.clip((ridge - 0.96) * 2.5, 0.0, 1.0)[:, :, None] * 26.0
    col = np.clip(col + spec, 0, 255)

    tile[:, :, :3] = col
    tile[:, :, 3] = alpha * 248.0
    tile_u8 = np.clip(tile, 0, 255).astype(np.uint8)
    return cv2.resize(tile_u8, (max(8, tw // 2), max(4, th // 2)), interpolation=cv2.INTER_AREA)


def _stamp_makhi_polyline(
    canvas_bgr: np.ndarray,
    shading: np.ndarray,
    pts_norm: list[list[float]],
    hex_color: str,
    width_px: float,
) -> None:
    """Render realistic scalloped Makhi stitching seamlessly along a normalized polyline."""
    if not pts_norm or len(pts_norm) < 2:
        return
    H, W = canvas_bgr.shape[:2]
    pts = np.array([[p[0] * W, p[1] * H] for p in pts_norm], dtype=np.float32)

    if len(pts) >= 3:
        dense = []
        for i in range(len(pts) - 1):
            p0 = pts[max(0, i - 1)]
            p1 = pts[i]
            p2 = pts[i + 1]
            p3 = pts[min(len(pts) - 1, i + 2)]
            seg_len = float(np.linalg.norm(p2 - p1))
            steps = max(2, int(seg_len / 14.0))
            for s in range(steps):
                t = s / steps
                t2, t3 = t * t, t * t * t
                q = 0.5 * (
                    (2 * p1)
                    + (-p0 + p2) * t
                    + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                    + (-p0 + 3 * p1 - 3 * p2 + p3) * t3
                )
                dense.append(q)
        dense.append(pts[-1])
        pts = np.array(dense, dtype=np.float32)

    thickness = max(3, int(round(width_px)))
    tile = _build_makhi_stitch_tile(hex_color, thickness)
    th, tw = tile.shape[:2]

    seg_lens = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    if float(cum[-1]) < 2.0:
        return

    for i, length in enumerate(seg_lens):
        if length < 0.8:
            continue
        p0, p1 = pts[i], pts[i + 1]
        v = (p1 - p0) / length
        n = np.array([-v[1], v[0]], dtype=np.float32) * (thickness * 0.5)

        ll = max(2, int(math.ceil(length)) + 1)
        xs = (np.floor(np.arange(ll) + cum[i]).astype(np.int32)) % tw
        strip_patch = tile[:, xs]

        src = np.float32([[0, 0], [ll - 1, 0], [0, th - 1]])
        dst = np.float32([p0 - n, p1 - n, p0 + n])
        M = cv2.getAffineTransform(src, dst)

        x0 = max(0, int(math.floor(min(p0[0], p1[0]) - thickness - 2)))
        x1 = min(W, int(math.ceil(max(p0[0], p1[0]) + thickness + 2)))
        y0 = max(0, int(math.floor(min(p0[1], p1[1]) - thickness - 2)))
        y1 = min(H, int(math.ceil(max(p0[1], p1[1]) + thickness + 2)))
        if x1 <= x0 or y1 <= y0:
            continue

        M[:, 2] -= [x0, y0]
        warped = cv2.warpAffine(
            strip_patch,
            M,
            (x1 - x0, y1 - y0),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0),
        )
        _blend_bgra_with_shading(canvas_bgr, shading, warped, x0, y0, opacity=0.95)


def render_local_customization(
    base_img: Image.Image,
    view: str,
    zones: dict[str, Any],
    strip_path: Optional[Path] = None,
    paan_path: Optional[Path] = None,
    makhi_color: Optional[str] = None,
    emb_placement: str = "both",
) -> Image.Image:
    """Apply Embroidery design and Makhi color locally with ZERO API calls (<80ms)."""
    rgb = np.asarray(base_img.convert("RGB"))
    canvas = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    H, W = canvas.shape[:2]
    shading = _compute_garment_shading(canvas)

    strip_bgra: Optional[np.ndarray] = None
    if strip_path and strip_path.is_file():
        s_im = cv2.imread(str(strip_path), cv2.IMREAD_UNCHANGED)
        if s_im is not None:
            if s_im.ndim == 3 and s_im.shape[2] == 3:
                s_im = cv2.cvtColor(s_im, cv2.COLOR_BGR2BGRA)
            strip_bgra = s_im

    paan_bgra: Optional[np.ndarray] = None
    if paan_path and paan_path.is_file():
        p_im = cv2.imread(str(paan_path), cv2.IMREAD_UNCHANGED)
        if p_im is not None:
            if p_im.ndim == 3 and p_im.shape[2] == 3:
                p_im = cv2.cvtColor(p_im, cv2.COLOR_BGR2BGRA)
            paan_bgra = p_im

    width_px = max(3.0, float(zones.get("makhi_width", 0.0052)) * W)

    if view == "front":
        if strip_bgra is not None and emb_placement in ("both", "front"):
            if zones.get("collar_left"):
                _warp_strip_to_quad(canvas, shading, strip_bgra, zones["collar_left"], arch=0.06)
            if zones.get("collar_right"):
                _warp_strip_to_quad(canvas, shading, strip_bgra, zones["collar_right"], arch=0.06)
            if zones.get("cuff_left"):
                _warp_strip_to_quad(canvas, shading, strip_bgra, zones["cuff_left"], arch=0.04)
            if zones.get("cuff_right"):
                _warp_strip_to_quad(canvas, shading, strip_bgra, zones["cuff_right"], arch=0.04)

        if makhi_color:
            for key in ("makhi_left", "makhi_right", "makhi_placket"):
                if zones.get(key):
                    _stamp_makhi_polyline(canvas, shading, zones[key], makhi_color, width_px)
            for key in ("makhi_cuff_left", "makhi_cuff_right"):
                if zones.get(key):
                    _stamp_makhi_polyline(canvas, shading, zones[key], makhi_color, max(2.5, width_px * 0.78))
    else:
        if emb_placement in ("both", "back"):
            if strip_bgra is not None and zones.get("back_collar"):
                _warp_strip_to_quad(canvas, shading, strip_bgra, zones["back_collar"], arch=-0.08)
            if paan_bgra is not None and zones.get("back_paan"):
                _stamp_paan_to_box(canvas, shading, paan_bgra, zones["back_paan"])
            if strip_bgra is not None:
                if zones.get("cuff_left"):
                    _warp_strip_to_quad(canvas, shading, strip_bgra, zones["cuff_left"], arch=0.04)
                if zones.get("cuff_right"):
                    _warp_strip_to_quad(canvas, shading, strip_bgra, zones["cuff_right"], arch=0.04)

        if makhi_color and zones.get("makhi_collar"):
            _stamp_makhi_polyline(canvas, shading, zones["makhi_collar"], makhi_color, max(2.5, width_px * 0.85))

    out_rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    return Image.fromarray(out_rgb)

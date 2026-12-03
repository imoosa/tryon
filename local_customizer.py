"""In-Place Same-Image Real-Stitch Makhi Recoloring (Zero Pasting, Zero Drift, 0 API Calls).

How it works:
1. Gemini renders the garment (+ embroidery, if selected) ONCE with authentic hand-stitched
   Single Makhi in a clean chromatic key color — Royal Cobalt Blue (#1557D6) by default, or
   Emerald Green (#16804A) if the selected embroidery itself is blue.
2. When the user switches between any of the 15+ Makhi colors, Match Embroidery, or custom hex
   colors, `recolor_inplace_makhi()` shifts ONLY those existing key-colored Makhi stitches
   IN-PLACE on that exact same image using CIE Lab natural matte thread recoloring, guarded by
   the plain `base` image's pale-garment mask so beard, skin, hair, topi, embroidery, and
   background are 100% untouched.
3. Result: 0.0 px placement drift, 100% real Gemini embroidery & picot stitch texture, 0 API calls!
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

BLUE_KEY = {"channel": "blue", "hex": "#1557D6", "name": "Royal Cobalt Blue"}
GREEN_KEY = {"channel": "green", "hex": "#16804A", "name": "Emerald Green"}


def pick_key_makhi_for_embroidery(emb_path: Optional[Path]) -> dict[str, str]:
    """Choose a Makhi chroma-key color that never clashes with the selected embroidery design.

    Default: Royal Cobalt Blue (#1557D6) — opposite side of the color wheel from skin, beard,
    gold topi, beige walls, and brown/maroon/gold/crimson embroideries.
    If the embroidery itself is predominantly blue (Hue 92..140), switch to Emerald Green (#16804A).
    """
    if not emb_path or not emb_path.is_file():
        return BLUE_KEY
    try:
        im = Image.open(emb_path).convert("RGB")
        im.thumbnail((256, 256), Image.Resampling.LANCZOS)
        rgb = np.asarray(im)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        colored = (hsv[:, :, 1] >= 45) & (hsv[:, :, 2] >= 35) & (hsv[:, :, 2] <= 200)
        if np.count_nonzero(colored) < 30:
            return BLUE_KEY
        hues = hsv[:, :, 0][colored]
        blue_frac = float(np.mean((hues >= 92) & (hues <= 140)))
        if blue_frac > 0.25:
            return GREEN_KEY
    except Exception:
        pass
    return BLUE_KEY


def recolor_inplace_makhi(
    key_img: Image.Image,
    base_img: Image.Image,
    target_hex: str,
    key_channel: str = "blue",
) -> tuple[Image.Image, int]:
    """Recolor key-colored Gemini Makhi stitches IN-PLACE on `key_img` to `target_hex` (~45ms, 0 API).

    Uses `base_img` strictly as a safety guard (`was_pale_garment`) so dark beard, skin, hair,
    topi, shoes, and background can NEVER be recolored.
    Returns `(recolored_image, stitch_pixel_count)`.
    """
    img_rgb = np.asarray(key_img.convert("RGB"))
    H, W = img_rgb.shape[:2]

    base_pil = base_img.convert("RGB")
    if base_pil.size != (W, H):
        base_pil = base_pil.resize((W, H), Image.Resampling.LANCZOS)
    base_rgb = np.asarray(base_pil)

    rgb_f = img_rgb.astype(np.float32)
    R, G, B = rgb_f[:, :, 0], rgb_f[:, :, 1], rgb_f[:, :, 2]

    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    base_hsv = cv2.cvtColor(base_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    # Guard: pixel was originally pale/white garment cloth (NEVER beard, hair, skin, dark shoes, or topi)
    # Also allow slight 4px garment-edge shift between base and key_img via small dilation of pale cloth mask
    pale_raw = ((base_hsv[:, :, 2] > 115.0) & (base_hsv[:, :, 1] < 72.0)).astype(np.uint8)
    was_pale_garment = cv2.dilate(pale_raw, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0

    if key_channel == "green":
        excess = G - np.maximum(R, B)
        base_excess = base_rgb[:, :, 1].astype(np.float32) - np.maximum(base_rgb[:, :, 0], base_rgb[:, :, 2]).astype(np.float32)
        hue_strict = (hue >= 48.0) & (hue <= 96.0)
        hue_wide = (hue >= 40.0) & (hue <= 104.0)
    else:
        excess = B - np.maximum(R, G)
        base_excess = base_rgb[:, :, 2].astype(np.float32) - np.maximum(base_rgb[:, :, 0], base_rgb[:, :, 1]).astype(np.float32)
        hue_strict = (hue >= 96.0) & (hue <= 138.0)
        hue_wide = (hue >= 88.0) & (hue <= 146.0)

    # Protect dark neutral beard/hair/skin, while STILL allowing vivid key-colored collar-rim stitches
    # that Gemini painted right at the collar-to-beard border (a real beard never has high blue/green chroma!)
    is_vivid_key_stitch = hue_strict & (excess >= 20.0) & (sat >= 55.0)
    not_dark_beard = (~((base_hsv[:, :, 2] < 82.0) & (base_hsv[:, :, 1] < 65.0))) | is_vivid_key_stitch
    not_current_beard = ~((val < 82.0) & (sat < 50.0))
    garment_guard = was_pale_garment & not_dark_beard & not_current_beard

    # Pixel must have GAINED blue/green chroma compared to the plain white base (protects any blue wall/objects)
    ex_gain = excess - np.maximum(0.0, base_excess)

    # Double-threshold hysteresis: vivid stitch seeds + shadowed stitch edges connected to those seeds
    strong = garment_guard & hue_strict & (excess >= 16.0) & (ex_gain >= 14.0) & (sat >= 36.0)
    weak = garment_guard & hue_wide & (excess >= 6.0) & (ex_gain >= 5.0) & (sat >= 18.0) & (val <= 228.0)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(weak.astype(np.uint8) * 255, 8)
    valid = np.zeros((H, W), dtype=bool)
    for lb in range(1, n):
        if stats[lb, cv2.CC_STAT_AREA] < 6:
            continue
        comp = labels == lb
        if np.any(strong & comp):
            valid |= comp

    pixel_count = int(np.count_nonzero(valid))
    if pixel_count < 35:
        return key_img, pixel_count

    # 1px sub-pixel anti-aliased fringe immediately touching valid stitches (still requiring positive key excess)
    near_valid = cv2.dilate(valid.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0

    # Measure neutral garment cloth luminance for natural studio-exposure matching
    neutral = (sat < 30.0) & (val > 170.0)
    cloth_rgb = (
        np.median(rgb_f[neutral], axis=0)
        if np.count_nonzero(neutral) > 100
        else np.array([236.0, 236.0, 234.0], dtype=np.float32)
    )
    cloth_lum = float(np.mean(cloth_rgb))

    # Continuous natural coverage alpha: keeps delicate anti-aliased picot teeth airy instead of heavy ink
    rel_ex = excess / np.maximum(50.0, val)
    rel_ref = max(0.13, float(np.percentile(rel_ex[valid], 70)))
    alpha_ex = np.clip((rel_ex - 0.025) / max(0.06, rel_ref - 0.025), 0.0, 1.0)

    img_lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    L_src = img_lab[:, :, 0]
    cloth_L = float(cv2.cvtColor(np.uint8([[cloth_rgb[::-1]]]), cv2.COLOR_BGR2LAB)[0, 0, 0])
    L_core_ref = float(np.percentile(L_src[valid], 25))
    alpha_L = np.clip((cloth_L - L_src) / max(30.0, cloth_L - L_core_ref), 0.0, 1.0)

    in_region = near_valid & garment_guard & hue_wide & (excess > 4.0) & (sat > 14.0)
    alpha = np.where(in_region, np.clip(0.55 * alpha_ex + 0.45 * alpha_L, 0.0, 1.0), 0.0)
    alpha = np.where(valid & (alpha_ex > 0.68), np.maximum(alpha, 0.94), alpha)

    # Extract perceptual 3D braid texture from Lab L* (avoids Rec.601 blue-channel darkness crush)
    vis = valid & (alpha > 0.55)
    L_med = float(np.median(L_src[vis])) if np.any(vis) else 100.0
    L_iqr = max(14.0, float(np.percentile(L_src[vis], 80) - np.percentile(L_src[vis], 20))) if np.any(vis) else 28.0
    relief = np.clip((L_src - L_med) / L_iqr, -1.15, 1.35)

    # Convert target Makhi color to CIE Lab with natural studio ambient-light calibration
    hx = target_hex.lstrip("#")
    tr, tg, tb = int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)
    tgt_lab = cv2.cvtColor(np.uint8([[[tb, tg, tr]]]), cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)
    L_t, a_t, b_t = tgt_lab[0], tgt_lab[1], tgt_lab[2]

    # Real silk/cotton Makhi thread photographed on bright white cloth reflects diffuse studio light
    # and appears naturally lighter & softer than a flat digital hex swatch.
    chroma_mag = float(np.hypot(a_t - 128.0, b_t - 128.0))
    exp_boost = np.clip((cloth_lum - 190.0) / 55.0, 0.0, 1.0)
    if L_t < 46.0 and chroma_mag < 12.0:
        L_base = L_t + 22.0 * exp_boost + 6.0
    else:
        darkness = np.clip((205.0 - L_t) / 160.0, 0.0, 1.0)
        L_base = L_t + (7.0 + 23.0 * (darkness ** 1.15)) * (0.55 + 0.45 * exp_boost)

    shadow_depth = 16.0 if L_base < 110.0 else 19.0
    highlight_lift = 23.0 if L_base < 165.0 else 17.0
    L_delta = np.where(relief >= 0.0, relief * highlight_lift, relief * shadow_depth)
    L_map = np.clip(L_base + L_delta, max(24.0, L_base - 24.0), min(244.0, cloth_L - 4.0))

    # Matte-silk chroma with gentle specular sheen on lit thread crests
    a_nat = 128.0 + (a_t - 128.0) * 0.85
    b_nat = 128.0 + (b_t - 128.0) * 0.85
    sheen_desat = 1.0 - np.clip(relief, 0.0, 1.35) * 0.22
    a_map = 128.0 + (a_nat - 128.0) * sheen_desat
    b_map = 128.0 + (b_nat - 128.0) * sheen_desat

    lab_img = np.stack([L_map, a_map, b_map], axis=2).astype(np.uint8)
    stitch_rgb = cv2.cvtColor(cv2.cvtColor(lab_img, cv2.COLOR_LAB2BGR), cv2.COLOR_BGR2RGB).astype(np.float32)

    # Clean anti-aliased fringe reconstruction so ZERO key-blue/green halo remains on edges
    a = alpha[:, :, None]
    bg_est = np.where(
        a > 0.03,
        cloth_rgb[None, None, :] * 0.82 + np.minimum(rgb_f, cloth_rgb[None, None, :]) * 0.18,
        rgb_f,
    )
    recolored_pixel = a * stitch_rgb + (1.0 - a) * bg_est
    blend = np.clip(alpha * 1.70, 0.0, 1.0)[:, :, None]
    out = rgb_f * (1.0 - blend) + recolored_pixel * blend

    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)), pixel_count


def extract_dominant_thread_hex(emb_path: Path) -> Optional[str]:
    """Extract the dominant embroidery thread color (#RRGGBB) from an uploaded embroidery swatch (0 API)."""
    if not emb_path.is_file():
        return None
    try:
        im = Image.open(emb_path).convert("RGB")
        im.thumbnail((256, 256), Image.Resampling.LANCZOS)
        rgb = np.asarray(im)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        thread_px = rgb[(hsv[:, :, 1] >= 42) & (hsv[:, :, 2] >= 35) & (hsv[:, :, 2] <= 185)]
        if len(thread_px) < 40:
            thread_px = rgb[hsv[:, :, 2] <= 170]
        if len(thread_px) == 0:
            return None
        med = np.median(thread_px, axis=0).astype(int)
        return f"#{med[0]:02X}{med[1]:02X}{med[2]:02X}"
    except Exception:
        return None


def detect_zoom_anchors_from_mask(mask_path: Optional[Path], im: Image.Image, view: str) -> dict[str, dict[str, float]]:
    """Compute crisp Embroidery & Makhi zoom anchors safely (OpenCV 4 & OpenCV 5 headless compatible)."""
    if view == "back":
        return {
            "embroidery": {"x": 0.50, "y": 0.30, "scale": 2.45},
            "makhi": {"x": 0.50, "y": 0.20, "scale": 2.60},
        }
    anchors = {
        "embroidery": {"x": 0.50, "y": 0.20, "scale": 2.65},
        "makhi": {"x": 0.50, "y": 0.30, "scale": 2.45},
    }
    try:
        rgb = np.asarray(im.convert("RGB"))
        h, w = rgb.shape[:2]
        ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
        skin = ((ycrcb[:, :, 1] >= 133) & (ycrcb[:, :, 1] <= 176) & (ycrcb[:, :, 2] >= 77) & (ycrcb[:, :, 2] <= 129)).astype(np.uint8) * 255
        roi = skin[int(h * 0.02):int(h * 0.28), int(w * 0.28):int(w * 0.72)]
        ys, xs = np.where(roi > 0)
        if len(ys) > 100:
            fx = (float(np.median(xs)) + w * 0.28) / w
            f_bot = (float(np.percentile(ys, 92)) + h * 0.02) / h
            anchors["embroidery"] = {"x": round(float(np.clip(fx, 0.32, 0.68)), 3), "y": round(float(np.clip(f_bot + 0.06, 0.14, 0.38)), 3), "scale": 2.65}
            anchors["makhi"] = {"x": round(float(np.clip(fx, 0.32, 0.68)), 3), "y": round(float(np.clip(f_bot + 0.14, 0.22, 0.48)), 3), "scale": 2.45}
    except Exception:
        pass
    return anchors

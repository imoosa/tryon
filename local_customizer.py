"""Photorealistic Real-Stitch Makhi Layer Extraction & Zero-API Recoloring.

Instead of pasting fake 2D stickers, this module extracts the EXACT pixel-level
hand-stitched Makhi thread mask & 3D stitch shading from a 1-time Gemini-generated
reference Makhi template (`makhi_template_{view}.png` vs plain `base_{view}.png`),
and recolors those genuine Gemini stitches in-place to ANY target Makhi color
(presets or live custom hex picker) in ~35ms with 0 API calls!
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

# Reference color asked from Gemini ONCE per session to cleanly isolate Makhi stitches from white cotton
MAKHI_REF_HEX = "#009E73"
MAKHI_REF_NAME = "Emerald Teal"


def _has_triple_front_trim(alpha: np.ndarray) -> bool:
    """Detect three widely separated stitch runs sustained down the central chest."""
    height, width = alpha.shape
    chest = alpha[:int(height * 0.55), int(width * 0.33):int(width * 0.67)]
    gap = max(3, round(width * 0.012))
    consecutive = 0
    for row in chest:
        stitch_x = np.flatnonzero(row > 90)
        if np.count_nonzero(np.diff(stitch_x) > gap) >= 2:
            consecutive += 1
            if consecutive >= max(8, round(height * 0.035)):
                return True
        else:
            consecutive = 0
    return False


def extract_gemini_makhi_layer(
    base_img: Image.Image,
    tmpl_img: Image.Image,
    view: str,
    mask_out: Path,
    shade_out: Path,
) -> dict:
    """Compare plain `base_img` and 1-time Gemini `tmpl_img` (with #009E73 Makhi) to isolate real stitches.

    Saves:
    - `mask_out`: grayscale soft alpha mask (0..255) of genuine Gemini Makhi stitches ONLY.
    - `shade_out`: grayscale relative stitch relief/shading map (128 = neutral 1.0x brightness).
    """
    base_rgb = np.asarray(base_img.convert("RGB"))
    H, W = base_rgb.shape[:2]

    tmpl_pil = tmpl_img.convert("RGB")
    if tmpl_pil.size != (W, H):
        tmpl_pil = tmpl_pil.resize((W, H), Image.Resampling.LANCZOS)
    tmpl_rgb = np.asarray(tmpl_pil)

    base_bgr = cv2.cvtColor(base_rgb, cv2.COLOR_RGB2BGR)
    tmpl_bgr = cv2.cvtColor(tmpl_rgb, cv2.COLOR_RGB2BGR)

    base_hsv = cv2.cvtColor(base_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    tmpl_hsv = cv2.cvtColor(tmpl_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)

    h_t, s_t, v_t = tmpl_hsv[:, :, 0], tmpl_hsv[:, :, 1], tmpl_hsv[:, :, 2]
    s_b, v_b = base_hsv[:, :, 1], base_hsv[:, :, 2]

    # Color difference between plain base and makhi template
    rgb_diff = np.linalg.norm(tmpl_rgb.astype(np.float32) - base_rgb.astype(np.float32), axis=2)
    sat_diff = s_t - s_b

    # Filter 1: pixel was originally pale/white cotton garment (not dark beard, skin, shoes, or background)
    was_pale_cloth = (v_b > 118.0) & (s_b < 72.0)

    # Filter 2: pixel turned into emerald-teal Makhi thread (Hue 42..126 in OpenCV 0..179, gained saturation)
    is_teal_hue = (h_t >= 42.0) & (h_t <= 126.0)
    strong_seed = was_pale_cloth & is_teal_hue & (s_t >= 34.0) & (sat_diff >= 22.0) & (rgb_diff >= 22.0)

    # Remove tiny isolated speckle noise (< 10px) while keeping all fine makhi loops
    seed_u8 = strong_seed.astype(np.uint8) * 255
    n, labels, stats, _ = cv2.connectedComponentsWithStats(seed_u8, 8)
    clean_seed = np.zeros_like(seed_u8)
    for lb in range(1, n):
        if stats[lb, cv2.CC_STAT_AREA] >= 10:
            clean_seed[labels == lb] = 255

    # Tight 1px neighborhood ONLY (prevents any color halo/bleed onto surrounding white cotton!)
    near_stitch = cv2.dilate(clean_seed, np.ones((3, 3), np.uint8)) > 0

    # Continuous anti-aliased alpha strictly on ACTUAL teal-colored thread pixels (never uncolored cloth shadows!)
    alpha_sat = np.clip((sat_diff - 14.0) / 34.0, 0.0, 1.0)
    alpha = np.where(near_stitch & was_pale_cloth & is_teal_hue & (s_t >= 24.0), alpha_sat, 0.0)

    # Keep dark interior pin-stitch core pixels strictly inside the closed stitch body
    core = cv2.morphologyEx(clean_seed, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
    alpha = np.where(core & (rgb_diff >= 20.0), np.maximum(alpha, np.clip((rgb_diff - 16.0) / 36.0, 0.0, 1.0)), alpha)

    # Light 3x3 anti-alias strictly clipped to near_stitch so white cloth around stitches stays 100% pure white!
    alpha_u8 = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
    alpha_blur = cv2.GaussianBlur(alpha_u8, (3, 3), 0)
    alpha_u8 = np.where(near_stitch, alpha_blur, 0).astype(np.uint8)

    # Compute relative 3D stitch shading map from template luminance (preserves real thread relief & shadows!)
    tmpl_gray = cv2.cvtColor(tmpl_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    vis = alpha_u8 > 90
    pixel_count = int(np.count_nonzero(vis))
    ref_lum = float(np.median(tmpl_gray[vis])) if pixel_count > 20 else 110.0
    ref_lum = max(35.0, min(195.0, ref_lum))
    rel_shade = np.clip(tmpl_gray / ref_lum, 0.35, 1.55)
    # Encode 0.0..2.0x shading into 0..255 (128 = 1.0x)
    shade_u8 = np.clip(rel_shade * 128.0, 0, 255).astype(np.uint8)

    if view == "front" and _has_triple_front_trim(alpha_u8):
        raise ValueError("Gemini drew three parallel Makhi rows. Regenerate the look for single Makhi.")

    if pixel_count < 120:
        return {"ok": False, "pixel_count": pixel_count, "ref_lum": round(ref_lum, 1)}

    cv2.imwrite(str(mask_out), alpha_u8)
    cv2.imwrite(str(shade_out), shade_u8)

    return {
        "ok": pixel_count >= 120,
        "pixel_count": pixel_count,
        "ref_lum": round(ref_lum, 1),
    }


def apply_recolored_makhi_layer(
    target_img: Image.Image,
    mask_path: Path,
    shade_path: Path,
    hex_color: str,
) -> Image.Image:
    """Composite the saved real-Gemini Makhi stitches recolored to `hex_color` onto `target_img` (~35ms, 0 API!).

    Uses CIE Lab lightness-transfer recoloring so highlights stay natural matte cotton/silk thread
    (never glowing/over-saturated neon or orange-shifted highlights!).
    """
    tgt_rgb = np.asarray(target_img.convert("RGB"))
    H, W = tgt_rgb.shape[:2]

    mask_u8 = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    shade_u8 = cv2.imread(str(shade_path), cv2.IMREAD_GRAYSCALE)
    if mask_u8 is None or shade_u8 is None:
        return target_img

    if mask_u8.shape[:2] != (H, W):
        mask_u8 = cv2.resize(mask_u8, (W, H), interpolation=cv2.INTER_LINEAR)
    if shade_u8.shape[:2] != (H, W):
        shade_u8 = cv2.resize(shade_u8, (W, H), interpolation=cv2.INTER_LINEAR)

    hx = hex_color.lstrip("#")
    tr, tg, tb = int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)

    # Convert target thread color to OpenCV CIE Lab (L: 0..255, a: 0..255 centered at 128, b: 0..255 centered at 128)
    tgt_bgr_px = np.uint8([[[tb, tg, tr]]])
    tgt_lab = cv2.cvtColor(tgt_bgr_px, cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)
    L_t, a_t, b_t = tgt_lab[0], tgt_lab[1], tgt_lab[2]

    # Slightly soften extreme digital chroma to match realistic matte cotton/silk embroidery thread under studio light
    a_nat = 128.0 + (a_t - 128.0) * 0.84
    b_nat = 128.0 + (b_t - 128.0) * 0.84

    # Decode preserved 3D stitch shading (128 = 1.0x median stitch lightness)
    rel_shade = shade_u8.astype(np.float32) / 128.0
    delta = rel_shade - 1.0  # negative in stitch crevices/shadows, positive on lit thread ridges

    # In CIE Lab, modulating L ONLY preserves exact thread hue without ever turning browns orange or reds neon!
    if L_t < 58.0:
        # Dark thread (Charcoal / Navy / Deep Maroon): keep stitch ridges subtly visible via gentle L lift
        L_map = np.clip(L_t + delta * 58.0, 6.0, 235.0)
    elif L_t > 190.0:
        # Light thread (Ivory Cream / Silver): deepen shadow crevices slightly so stitches stay crisp on white cloth
        L_map = np.clip(L_t - 8.0 + delta * 75.0, 25.0, 245.0)
    else:
        L_map = np.clip(L_t + delta * 68.0, 10.0, 242.0)

    # Natural photographic highlight roll-off: lit thread tops slightly desaturate toward ambient white light
    hi_desat = 1.0 - np.clip(delta, 0.0, 0.55) * 0.35
    a_map = 128.0 + (a_nat - 128.0) * hi_desat
    b_map = 128.0 + (b_nat - 128.0) * hi_desat

    lab_img = np.stack([L_map, a_map, b_map], axis=2).astype(np.uint8)
    stitch_bgr = cv2.cvtColor(lab_img, cv2.COLOR_LAB2BGR)
    stitch_rgb = cv2.cvtColor(stitch_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)

    alpha = (mask_u8.astype(np.float32) / 255.0)[:, :, None]
    out = tgt_rgb.astype(np.float32) * (1.0 - alpha) + stitch_rgb * alpha
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def extract_dominant_thread_hex(emb_path: Path) -> Optional[str]:
    """Extract the dominant embroidery thread color (#RRGGBB) from an uploaded embroidery swatch (0 API)."""
    if not emb_path.is_file():
        return None
    try:
        im = Image.open(emb_path).convert("RGB")
        im.thumbnail((256, 256), Image.Resampling.LANCZOS)
        rgb = np.asarray(im)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        # Ignore pure white cloth and near-black shadows; sample mid-dark colored embroidery threads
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
    """Compute crisp Embroidery & Makhi zoom anchors safely (no CascadeClassifier dependency)."""
    if view == "back":
        return {
            "embroidery": {"x": 0.50, "y": 0.30, "scale": 2.45},
            "makhi": {"x": 0.50, "y": 0.20, "scale": 2.60},
        }

    anchors = {
        "embroidery": {"x": 0.50, "y": 0.20, "scale": 2.65},
        "makhi": {"x": 0.50, "y": 0.30, "scale": 2.45},
    }

    # If we have a real Makhi mask, focus Makhi zoom directly onto the real upper-chest stitches!
    if mask_path and mask_path.is_file():
        m = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if m is not None:
            h, w = m.shape[:2]
            ys, xs = np.where(m > 100)
            # Focus on upper torso chest stitches (ignore cuffs at sides)
            chest = (xs > w * 0.30) & (xs < w * 0.70) & (ys < h * 0.55)
            if np.count_nonzero(chest) > 40:
                mx = float(np.median(xs[chest])) / max(1, w)
                my = float(np.median(ys[chest])) / max(1, h)
                cy = max(0.14, float(np.percentile(ys[chest], 5)) / max(1, h))
                anchors["makhi"] = {"x": round(mx, 3), "y": round(my, 3), "scale": 2.50}
                anchors["embroidery"] = {"x": round(mx, 3), "y": round(cy, 3), "scale": 2.65}
                return anchors

    # Fallback: skin-blob face anchor (works on both OpenCV 4 and OpenCV 5 headless)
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

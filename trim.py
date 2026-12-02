"""Makhi (edging trim) recolouring. Finds trim pixels by colour inside a region, swaps hue/saturation, keeps the original shading."""
import cv2, numpy as np


def trim_mask(bgr, roi, hue=(20, 60), sat_min=35, val_max=140):
    """Soft mask of trim pixels. roi=(x0,y0,x1,y1) limits the search to the garment."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    m = ((h >= hue[0]) & (h <= hue[1]) & (s >= sat_min) & (v <= val_max)).astype(np.uint8) * 255
    box = np.zeros_like(m); x0, y0, x1, y1 = roi; box[y0:y1, x0:x1] = 255
    m = cv2.bitwise_and(m, box)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    m = cv2.dilate(m, np.ones((3, 3), np.uint8))
    return cv2.GaussianBlur(m, (3, 3), 0).astype(np.float32) / 255.0


def recolour_trim(bgr, mask, rgb, strength=1.0):
    """Replace trim colour with rgb; the original brightness pattern is kept so stitches still show."""
    tgt = cv2.cvtColor(np.uint8([[[rgb[2], rgb[1], rgb[0]]]]), cv2.COLOR_BGR2HSV)[0, 0].astype(np.float32)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    m = mask > 0.05
    ref = max(float(hsv[..., 2][m].mean()), 1.0) if m.any() else 1.0
    new = hsv.copy()
    new[..., 0] = tgt[0]; new[..., 1] = tgt[1]
    new[..., 2] = np.clip(hsv[..., 2] / ref * tgt[2] * 0.9, 0, 255)
    out = cv2.cvtColor(new.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    a = (mask * strength)[..., None]
    return np.clip(bgr * (1 - a) + out * a, 0, 255).astype(np.uint8)

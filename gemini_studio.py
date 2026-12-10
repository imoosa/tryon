"""Gemini-powered Bohra Kurta Saya Standee Virtual Try-On Studio.

Uses the official `google-genai` SDK Interactions API (`client.interactions.create`)
with `gemini-nano-banana-2.1` (default) or `gemini-3-pro-image` for:
1. Dressing customer Front and Back photos into the single Master Kurta Saya outfit (in plain white or a chosen fabric).
2. Applying uploaded Embroidery designs (standing collar on front, upper-back paan & collar on back; sleeves have Makhi only)
   and custom Makhi piping colors while preserving the customer and fabric drape.
3. Caching every generated combination on disk so switching back between designs/colors is instant.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Optional

import qrcode
from dotenv import load_dotenv
from fastapi import APIRouter, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse, Response
from PIL import Image, ImageOps

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except Exception:
    pass

import local_customizer as lc

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None

ROOT = Path(__file__).resolve().parent
ENV_PATH = ROOT / ".env"
load_dotenv(ENV_PATH)

STUDIO_DATA = ROOT / "data" / "gemini_studio"
MASTER_DIR = STUDIO_DATA / "master"
EMB_DIR = STUDIO_DATA / "embroideries"
FABRICS_DIR = STUDIO_DATA / "fabrics"
HEADWEAR_DIR = STUDIO_DATA / "headwear"
SAMPLES_DIR = STUDIO_DATA / "samples"
SESSIONS_DIR = STUDIO_DATA / "sessions"
EMB_META_FILE = EMB_DIR / "catalog.json"
FABRICS_META_FILE = FABRICS_DIR / "catalog.json"
HEADWEAR_META_FILE = HEADWEAR_DIR / "catalog.json"
MAKHI_COLORS_FILE = STUDIO_DATA / "makhi_colors.json"

for _p in (MASTER_DIR, EMB_DIR, FABRICS_DIR, HEADWEAR_DIR, SAMPLES_DIR, SESSIONS_DIR):
    _p.mkdir(parents=True, exist_ok=True)

DEFAULT_MAKHI_COLORS: list[dict[str, Any]] = [
    {"id": "classic-brown", "name": "Classic Brown", "hex": "#7A3E26", "enabled": True},
    {"id": "deep-maroon", "name": "Deep Maroon", "hex": "#6E1D2A", "enabled": True},
    {"id": "emerald", "name": "Emerald", "hex": "#1F5C42", "enabled": True},
    {"id": "royal-navy", "name": "Royal Navy", "hex": "#1C345E", "enabled": True},
    {"id": "antique-gold", "name": "Antique Gold", "hex": "#B88A3E", "enabled": True},
    {"id": "charcoal", "name": "Charcoal", "hex": "#242629", "enabled": True},
    {"id": "silver-grey", "name": "Silver Grey", "hex": "#7C858E", "enabled": True},
    {"id": "deep-teal", "name": "Deep Teal", "hex": "#1A6068", "enabled": True},
    {"id": "copper-rust", "name": "Copper Rust", "hex": "#A84A28", "enabled": True},
    {"id": "plum-wine", "name": "Plum Wine", "hex": "#5B2347", "enabled": True},
    {"id": "olive-sage", "name": "Olive Sage", "hex": "#556B45", "enabled": True},
    {"id": "cobalt-blue", "name": "Cobalt Blue", "hex": "#27579A", "enabled": True},
    {"id": "warm-taupe", "name": "Warm Taupe", "hex": "#8C7765", "enabled": True},
    {"id": "crimson", "name": "Crimson", "hex": "#A6242F", "enabled": True},
    {"id": "ivory-cream", "name": "Ivory Cream", "hex": "#D8CCB4", "enabled": True},
]

FABRIC_CATEGORIES = {
    "saya_kurta": "Full Kurta & Saya",
    "saya": "Saya Only",
    "kurta": "Kurta Only",
    "izar": "Izar / Lower Bottom",
}

OUTFIT_MODES: dict[str, dict[str, str]] = {
    "kurta_saya": {
        "label": "Kurta & Saya (Full Set)",
        "short": "Kurta & Saya",
        "desc": "Traditional Dawoodi Bohra inner Kurta with outer open-front Saya robe.",
    },
    "kurta_only": {
        "label": "Kurta Only (No Saya)",
        "short": "Kurta Only",
        "desc": "Traditional Dawoodi Bohra Kurta only — supports Fabric, Embroidery, Length & Makhi without outer Saya.",
    },
    "sherwani": {
        "label": "Sherwani (Traditional Coat)",
        "short": "Sherwani",
        "desc": "Tailored ceremonial Sherwani coat with standing collar & front button closure — supports Fabric, Embroidery, Length & Bottom.",
    },
}
DEFAULT_OUTFIT_MODE = "kurta_saya"


def _normalize_outfit_mode(mode: Optional[str]) -> str:
    m = (mode or "").strip().lower()
    return m if m in OUTFIT_MODES else DEFAULT_OUTFIT_MODE


KURTA_LENGTHS: dict[str, dict[str, str]] = {
    "short": {
        "label": "Short (Upper Thigh)",
        "short": "Short",
        "desc": "Very short kurta ending at upper thigh / hip level, well above the knees.",
        "prompt": "VERY SHORT upper-thigh / hip length (the kurta's horizontal bottom hem ends high at upper-thigh level, clearly ~18–22 cm ABOVE the knees, clearly exposing the thighs and knees of the trousers/izar below)",
    },
    "above_knee": {
        "label": "Above Knee",
        "short": "Above Knee",
        "desc": "Short kurta ending clearly above the kneecaps.",
        "prompt": "SHORT above-knee length (the kurta's horizontal bottom hem ends clearly ~8–10 cm ABOVE the kneecaps, exposing the knees and lower legs of the trousers/izar below)",
    },
    "standard": {
        "label": "Standard (Knee)",
        "short": "Standard",
        "desc": "Classic traditional knee-length Bohra kurta.",
        "prompt": "STANDARD knee length (the classic traditional Bohra kurta horizontal bottom hem falling cleanly RIGHT AT the center of the knees)",
    },
    "below_knee": {
        "label": "Below Knee",
        "short": "Below Knee",
        "desc": "Longer kurta extending clearly below the knees.",
        "prompt": "LONG below-knee length (the kurta's horizontal bottom hem extends clearly ~10–12 cm BELOW the knees to mid-upper calf level, covering the knees completely)",
    },
    "long": {
        "label": "Long (Lower Calf)",
        "short": "Long",
        "desc": "Extra-long kurta reaching down to lower calf.",
        "prompt": "EXTRA-LONG lower-calf length (the kurta's horizontal bottom hem extends far downward to lower-calf level, ~12–15 cm above the ankles/shoes, covering almost the entire calves)",
    },
}
KURTA_LENGTH_ORDER = list(KURTA_LENGTHS.keys())
DEFAULT_KURTA_LENGTH = "standard"

SAYA_LENGTHS: dict[str, dict[str, str]] = {
    "short": {
        "label": "Short (Above Knee)",
        "short": "Short",
        "desc": "Shorter outer robe/coat ending just above the knees.",
        "prompt": "SHORT above-knee length (the outer garment bottom hem ends cleanly ~5 cm ABOVE the kneecaps, exposing the full knees and lower legs/trousers below)",
    },
    "above_calf": {
        "label": "Knee Length",
        "short": "Knee",
        "desc": "Slightly shorter outer robe/coat ending right at knee level.",
        "prompt": "KNEE length (the outer garment bottom hem ends cleanly RIGHT AT knee level, showing the full calves and ankles below)",
    },
    "standard": {
        "label": "Standard (Mid-Calf)",
        "short": "Standard",
        "desc": "Classic traditional mid-calf length.",
        "prompt": "STANDARD mid-calf length (the classic traditional hem falling cleanly at mid-calf, halfway between knees and ankles)",
    },
    "below_calf": {
        "label": "Lower Calf",
        "short": "Lower Calf",
        "desc": "Longer hem extending down to the lower calf.",
        "prompt": "LONG lower-calf length (the outer garment bottom hem extends down to the lower calf, about 8–10 cm above the ankles)",
    },
    "long": {
        "label": "Long (Ankle)",
        "short": "Ankle Long",
        "desc": "Full long flowing hem reaching right near the ankles.",
        "prompt": "EXTRA-LONG full ankle length (the flowing bottom hem reaches all the way down to ankle level, just barely above the tops of the shoes)",
    },
}
SAYA_LENGTH_ORDER = list(SAYA_LENGTHS.keys())
DEFAULT_SAYA_LENGTH = "standard"


def _normalize_kurta_length(val: Optional[str]) -> str:
    s = (val or "").strip().lower()
    return s if s in KURTA_LENGTHS else DEFAULT_KURTA_LENGTH


def _normalize_saya_length(val: Optional[str]) -> str:
    s = (val or "").strip().lower()
    return s if s in SAYA_LENGTHS else DEFAULT_SAYA_LENGTH

EMB_PLACEMENTS = {
    "both": "Collar & Back Paan",
    "front": "Front Collar Only",
    "back": "Back Paan & Collar",
}

IZAR_STYLES: dict[str, dict[str, str]] = {
    "original": {
        "label": "Keep My Pants",
        "short": "Own Pants / Jeans",
        "desc": "Keep your own jeans or trousers visible below the Kurta Saya (same on Front & Back).",
    },
    "parallel_izar": {
        "label": "Parallel Fit Izar",
        "short": "Parallel Fit",
        "desc": "Classic straight-cut parallel Bohra izar trousers falling cleanly to the shoes.",
        "prompt": (
            "straight-cut PARALLEL FIT Bohra izar trousers (clean, tailored straight cylindrical leg "
            "falling evenly down to the ankles/shoes without bunching) in crisp matching/complementary "
            "plain cotton harmonizing with the Kurta Saya"
        ),
        "cut_prompt": (
            "straight-cut PARALLEL FIT Bohra izar trousers (clean, tailored straight cylindrical leg "
            "falling evenly down to the ankles/shoes without bunching)"
        ),
    },
    "churidar": {
        "label": "Churidar Izar",
        "short": "Churidar",
        "desc": "Traditional fitted churidar with neat soft gathers (churis) stacked around the ankles.",
        "prompt": (
            "fitted traditional CHURIDAR izar trousers (slim close-fitting lower legs with authentic soft "
            "horizontal fabric gathers/churis neatly stacked above the ankles) in crisp matching/complementary "
            "plain cotton harmonizing with the Kurta Saya"
        ),
        "cut_prompt": (
            "fitted traditional CHURIDAR izar trousers (slim close-fitting lower legs with authentic soft "
            "horizontal fabric gathers/churis neatly stacked above the ankles)"
        ),
    },
    "tapered_izar": {
        "label": "Aligarhi / Tapered Izar",
        "short": "Aligarhi Tapered",
        "desc": "Comfortable upper leg tapering neatly to a clean narrow ankle hem.",
        "prompt": (
            "traditional ALIGARHI / TAPERED Bohra izar trousers (comfortable relaxed cut tapering cleanly "
            "toward a neat narrow hem at the ankles) in crisp matching/complementary plain cotton "
            "harmonizing with the Kurta Saya"
        ),
        "cut_prompt": (
            "traditional ALIGARHI / TAPERED Bohra izar trousers (comfortable relaxed cut tapering cleanly "
            "toward a neat narrow hem at the ankles)"
        ),
    },
    "relaxed_izar": {
        "label": "Relaxed Classic Izar",
        "short": "Relaxed Classic",
        "desc": "Traditional loose wide-leg Bohra pyjama/izar with straight hem.",
        "prompt": (
            "traditional RELAXED CLASSIC wide-leg Bohra izar trousers (loose, comfortable drape with a "
            "clean straight ankle hem) in crisp matching/complementary plain cotton harmonizing with "
            "the Kurta Saya"
        ),
        "cut_prompt": (
            "traditional RELAXED CLASSIC wide-leg Bohra izar trousers (loose, comfortable drape with a "
            "clean straight ankle hem)"
        ),
    },
}
DEFAULT_IZAR_STYLE = "original"


def _normalize_izar_style(style: Optional[str]) -> str:
    s = (style or "").strip().lower()
    return s if s in IZAR_STYLES else DEFAULT_IZAR_STYLE


TOPI_STYLES: dict[str, dict[str, str]] = {
    "original": {
        "label": "Keep Original",
        "short": "As in Photo",
        "desc": "Keep the customer's own topi, hair, or headwear exactly as in the photo.",
        "master_side": "",
        "supports_designs": "false",
    },
    "topi": {
        "label": "Topi",
        "short": "Upload Designs",
        "desc": "Traditional Dawoodi Bohra crocheted/embroidered cylindrical topi — upload or choose from different Topi designs.",
        "master_side": "headwear_topi",
        "supports_designs": "true",
    },
    "pagri": {
        "label": "Pagri",
        "short": "Upload Colors",
        "desc": "Traditional Dawoodi Bohra wrapped pagri turban — upload or choose different Pagri colors & designs.",
        "master_side": "headwear_pagri",
        "supports_designs": "true",
    },
    "pheta": {
        "label": "Pheta",
        "short": "Upload Designs",
        "desc": "Traditional ceremonial Dawoodi Bohra Pheta — upload or choose from your Pheta designs.",
        "master_side": "headwear_pheta",
        "supports_designs": "true",
    },
}
DEFAULT_TOPI_STYLE = "original"

HEADWEAR_KINDS: dict[str, str] = {
    "topi": "Topi Design",
    "pagri": "Pagri Color / Design",
    "pheta": "Pheta Design",
}


def _normalize_topi_style(style: Optional[str]) -> str:
    s = (style or "").strip().lower()
    return s if s in TOPI_STYLES else DEFAULT_TOPI_STYLE


def _headwear_ref_path(style: str) -> Optional[Path]:
    info = TOPI_STYLES.get(_normalize_topi_style(style))
    side = (info or {}).get("master_side") or ""
    if not side:
        return None
    p = _master_path(side)
    return p if p.is_file() else None


def _pheta_secondary_ref_path() -> Optional[Path]:
    p = _master_path("headwear_pheta_top")
    return p if p.is_file() else None


def _pagri_fit_ref_path() -> Optional[Path]:
    p = _master_path("headwear_pagri_fit")
    return p if p.is_file() else None

ALLOWED_MODELS = {
    "gemini-nano-banana-2.1": "Studio Fast HD (Recommended — fast, high fidelity)",
    "gemini-3-pro-image": "Studio Pro HD (Premium detail & precision)",
}
DEFAULT_MODEL = "gemini-nano-banana-2.1"
ALLOWED_SIZES = {"1K", "2K"}
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
SUPPORTED_IMAGE_EXTS = {
    ".jpg", ".jpeg", ".jfif", ".png", ".webp", ".avif",
    ".heic", ".heif", ".gif", ".bmp", ".tif", ".tiff", ".ico",
}

SUPPORTED_ASPECT_RATIOS: list[tuple[str, float]] = [
    ("9:16", 9 / 16),
    ("2:3", 2 / 3),
    ("3:4", 3 / 4),
    ("4:5", 4 / 5),
    ("1:1", 1.0),
    ("5:4", 5 / 4),
    ("4:3", 4 / 3),
    ("3:2", 3 / 2),
    ("16:9", 16 / 9),
]

router = APIRouter()
_CATALOG_LOCK = threading.RLock()


def _normalize_model(model_name: Optional[str]) -> str:
    m = (model_name or "").strip()
    if m in ALLOWED_MODELS:
        return m
    return DEFAULT_MODEL


def _normalize_size(size_name: Optional[str]) -> str:
    s = (size_name or "").strip().upper()
    return s if s in ALLOWED_SIZES else "1K"


def _get_api_key() -> str:
    load_dotenv(ENV_PATH, override=False)
    return (os.getenv("GEMINI_API_KEY") or "").strip()


def _get_model() -> str:
    return _normalize_model(os.getenv("GEMINI_MODEL", DEFAULT_MODEL))


def _get_image_size() -> str:
    return _normalize_size(os.getenv("GEMINI_IMAGE_SIZE", "1K"))


def _mask_key(key: str) -> str:
    if not key:
        return ""
    if len(key) <= 10:
        return "•" * len(key)
    return f"{key[:5]}••••••••{key[-4:]}"


def _save_env_values(updates: dict[str, str]) -> None:
    lines: list[str] = []
    if ENV_PATH.exists():
        lines = ENV_PATH.read_text(encoding="utf-8").splitlines()
    seen: set[str] = set()
    new_lines: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in line:
            new_lines.append(line)
            continue
        k = line.split("=", 1)[0].strip()
        if k in updates:
            new_lines.append(f"{k}={updates[k]}")
            seen.add(k)
        else:
            new_lines.append(line)
    for k, v in updates.items():
        if k not in seen:
            new_lines.append(f"{k}={v}")
    ENV_PATH.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    for k, v in updates.items():
        os.environ[k] = v


def _closest_aspect_ratio(width: int, height: int) -> str:
    ratio = width / max(1, height)
    best_name = "3:4"
    best_diff = float("inf")
    for name, val in SUPPORTED_ASPECT_RATIOS:
        diff = abs(ratio - val)
        if diff < best_diff:
            best_diff = diff
            best_name = name
    return best_name


async def _read_uploaded_image(up: UploadFile, max_side: int = 1600, preserve_alpha: bool = False) -> Image.Image:
    raw = await up.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Image exceeds 15 MB limit.")
    try:
        im = Image.open(io.BytesIO(raw))
        if getattr(im, "is_animated", False):
            im.seek(0)
        im.load()
        im = ImageOps.exif_transpose(im)
        has_alpha = ("A" in im.getbands()) or ("transparency" in im.info)
        if preserve_alpha and has_alpha:
            im = im.convert("RGBA")
        elif has_alpha:
            rgba = im.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            bg.alpha_composite(rgba)
            im = bg.convert("RGB")
        else:
            im = im.convert("RGB")
        im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        return im
    except Exception:
        raise HTTPException(
            400,
            "Invalid or unsupported image file. Supported formats: JPG, PNG, WebP, AVIF, HEIC, GIF, BMP, TIFF.",
        )


def _image_to_b64_jpeg(im: Image.Image, max_side: int = 1536, quality: int = 92) -> tuple[str, str]:
    copy = im.convert("RGB")
    copy.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    copy.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii"), "image/jpeg"


def _extract_interaction_image(interaction: Any) -> Image.Image:
    out_img = getattr(interaction, "output_image", None)
    if out_img and getattr(out_img, "data", None):
        raw = base64.b64decode(out_img.data)
        return Image.open(io.BytesIO(raw)).convert("RGB")

    # Fallback: scan model_output steps explicitly
    for step in reversed(getattr(interaction, "steps", None) or []):
        if getattr(step, "type", None) != "model_output":
            continue
        for item in reversed(getattr(step, "content", None) or []):
            if getattr(item, "type", None) == "image" and getattr(item, "data", None):
                raw = base64.b64decode(item.data)
                return Image.open(io.BytesIO(raw)).convert("RGB")

    txt = getattr(interaction, "output_text", None) or ""
    hint = f" Engine response: {txt[:220]}" if txt else ""
    raise RuntimeError(f"Virtual try-on engine did not return an image.{hint}")


def _call_gemini_image(
    prompt: str,
    images: list[Image.Image],
    aspect_ratio: str = "3:4",
    model: Optional[str] = None,
    image_size: Optional[str] = None,
) -> Image.Image:
    api_key = _get_api_key()
    if not api_key:
        raise RuntimeError(
            "Studio API key is not configured. Open the Admin Panel to configure your API key."
        )

    from google import genai

    client = genai.Client(api_key=api_key)
    chosen_model = _normalize_model(model or _get_model())
    chosen_size = _normalize_size(image_size or _get_image_size())

    input_items: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for im in images:
        b64, mime = _image_to_b64_jpeg(im)
        input_items.append({"type": "image", "data": b64, "mime_type": mime})

    interaction = None
    last_err: Optional[Exception] = None
    for attempt in range(3):
        try:
            interaction = client.interactions.create(
                model=chosen_model,
                input=input_items,
                response_format={
                    "type": "image",
                    "aspect_ratio": aspect_ratio,
                    "image_size": chosen_size,
                },
                store=False,
            )
            break
        except Exception as e:
            last_err = e
            status = getattr(e, "status_code", None)
            if status in (429, 500, 502, 503, 504) and attempt < 2:
                time.sleep(2 * (attempt + 1))
                continue
            raise
    if interaction is None and last_err is not None:
        raise last_err
    return _extract_interaction_image(interaction)


def _detect_zoom_anchors(im: Image.Image, view: str) -> dict[str, dict[str, float]]:
    """Estimate normalized (0..1) focal points for embroidery & makhi showcase zoom."""
    if view == "back":
        return {
            "embroidery": {"x": 0.50, "y": 0.28, "scale": 2.45},
            "makhi": {"x": 0.50, "y": 0.22, "scale": 2.55},
        }

    default_front = {
        "embroidery": {"x": 0.50, "y": 0.22, "scale": 2.65},
        "makhi": {"x": 0.50, "y": 0.39, "scale": 2.35},
    }
    if cv2 is None or np is None:
        return default_front

    try:
        rgb = np.asarray(im.convert("RGB"))
        h, w = rgb.shape[:2]
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        faces = cascade.detectMultiScale(gray, 1.1, 4, minSize=(30, 30))
        top_faces = [f for f in faces if f[1] < h * 0.35]
        if not top_faces:
            return default_front
        x, y, fw, fh = map(float, max(top_faces, key=lambda f: f[2] * f[3]))
        cx = float(np.clip((x + fw * 0.5) / w, 0.28, 0.72))
        collar_y = float(np.clip((y + fh * 1.48) / h, 0.14, 0.42))
        makhi_y = float(np.clip((y + fh * 2.65) / h, 0.24, 0.56))
        return {
            "embroidery": {"x": round(cx, 3), "y": round(collar_y, 3), "scale": 2.7},
            "makhi": {"x": round(cx, 3), "y": round(makhi_y, 3), "scale": 2.35},
        }
    except Exception:
        return default_front


# ---------------------------------------------------------------------------
# Embroidery, Fabric & Makhi Color catalogue persistence
# ---------------------------------------------------------------------------

def _looks_like_hex_stub_name(name: str, filename: str) -> bool:
    stem = Path(filename).stem.lower()
    return bool(re.fullmatch(r"[a-f0-9]{10,32}", stem)) and name.strip().lower() == stem


def _dedupe_catalog_by_filename(items: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], bool]:
    """Ensure every filename maps to at most one catalogue entry, keeping the real user-named entry."""
    by_file: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    changed = False
    for it in items:
        fn = it.get("filename")
        if not fn:
            changed = True
            continue
        if fn not in by_file:
            by_file[fn] = it
            order.append(fn)
            continue
        changed = True
        prev = by_file[fn]
        prev_stub = _looks_like_hex_stub_name(str(prev.get("name", "")), fn)
        curr_stub = _looks_like_hex_stub_name(str(it.get("name", "")), fn)
        stem = Path(fn).stem
        if prev_stub and not curr_stub:
            by_file[fn] = it
        elif prev_stub == curr_stub and it.get("id") == stem and prev.get("id") != stem:
            by_file[fn] = it
    return [by_file[fn] for fn in order], changed


def _resolve_upload_source(source: Optional[str], x_admin_password: Optional[str]) -> str:
    s = (source or "").strip().lower()
    if s in ("admin", "studio", "kiosk", "seed"):
        return s
    expected = os.environ.get("ADMIN_PASSWORD", "demo123")
    if x_admin_password and x_admin_password == expected:
        return "admin"
    return "studio"


def _load_embroideries(include_disabled: bool = False) -> list[dict[str, Any]]:
    with _CATALOG_LOCK:
        items: list[dict[str, Any]] = []
        if EMB_META_FILE.exists():
            try:
                items = json.loads(EMB_META_FILE.read_text(encoding="utf-8"))
            except Exception:
                items = []

        orig_len = len(items)
        # Remove entries whose image file no longer exists
        items = [it for it in items if it.get("filename") and (EMB_DIR / it["filename"]).is_file()]
        changed = len(items) != orig_len

        items, deduped = _dedupe_catalog_by_filename(items)
        if deduped:
            changed = True

        known_files = {it["filename"] for it in items}

        # Auto-register any seeded image files (e.g., classic_brown_floral.jpg), skipping extracted _strip/_paan PNGs
        for img_path in sorted(EMB_DIR.glob("*")):
            if img_path.suffix.lower() not in SUPPORTED_IMAGE_EXTS:
                continue
            if img_path.stem.endswith("_strip") or img_path.stem.endswith("_paan"):
                continue
            if img_path.name in known_files:
                continue
            pretty = img_path.stem.replace("_", " ").replace("-", " ").title()
            if img_path.stem == "classic_brown_floral":
                pretty = "Classic Brown Floral & Paan"
            items.append(
                {
                    "id": uuid.uuid4().hex[:12],
                    "name": pretty,
                    "filename": img_path.name,
                    "placement": "both",
                    "notes": "",
                    "enabled": True,
                    "uploaded_from": "seed",
                    "original_filename": img_path.name,
                    "created_at": int(img_path.stat().st_mtime),
                }
            )
            changed = True

        normalized: list[dict[str, Any]] = []
        for it in items:
            entry = {
                "id": it["id"],
                "name": it["name"],
                "filename": it["filename"],
                "placement": it.get("placement") if it.get("placement") in EMB_PLACEMENTS else "both",
                "notes": (it.get("notes") or "").strip(),
                "enabled": bool(it.get("enabled", True)),
                "uploaded_from": (it.get("uploaded_from") or "admin").strip() or "admin",
                "original_filename": (it.get("original_filename") or it["filename"]).strip(),
                "created_at": int(it.get("created_at") or time.time()),
            }
            normalized.append(entry)

        if changed or not EMB_META_FILE.exists():
            EMB_META_FILE.write_text(json.dumps(normalized, indent=2), encoding="utf-8")

        out = [
            {
                **it,
                "placement_label": EMB_PLACEMENTS.get(it["placement"], EMB_PLACEMENTS["both"]),
                "image_url": f"/api/gemini/embroideries/{it['id']}/image",
                "thread_hex": lc.extract_dominant_thread_hex(EMB_DIR / it["filename"]),
            }
            for it in normalized
            if include_disabled or it["enabled"]
        ]
        return out


def _save_embroideries(items: list[dict[str, Any]]) -> None:
    with _CATALOG_LOCK:
        deduped_items, _ = _dedupe_catalog_by_filename(items)
        clean = [
            {
                "id": it["id"],
                "name": it["name"],
                "filename": it["filename"],
                "placement": it.get("placement") if it.get("placement") in EMB_PLACEMENTS else "both",
                "notes": (it.get("notes") or "").strip(),
                "enabled": bool(it.get("enabled", True)),
                "uploaded_from": (it.get("uploaded_from") or "admin").strip() or "admin",
                "original_filename": (it.get("original_filename") or it["filename"]).strip(),
                "created_at": int(it.get("created_at") or time.time()),
            }
            for it in deduped_items
        ]
        EMB_META_FILE.write_text(json.dumps(clean, indent=2), encoding="utf-8")


def _find_embroidery(emb_id: str) -> Optional[dict[str, Any]]:
    for it in _load_embroideries(include_disabled=True):
        if it["id"] == emb_id:
            return it
    return None


def _load_fabrics(include_disabled: bool = False) -> list[dict[str, Any]]:
    with _CATALOG_LOCK:
        items: list[dict[str, Any]] = []
        if FABRICS_META_FILE.exists():
            try:
                items = json.loads(FABRICS_META_FILE.read_text(encoding="utf-8"))
            except Exception:
                items = []

        orig_len = len(items)
        items = [it for it in items if it.get("filename") and (FABRICS_DIR / it["filename"]).is_file()]
        changed = len(items) != orig_len

        items, deduped = _dedupe_catalog_by_filename(items)
        if deduped:
            changed = True

        known_files = {it["filename"] for it in items}

        for img_path in sorted(FABRICS_DIR.glob("*")):
            if img_path.suffix.lower() not in SUPPORTED_IMAGE_EXTS:
                continue
            if img_path.name in known_files:
                continue
            pretty = img_path.stem.replace("_", " ").replace("-", " ").title()
            items.append(
                {
                    "id": uuid.uuid4().hex[:12],
                    "name": pretty,
                    "filename": img_path.name,
                    "category": "saya_kurta",
                    "notes": "",
                    "enabled": True,
                    "uploaded_from": "seed",
                    "original_filename": img_path.name,
                    "created_at": int(img_path.stat().st_mtime),
                }
            )
            changed = True

        normalized: list[dict[str, Any]] = []
        for it in items:
            cat = it.get("category") if it.get("category") in FABRIC_CATEGORIES else "saya_kurta"
            normalized.append(
                {
                    "id": it["id"],
                    "name": it["name"],
                    "filename": it["filename"],
                    "category": cat,
                    "notes": (it.get("notes") or "").strip(),
                    "enabled": bool(it.get("enabled", True)),
                    "uploaded_from": (it.get("uploaded_from") or "admin").strip() or "admin",
                    "original_filename": (it.get("original_filename") or it["filename"]).strip(),
                    "created_at": int(it.get("created_at") or time.time()),
                }
            )

        if changed or not FABRICS_META_FILE.exists():
            FABRICS_META_FILE.write_text(json.dumps(normalized, indent=2), encoding="utf-8")

        return [
            {
                **it,
                "category_label": FABRIC_CATEGORIES.get(it["category"], FABRIC_CATEGORIES["saya_kurta"]),
                "image_url": f"/api/gemini/fabrics/{it['id']}/image",
            }
            for it in normalized
            if include_disabled or it["enabled"]
        ]


def _save_fabrics(items: list[dict[str, Any]]) -> None:
    with _CATALOG_LOCK:
        deduped_items, _ = _dedupe_catalog_by_filename(items)
        clean = [
            {
                "id": it["id"],
                "name": it["name"],
                "filename": it["filename"],
                "category": it.get("category") if it.get("category") in FABRIC_CATEGORIES else "saya_kurta",
                "notes": (it.get("notes") or "").strip(),
                "enabled": bool(it.get("enabled", True)),
                "uploaded_from": (it.get("uploaded_from") or "admin").strip() or "admin",
                "original_filename": (it.get("original_filename") or it["filename"]).strip(),
                "created_at": int(it.get("created_at") or time.time()),
            }
            for it in deduped_items
        ]
        FABRICS_META_FILE.write_text(json.dumps(clean, indent=2), encoding="utf-8")


def _find_fabric(fabric_id: str) -> Optional[dict[str, Any]]:
    for it in _load_fabrics(include_disabled=True):
        if it["id"] == fabric_id:
            return it
    return None


def _load_headwear(include_disabled: bool = False, kind: Optional[str] = None) -> list[dict[str, Any]]:
    with _CATALOG_LOCK:
        items: list[dict[str, Any]] = []
        if HEADWEAR_META_FILE.exists():
            try:
                items = json.loads(HEADWEAR_META_FILE.read_text(encoding="utf-8"))
            except Exception:
                items = []

        orig_len = len(items)
        items = [it for it in items if it.get("filename") and (HEADWEAR_DIR / it["filename"]).is_file()]
        changed = len(items) != orig_len

        items, deduped = _dedupe_catalog_by_filename(items)
        if deduped:
            changed = True

        known_files = {it["filename"] for it in items}
        for img_path in sorted(HEADWEAR_DIR.glob("*")):
            if img_path.suffix.lower() not in SUPPORTED_IMAGE_EXTS:
                continue
            if img_path.name in known_files:
                continue
            stem_low = img_path.stem.lower()
            if "pheta" in stem_low:
                inferred_kind = "pheta"
            elif "pagri" in stem_low:
                inferred_kind = "pagri"
            else:
                inferred_kind = "topi"
            pretty = img_path.stem.replace("_", " ").replace("-", " ").title()
            notes = ""
            items.append(
                {
                    "id": uuid.uuid4().hex[:12],
                    "kind": inferred_kind,
                    "name": pretty,
                    "filename": img_path.name,
                    "notes": notes,
                    "enabled": True,
                    "uploaded_from": "seed",
                    "original_filename": img_path.name,
                    "created_at": int(img_path.stat().st_mtime),
                }
            )
            changed = True

        normalized: list[dict[str, Any]] = []
        for it in items:
            k = it.get("kind") if it.get("kind") in HEADWEAR_KINDS else "topi"
            normalized.append(
                {
                    "id": it["id"],
                    "kind": k,
                    "name": it["name"],
                    "filename": it["filename"],
                    "notes": (it.get("notes") or "").strip(),
                    "enabled": bool(it.get("enabled", True)),
                    "uploaded_from": (it.get("uploaded_from") or "admin").strip() or "admin",
                    "original_filename": (it.get("original_filename") or it["filename"]).strip(),
                    "created_at": int(it.get("created_at") or time.time()),
                }
            )

        if changed or not HEADWEAR_META_FILE.exists():
            HEADWEAR_META_FILE.write_text(json.dumps(normalized, indent=2), encoding="utf-8")

        clean_kind = kind.strip().lower() if kind else None
        return [
            {
                **it,
                "kind_label": HEADWEAR_KINDS.get(it["kind"], HEADWEAR_KINDS["topi"]),
                "image_url": f"/api/gemini/headwear/{it['id']}/image",
            }
            for it in normalized
            if (include_disabled or it["enabled"]) and (not clean_kind or it["kind"] == clean_kind)
        ]


def _save_headwear(items: list[dict[str, Any]]) -> None:
    with _CATALOG_LOCK:
        deduped_items, _ = _dedupe_catalog_by_filename(items)
        clean = [
            {
                "id": it["id"],
                "kind": it.get("kind") if it.get("kind") in HEADWEAR_KINDS else "topi",
                "name": it["name"],
                "filename": it["filename"],
                "notes": (it.get("notes") or "").strip(),
                "enabled": bool(it.get("enabled", True)),
                "uploaded_from": (it.get("uploaded_from") or "admin").strip() or "admin",
                "original_filename": (it.get("original_filename") or it["filename"]).strip(),
                "created_at": int(it.get("created_at") or time.time()),
            }
            for it in deduped_items
        ]
        HEADWEAR_META_FILE.write_text(json.dumps(clean, indent=2), encoding="utf-8")


def _find_headwear(hw_id: str) -> Optional[dict[str, Any]]:
    for it in _load_headwear(include_disabled=True):
        if it["id"] == hw_id:
            return it
    return None


def _load_makhi_colors(include_disabled: bool = False) -> list[dict[str, Any]]:
    with _CATALOG_LOCK:
        items: list[dict[str, Any]] = []
        if MAKHI_COLORS_FILE.exists():
            try:
                items = json.loads(MAKHI_COLORS_FILE.read_text(encoding="utf-8"))
            except Exception:
                items = []
        if not items and not MAKHI_COLORS_FILE.exists():
            now = int(time.time())
            items = [{**c, "uploaded_from": "seed", "created_at": now} for c in DEFAULT_MAKHI_COLORS]
            MAKHI_COLORS_FILE.write_text(json.dumps(items, indent=2), encoding="utf-8")

        normalized: list[dict[str, Any]] = []
        for it in items:
            hx = (it.get("hex") or "").strip().upper()
            if not re.fullmatch(r"#[0-9A-F]{6}", hx):
                continue
            normalized.append(
                {
                    "id": it.get("id") or uuid.uuid4().hex[:10],
                    "name": (it.get("name") or hx).strip()[:50],
                    "hex": hx,
                    "enabled": bool(it.get("enabled", True)),
                    "uploaded_from": (it.get("uploaded_from") or "admin").strip() or "admin",
                    "created_at": int(it.get("created_at") or time.time()),
                }
            )
        return [it for it in normalized if include_disabled or it["enabled"]]


def _save_makhi_colors(items: list[dict[str, Any]]) -> None:
    with _CATALOG_LOCK:
        clean = [
            {
                "id": it["id"],
                "name": it["name"],
                "hex": it["hex"].upper(),
                "enabled": bool(it.get("enabled", True)),
                "uploaded_from": (it.get("uploaded_from") or "admin").strip() or "admin",
                "created_at": int(it.get("created_at") or time.time()),
            }
            for it in items
        ]
        MAKHI_COLORS_FILE.write_text(json.dumps(clean, indent=2), encoding="utf-8")


def _check_admin_password(pw: Optional[str]) -> None:
    expected = os.environ.get("ADMIN_PASSWORD", "demo123")
    if not pw or pw != expected:
        raise HTTPException(401, "Incorrect admin password.")


# ---------------------------------------------------------------------------
# Master outfit helpers
# ---------------------------------------------------------------------------

MASTER_ASSET_MAP = {
    "front": "master_front.jpg",
    "back": "master_back.jpg",
    "kurta_front": "master_kurta_front.jpg",
    "kurta_back": "master_kurta_back.jpg",
    "sherwani_front": "master_sherwani_front.jpg",
    "sherwani_back": "master_sherwani_back.jpg",
    "makhi_front": "makhi_ref.jpg",
    "makhi_back": "makhi_back_ref.jpg",
    "headwear_topi": "headwear_topi_ref.jpg",
    "headwear_pagri": "headwear_pagri_ref.jpg",
    "headwear_pagri_fit": "headwear_pagri_fit_ref.jpg",
    "headwear_pheta": "headwear_pheta_ref.jpg",
    "headwear_pheta_top": "headwear_pheta_top_ref.jpg",
}


def _master_path(side: str) -> Path:
    fname = MASTER_ASSET_MAP.get(side)
    if not fname:
        raise HTTPException(400, "Invalid outfit side.")
    return MASTER_DIR / fname


def _ensure_paan_upright(paan_rgba: Image.Image) -> Image.Image:
    """Ensure an extracted heart/paan RGBA motif has its two rounded lobes at TOP and single pointed tip at BOTTOM."""
    rgba = paan_rgba.convert("RGBA")
    bbox = rgba.getbbox()
    if bbox:
        rgba = rgba.crop(bbox)
    w, h = rgba.size
    if w < 12 or h < 12:
        return rgba
    alpha = rgba.getchannel("A")
    # Measure horizontal span in upper band (12%..38%) vs lower band (62%..88%)
    def _band_width(y0: int, y1: int) -> float:
        widths: list[int] = []
        for y in range(max(0, y0), min(h, y1)):
            xs = [x for x in range(w) if alpha.getpixel((x, y)) > 32]
            if xs:
                widths.append(xs[-1] - xs[0] + 1)
        return (sum(widths) / len(widths)) if widths else 0.0

    top_w = _band_width(int(h * 0.12), int(h * 0.38))
    bot_w = _band_width(int(h * 0.62), int(h * 0.88))
    # Upright heart (♥) is wider near top lobes and narrower toward bottom pointed tip.
    if bot_w > top_w * 1.08:
        rgba = rgba.rotate(180, expand=True)
        bbox2 = rgba.getbbox()
        if bbox2:
            rgba = rgba.crop(bbox2)
    return rgba


def _prepare_embroidery_ref_for_view(emb_item: dict[str, Any], view: str) -> tuple[Image.Image, bool]:
    """Return `(reference_image, is_upright_back_sheet)` for Gemini embroidery generation.

    For `back` view, if an extracted `{id}_paan.png` exists, compose a clean upright studio sheet
    (horizontal collar strip at top + upright heart-shaped paan pointing straight DOWN below) so
    Gemini never copies an upside-down folded-cloth paan orientation.
    """
    raw_path = EMB_DIR / emb_item["filename"]
    if view == "back":
        emb_id = emb_item["id"]
        paan_path = EMB_DIR / f"{emb_id}_paan.png"
        strip_path = EMB_DIR / f"{emb_id}_strip.png"
        if paan_path.is_file():
            try:
                canvas = Image.new("RGBA", (512, 512), (255, 255, 255, 255))
                if strip_path.is_file():
                    strip = Image.open(strip_path).convert("RGBA")
                    sb = strip.getbbox()
                    if sb:
                        strip = strip.crop(sb)
                    strip = ImageOps.contain(strip, (440, 88), Image.Resampling.LANCZOS)
                    sx = (512 - strip.width) // 2
                    sy = 42
                    canvas.alpha_composite(strip, (sx, sy))
                paan = _ensure_paan_upright(Image.open(paan_path))
                paan = ImageOps.contain(paan, (290, 290), Image.Resampling.LANCZOS)
                px = (512 - paan.width) // 2
                py = 178 + max(0, (290 - paan.height) // 2)
                canvas.alpha_composite(paan, (px, py))
                return canvas.convert("RGB"), True
            except Exception:
                pass
    return Image.open(raw_path).convert("RGB"), False


# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------

def _build_headwear_clause(
    view: str,
    topi_style: str,
    topi_ref_img_num: Optional[int] = None,
    orig_photo_img_num: Optional[int] = None,
    is_customize: bool = False,
    headwear_name: Optional[str] = None,
    headwear_notes: Optional[str] = None,
    topi_ref2_img_num: Optional[int] = None,
) -> Optional[str]:
    topi = _normalize_topi_style(topi_style)
    if topi == "original":
        if is_customize and orig_photo_img_num:
            if view == "front":
                return (
                    f"HEADWEAR / TOPI (from Image {orig_photo_img_num} — RESTORE CUSTOMER'S ORIGINAL HEAD/TOPI): "
                    f"Replace ONLY the headwear on top of the customer's head with the customer's EXACT original topi/hair/head "
                    f"from Image {orig_photo_img_num}, keeping the face, expression, glasses, beard, outfit, and background from Image 1."
                )
            return (
                f"HEADWEAR / TOPI (from Image {orig_photo_img_num} — RESTORE CUSTOMER'S ORIGINAL BACK OF HEAD/TOPI): "
                f"Restore the customer's EXACT original back of head/hair/topi from Image {orig_photo_img_num}, "
                "keeping the outfit, collar, posture, and background from Image 1."
            )
        return None

    note_suffix = f" ({headwear_notes})" if headwear_notes else ""

    if topi == "topi":
        if headwear_name and topi_ref_img_num:
            design_ref = f"Image {topi_ref_img_num} ('{headwear_name}'{note_suffix})"
        elif topi_ref_img_num:
            design_ref = f"Image {topi_ref_img_num}"
        else:
            design_ref = "traditional Dawoodi Bohra crocheted white-and-gold topi"

        if view == "front":
            return (
                "HEADWEAR / TOPI (DAWOODI BOHRA TOPI — STRICTLY PRESERVE CUSTOMER'S EXISTING WEARING STYLE): "
                "CRITICAL WEARING-STYLE RULE: First check whether the customer in Image 1 is ALREADY wearing a Topi (cap) on their head. "
                "• IF THE CUSTOMER IN IMAGE 1 IS ALREADY WEARING A TOPI: DO NOT change their wearing style, silhouette, height, width, tilt/angle, "
                "forehead rim line, ear clearance, or how the Topi sits on their head! Keep the EXACT outer shape, size, angle, position, and wearing fit "
                f"of the customer's existing Topi from Image 1 100% IDENTICAL, and ONLY change/re-skin the surface embroidery/crochet DESIGN, weave pattern, "
                f"decorative border band, scalloped rim trim, and thread colors onto that EXACT Topi silhouette to match {design_ref}! "
                "• ONLY IF THE CUSTOMER IN IMAGE 1 IS BARE-HEADED (no topi) or wearing a turban/pagri/pheta: place ONE naturally fitted flat-topped cylindrical "
                f"Dawoodi Bohra Topi matching {design_ref}'s exact pattern, weave, border band, and colors snugly on the crown above the forehead and ears. "
                f"Use {design_ref} STRICTLY for the Topi's surface embroidery/crochet pattern and colors (never copy its camera angle, extra height, background, or extra caps). "
                "Keep the customer's exact face, eyes, expression, glasses, beard, hair visible below the rim, ears, skin tone, and natural lighting 100% unchanged from Image 1."
            )
        return (
            "HEADWEAR / TOPI (DAWOODI BOHRA TOPI — BACK VIEW — STRICTLY PRESERVE CUSTOMER'S EXISTING WEARING STYLE): "
            "CRITICAL WEARING-STYLE RULE: If the customer in Image 1 is ALREADY wearing a Topi from behind, keep the EXACT silhouette, height, width, tilt, "
            f"and wearing position of their existing Topi from Image 1 100% IDENTICAL, and ONLY change the surface crochet/embroidery DESIGN, pattern, border, "
            f"and colors on that exact Topi to match {design_ref}! "
            f"ONLY if the customer in Image 1 is bare-headed or wearing a turban/pagri/pheta, place ONE naturally fitted Bohra Topi matching {design_ref} neatly on the crown. "
            "Keep the neck, hair below the rim, ears, shoulders, posture, and background 100% unchanged from Image 1."
        )

    if topi == "pagri":
        design_label = f"Image {topi_ref_img_num} ('{headwear_name}'{note_suffix})" if (headwear_name and topi_ref_img_num) else (f"Image {topi_ref_img_num}" if topi_ref_img_num else "traditional Dawoodi Bohra Pagri")
        if topi_ref2_img_num:
            fit_clause_front = (
                f"EXACT PAGRI WEARING-STYLE & HEAD-FIT TEMPLATE (CRITICAL — FOLLOW Image {topi_ref2_img_num} EXACTLY): "
                f"Look closely at Image {topi_ref2_img_num} which shows the EXACT authentic way a Dawoodi Bohra Pagri is worn on the head! "
                f"Match THAT EXACT head-fit, silhouette, proportion, and wrap structure from Image {topi_ref2_img_num}: "
                "(1) A smooth, crisp, plump rounded outer Pagri roll arching symmetrically from RIGHT AT THE TOP EDGE OF THE LEFT EAR, smoothly up and over the ENTIRE CROWN "
                "(completely enclosing the crown smoothly — NOT perched high like a floating ring and NOT exposing any green/patterned topi dome sticking out of the top), "
                "and curving cleanly down to RIGHT AT THE TOP EDGE OF THE RIGHT EAR; "
                "(2) Tucked neatly inside the front of the outer arch, a taut, flat, finely horizontally pleated/folded inner cloth forehead wrap curving cleanly across the upper forehead above the eyebrows/glasses! "
                f"Use Image {topi_ref2_img_num} STRICTLY for the Pagri's exact wearing style, shape, low ear-to-ear fit, and inner forehead wrap structure (NEVER copy any skin, ears, or background from Image {topi_ref2_img_num}). "
                f"Use {design_label} STRICTLY for the Pagri's fabric COLOR, weave, sheen, and surface design applied onto that exact wearing silhouette from Image {topi_ref2_img_num}!"
            )
            fit_clause_back = (
                f"Match the exact low, snug, ear-to-ear arched Dawoodi Bohra Pagri wearing style and smooth rounded crown silhouette of Image {topi_ref2_img_num} from the back view "
                f"(enclosing the entire crown cleanly down to just above the nape and upper ear edges — NOT perched high and NOT with a protruding topi dome), "
                f"tailored in the exact Pagri cloth color, sheen, and texture from {design_label}!"
            )
        else:
            fit_clause_front = (
                "EXACT PAGRI CONSTRUCTION & FIT: "
                "(1) OUTER ARCHED PAGRI ROLL: A smooth, crisp, plump, tautly wrapped rounded outer turban roll arching continuously and symmetrically from "
                "RIGHT AT THE TOP EDGE OF THE LEFT EAR, smoothly up and over the ENTIRE CROWN (cleanly enclosing the top of the head in a smooth rounded dome — "
                "NEVER perched high on top of the forehead and NEVER with a protruding green/patterned topi dome sticking out of the top), "
                "and curving cleanly down to RIGHT AT THE TOP EDGE OF THE RIGHT EAR, hugging both temples snugly. "
                "(2) INNER FOREHEAD WRAP: Tucked neatly inside the front of the outer arch is a smooth, taut, finely horizontally pleated/folded matching inner cloth wrap "
                "resting cleanly in a gentle curve across the upper forehead just above the eyebrows and glasses. "
                f"Use {design_label} STRICTLY for the Pagri's cloth color, sheen, and fabric texture applied onto this exact Dawoodi Bohra Pagri fit!"
            )
            fit_clause_back = (
                "Seated LOW, SNUG, and SYMMETRICALLY from ear to ear around the back of the head just above the nape and upper ear edges, with the smooth, crisp, "
                "plump rounded outer turban roll cleanly enclosing the entire crown from behind (NOT perched high and NOT with an exposed topi dome sticking out of the top), "
                f"in the exact cloth color and texture from {design_label}!"
            )
        if view == "front":
            return (
                "HEADWEAR / PAGRI (AUTHENTIC DAWOODI BOHRA PAGRI — EXACT SNUG EAR-TO-EAR SETTING): "
                f"Dress the customer's head in an authentic Dawoodi Bohra PAGRI. {fit_clause_front} "
                "Blend naturally with the customer's studio lighting and a soft realistic shadow along the forehead edge. "
                "Keep the customer's exact face, eyes, expression, glasses, eyebrows, beard, ears, skin tone, and background 100% unchanged from Image 1."
            )
        return (
            "HEADWEAR / PAGRI (AUTHENTIC DAWOODI BOHRA PAGRI — BACK VIEW): Dress the back of the customer's head in that exact authentic Dawoodi Bohra PAGRI. "
            f"{fit_clause_back} Keep the neck, ears, shoulders, posture, and background 100% unchanged from Image 1."
        )

    # topi == "pheta"
    if headwear_name and topi_ref_img_num:
        ref_note = (
            f" Look closely at the EXACT Dawoodi Bohra PHETA design, woven zari brocade pattern, folds, and color "
            f"in Image {topi_ref_img_num} ('{headwear_name}'{note_suffix}). Reproduce THAT EXACT Pheta design, weave, and color "
            f"on the customer's head (use Image {topi_ref_img_num} ONLY as the Pheta headwear design reference — never copy any other person or background)."
        )
    elif topi_ref_img_num and topi_ref2_img_num:
        ref_note = (
            f" Match the EXACT ceremonial Dawoodi Bohra PHETA shown in Image {topi_ref_img_num} and Image {topi_ref2_img_num}."
        )
    elif topi_ref_img_num:
        ref_note = (
            f" Match the EXACT ceremonial Dawoodi Bohra PHETA shown in Image {topi_ref_img_num} — "
            f"its exact woven zari brocade color, weave texture, and structured rounded oval turban shape."
        )
    else:
        ref_note = ""

    if view == "front":
        return (
            "HEADWEAR / PHETA (DAWOODI BOHRA PHETA): "
            "Dress the customer's head in the authentic ceremonial Dawoodi Bohra PHETA — the iconic structured, rounded oval ceremonial "
            f"turban-cap with smooth overlapping front wrap folds.{ref_note} "
            "Seat this Pheta naturally, level, and proportionately on the customer's head above the forehead and ears with realistic "
            "studio highlights and shadows matching Image 1. Keep the customer's exact face, eyes, expression, glasses, beard, ears, skin tone, "
            "and background 100% unchanged from Image 1."
        )
    return (
        "HEADWEAR / PHETA (DAWOODI BOHRA PHETA — BACK VIEW): "
        "Dress the back of the customer's head in that exact authentic ceremonial Dawoodi Bohra PHETA — the structured rounded oval "
        f"ceremonial turban-cap seated neatly above the back of the neck and ears.{ref_note} "
        "Keep the neck, ears, shoulders, posture, and background 100% unchanged from Image 1."
    )


def _build_dress_prompt(
    view: str,
    has_back_master: bool,
    fabric_name: Optional[str] = None,
    fabric_category: Optional[str] = None,
    fabric_notes: Optional[str] = None,
    izar_style: str = DEFAULT_IZAR_STYLE,
    outfit_mode: str = DEFAULT_OUTFIT_MODE,
    izar_fabric_name: Optional[str] = None,
    izar_fabric_notes: Optional[str] = None,
    topi_style: str = DEFAULT_TOPI_STYLE,
    has_topi_ref: bool = False,
    has_topi_ref2: bool = False,
    headwear_name: Optional[str] = None,
    headwear_notes: Optional[str] = None,
    kurta_length: str = DEFAULT_KURTA_LENGTH,
    saya_length: str = DEFAULT_SAYA_LENGTH,
) -> str:
    mode = _normalize_outfit_mode(outfit_mode)
    is_kurta_only = mode == "kurta_only"
    is_sherwani = mode == "sherwani"
    k_len = _normalize_kurta_length(kurta_length)
    s_len = _normalize_saya_length(saya_length)
    k_len_prompt = KURTA_LENGTHS[k_len]["prompt"]
    s_len_prompt = SAYA_LENGTHS[s_len]["prompt"]
    has_fabric = bool(fabric_name)
    cat = fabric_category or ("kurta" if is_kurta_only else "saya_kurta")
    note_str = f" ({fabric_notes})" if fabric_notes else ""
    izar = _normalize_izar_style(izar_style)
    has_izar_fabric = bool(izar_fabric_name) and izar != "original"
    izar_note_str = f" ({izar_fabric_notes})" if izar_fabric_notes else ""
    topi = _normalize_topi_style(topi_style)
    use_topi_ref = bool(has_topi_ref and topi != "original")
    use_topi_ref2 = bool(has_topi_ref2 and use_topi_ref and topi == "pagri")

    next_img = 3
    fabric_img_num = None
    if has_fabric:
        fabric_img_num = next_img
        next_img += 1
    izar_fab_img_num = None
    if has_izar_fabric:
        izar_fab_img_num = next_img
        next_img += 1
    topi_ref_img_num = None
    if use_topi_ref:
        topi_ref_img_num = next_img
        next_img += 1
    topi_ref2_img_num = None
    if use_topi_ref2:
        topi_ref2_img_num = next_img
        next_img += 1

    headwear_clause_raw = _build_headwear_clause(
        view,
        topi,
        topi_ref_img_num=topi_ref_img_num,
        is_customize=False,
        headwear_name=headwear_name,
        headwear_notes=headwear_notes,
        topi_ref2_img_num=topi_ref2_img_num,
    )
    headwear_clause = (headwear_clause_raw + " ") if headwear_clause_raw else ""
    front_head_keep = (
        "Preserve the customer's exact face, expression, glasses, topi (cap), beard, skin tone, hands, body proportions, "
        if topi == "original"
        else "Preserve the customer's exact face, expression, eyes, glasses, beard, ears, skin tone, hands, body proportions, "
    )
    back_head_keep = (
        "Preserve the customer's exact back of head/topi, shoulders, body proportions, posture, arms, hands, feet/shoes, and the ENTIRE "
        if topi == "original"
        else "Preserve the customer's exact back of neck, ears, shoulders, body proportions, posture, arms, hands, feet/shoes, and the ENTIRE "
    )

    garment_label = (
        "Sherwani"
        if is_sherwani
        else ("Bohra Kurta" if is_kurta_only else "Bohra Kurta Saya")
    )

    if izar == "original":
        lower_bottom_clause = (
            "LOWER BOTTOM / PANTS (CRITICAL — KEEP CUSTOMER'S OWN PANTS): Preserve the customer's EXACT original "
            f"jeans, trousers, or lower pants visible below the {garment_label} hem 100% UNCHANGED from Image 1 — keep the "
            "exact same fabric (e.g. denim/jeans/trousers), color, fit, cuffs, and shoes/socks from Image 1. "
            "DO NOT replace the customer's jeans or trousers with white izar trousers (completely ignore any trousers/izar shown in Image 2). "
        )
    else:
        style_info = IZAR_STYLES[izar]
        if izar_fab_img_num:
            upper_fabric_rule = (
                f"the separate fabric from Image {fabric_img_num}"
                if fabric_img_num
                else "plain crisp white traditional cotton"
            )
            lower_bottom_clause = (
                f"LOWER BOTTOM / IZAR ({style_info['label']} in FABRIC from Image {izar_fab_img_num} — '{izar_fabric_name}'{izar_note_str}): "
                f"Dress ONLY the customer's lower legs visible below the {garment_label} hem in {style_info.get('cut_prompt', style_info['prompt'])}, "
                f"tailored specifically from the EXACT fabric color, weave, texture, and pattern shown in Image {izar_fab_img_num}. "
                f"CRITICAL FABRIC SEPARATION: Apply Image {izar_fab_img_num} STRICTLY ONLY to the lower Izar trousers below the {garment_label} hem — "
                f"NEVER apply Image {izar_fab_img_num}'s fabric, color, or pattern to the upper {garment_label} (the upper {garment_label} MUST remain {upper_fabric_rule}). "
                "Keep the customer's exact shoes/socks/feet and floor 100% unchanged from Image 1. "
            )
        else:
            lower_bottom_clause = (
                f"LOWER BOTTOM / IZAR ({style_info['label']}): Dress ONLY the customer's lower legs visible below the "
                f"{garment_label} hem in {style_info['prompt']}. Keep the customer's exact shoes/socks/feet and floor 100% unchanged from Image 1. "
            )

    if is_sherwani:
        if view == "front":
            if has_fabric:
                fabric_clause = (
                    f"Image {fabric_img_num} is the selected SHERWANI FABRIC SWATCH ('{fabric_name}'{note_str}). "
                    f"Look closely at the exact fabric color, weave, texture, brocade, jacquard, or motif pattern in Image {fabric_img_num}. "
                    f"Tailor the ENTIRE ceremonial Sherwani coat from that EXACT fabric material shown in Image {fabric_img_num}, preserving realistic pattern scale, "
                    "structured tailoring seams, natural folds, and studio lighting from Image 1. "
                )
            else:
                fabric_clause = (
                    "Tailor the ceremonial Sherwani coat in rich crisp ivory/white traditional jacquard/cotton-silk suiting with structured tailored shoulders and clean drape. "
                )
            return (
                "Image 1 is a full-length FRONT photograph of a customer standing in front of a standee camera. "
                "Image 2 is a reference photograph for traditional South Asian / Bohra standing-collar tailoring proportion. "
                "OUTFIT STYLE (CRITICAL — TRADITIONAL CEREMONIAL SHERWANI COAT): Edit Image 1 to dress the customer in an authentic tailored ceremonial SHERWANI "
                "(a structured long Indian/Bohra tailored Sherwani coat with a crisp high standing Mandarin/band collar, neat full-length center-front button closure with subtle front slit near the bottom hem, "
                "clean structured shoulders, chest welt pocket, and tailored long sleeves — NOT an open-front loose saya robe and NOT a casual shirt). "
                f"GARMENT LENGTH (CRITICAL): Tailor the Sherwani coat strictly to {s_len_prompt}. "
                f"{fabric_clause}"
                f"{lower_bottom_clause}"
                f"{headwear_clause}"
                f"{front_head_keep}"
                "posture, feet/socks/shoes, and the ENTIRE background, floor, wall, and lighting 100% unchanged from Image 1. "
                "Keep the Sherwani standing collar, front placket, sleeves, and cuffs clean tailored fabric with NO extra embroidery or colored makhi trim yet "
                "(so embroidery and trim can be customized cleanly afterwards). "
                "Do not transfer the identity or background of Image 2. "
                "Output one photorealistic full-length front photograph with no text or logos."
            )

        if has_fabric:
            fabric_clause = (
                f"Image {fabric_img_num} is the selected SHERWANI FABRIC SWATCH ('{fabric_name}'{note_str}). "
                f"Tailor the ENTIRE Sherwani coat from the back in that EXACT fabric color, weave, texture, and pattern shown in Image {fabric_img_num}. "
            )
        else:
            fabric_clause = (
                "Tailor the ceremonial Sherwani coat from the back in rich crisp ivory/white traditional structured suiting with tailored back center seam and clean drape. "
            )
        return (
            "Image 1 is a full-length BACK photograph of a customer standing facing away from the standee camera. "
            "Image 2 is a reference photograph for collar and tailoring consistency. "
            "OUTFIT STYLE (CRITICAL — TRADITIONAL CEREMONIAL SHERWANI COAT — BACK VIEW): Edit Image 1 to dress the customer from the back in an authentic tailored ceremonial SHERWANI coat "
            "(structured tailored coat silhouette with high standing band collar, tailored back seams/vent, and long sleeves). "
            f"GARMENT LENGTH (CRITICAL): Tailor the Sherwani coat from the back strictly to {s_len_prompt}. "
            f"{fabric_clause}"
            f"{lower_bottom_clause}"
            f"{headwear_clause}"
            f"{back_head_keep}"
            "background, wall, floor, and lighting 100% unchanged from Image 1. "
            "Keep the upper back panel, back of the standing collar, sleeves, and sleeve cuffs clean tailored fabric with NO embroidery and NO colored trim yet. "
            "Do not add text or logos. Output one photorealistic full-length back photograph."
        )

    if is_kurta_only:
        if view == "front":
            if has_fabric:
                fabric_clause = (
                    f"Image {fabric_img_num} is the selected KURTA FABRIC SWATCH ('{fabric_name}'{note_str}). "
                    f"Look closely at the exact fabric color, weave, texture, self-design, stripe, or motif pattern in Image {fabric_img_num}. "
                    f"Tailor the ENTIRE Bohra Kurta from that EXACT fabric material shown in Image {fabric_img_num}, preserving realistic pattern scale, "
                    "weave texture, natural draping folds, and studio lighting from Image 1. "
                )
            else:
                fabric_clause = (
                    "Tailor the Bohra Kurta in crisp plain white traditional cotton matching the clean tailoring and drape of the inner kurta in Image 2. "
                )
            return (
                "Image 1 is a full-length FRONT photograph of a customer standing in front of a standee camera. "
                "Image 2 is a reference photograph of traditional Dawoodi Bohra attire for authentic collar, placket, sleeve, and tailoring proportion. "
                "OUTFIT STYLE (CRITICAL — KURTA ONLY, NO OUTER SAYA COAT): Edit Image 1 to dress the customer in ONLY a traditional Dawoodi Bohra KURTA "
                "(a tailored straight-cut Bohra kurta with a crisp standing band collar, neat front vertical button placket, side slits, and long sleeves). "
                "DO NOT add an outer open-front saya coat/robe over the kurta — show ONLY the single Bohra Kurta clearly! "
                f"KURTA LENGTH (CRITICAL): Tailor the Kurta strictly to {k_len_prompt}. "
                f"{fabric_clause}"
                f"{lower_bottom_clause}"
                f"{headwear_clause}"
                f"{front_head_keep}"
                "posture, feet/socks/shoes, and the ENTIRE background, floor, wall, and lighting 100% unchanged from Image 1. "
                "Keep the kurta standing collar, front button placket, sleeves, and sleeve cuffs clean tailored fabric with NO embroidery and NO colored makhi trim yet "
                "(so embroidery and makhi color can be customized cleanly afterwards). "
                "Do not transfer the identity or background of Image 2. "
                "Output one photorealistic full-length front photograph with no text or logos."
            )

        if has_fabric:
            fabric_clause = (
                f"Image {fabric_img_num} is the selected KURTA FABRIC SWATCH ('{fabric_name}'{note_str}). "
                f"Tailor the ENTIRE Bohra Kurta from the back in that EXACT fabric color, weave, texture, and design pattern shown in Image {fabric_img_num}. "
            )
        else:
            fabric_clause = (
                "Tailor the Bohra Kurta from the back in crisp plain white traditional cotton with smooth tailored drape. "
            )
        return (
            "Image 1 is a full-length BACK photograph of a customer standing facing away from the standee camera. "
            "Image 2 is a reference photograph of traditional Dawoodi Bohra attire for collar and tailoring consistency. "
            "OUTFIT STYLE (CRITICAL — KURTA ONLY, NO OUTER SAYA COAT): Edit Image 1 to dress the customer from the back in ONLY a traditional Dawoodi Bohra KURTA "
            "(straight-cut kurta with standing band collar and long sleeves — NO outer long saya robe). "
            f"KURTA LENGTH (CRITICAL): Tailor the Kurta from the back strictly to {k_len_prompt}. "
            f"{fabric_clause}"
            f"{lower_bottom_clause}"
            f"{headwear_clause}"
            f"{back_head_keep}"
            "background, wall, floor, and lighting 100% unchanged from Image 1. "
            "Keep the upper back panel, back of the standing collar, sleeves, and sleeve cuffs clean tailored fabric with NO embroidery and NO colored trim yet. "
            "Do not add text or logos. Output one photorealistic full-length back photograph."
        )

    if view == "front":
        if has_fabric:
            target_area = {
                "saya_kurta": "BOTH the outer open-front saya robe AND the inner kurta",
                "saya": "ONLY the outer open-front saya robe (keeping the inner kurta plain crisp white cotton)",
                "kurta": "ONLY the inner kurta underneath (keeping the outer open-front saya robe plain crisp white cotton)",
            }.get(cat, "both the outer saya robe and inner kurta")
            fabric_clause = (
                f"Image {fabric_img_num} is the selected FABRIC SWATCH ('{fabric_name}'{note_str}). "
                f"Look closely at the exact fabric color, weave, texture, self-design, stripe, or motif pattern in Image {fabric_img_num}. "
                f"Tailor {target_area} from that EXACT fabric material shown in Image {fabric_img_num}, preserving realistic pattern scale, "
                "weave texture, natural draping folds, and studio lighting from Image 1. "
                "Use Image 2 ONLY for the authentic Dawoodi Bohra Kurta Saya cut, length, silhouette, standing collar, front opening, and long sleeves. "
            )
            plain_zone_clause = (
                "Keep the saya collar, front opening edges, inner kurta placket, sleeves, and sleeve cuffs clean tailored fabric "
                "with NO embroidery and NO colored makhi trim yet (so embroidery and makhi color can be customized cleanly afterwards). "
            )
        else:
            fabric_clause = (
                "Edit Image 1 ONLY to dress the customer in this exact plain white Bohra Kurta Saya outfit matching the cut, "
                "length, silhouette, and natural fabric drape of Image 2. "
            )
            plain_zone_clause = (
                "Keep the saya collar, front opening edges, inner kurta placket, sleeves, and sleeve cuffs PLAIN crisp white cotton with "
                "clean tailoring seams and NO embroidery and NO colored makhi trim yet (so embroidery and makhi color can be "
                "customized cleanly afterwards). "
            )

        length_clause = (
            f"GARMENT LENGTHS (CRITICAL): Tailor the OUTER open-front Saya robe strictly to {s_len_prompt}, "
            f"and tailor the INNER Kurta visible through the front opening strictly to {k_len_prompt}. "
        )
        return (
            "Image 1 is a full-length FRONT photograph of a customer standing in front of a standee camera. "
            "Image 2 is the master reference photograph of a traditional Dawoodi Bohra Kurta Saya outfit "
            "(inner kurta with standing collar and front button placket, and long tailored open-front saya coat "
            "with standing band collar and long sleeves). "
            f"{length_clause}"
            f"{fabric_clause}"
            f"{lower_bottom_clause}"
            f"{headwear_clause}"
            f"{front_head_keep}"
            "posture, feet/socks/shoes, and the ENTIRE background, floor, wall, and lighting 100% unchanged from Image 1. "
            f"{plain_zone_clause}"
            "Do not transfer the identity or background of Image 2. "
            "Output one photorealistic full-length front photograph with no text or logos."
        )

    master_desc = (
        "Image 2 is the master reference photograph of the BACK of the traditional Dawoodi Bohra Kurta Saya outfit."
        if has_back_master
        else "Image 2 shows the master front reference of the traditional Dawoodi Bohra Kurta Saya outfit for length, collar, silhouette, and tailoring consistency."
    )
    if has_fabric:
        target_area = (
            "the visible outer saya robe from the back"
            if cat in ("saya_kurta", "saya")
            else "any visible inner kurta collar/hem while keeping the outer back saya crisp plain white cotton"
        )
        fabric_clause = (
            f"Image {fabric_img_num} is the selected FABRIC SWATCH ('{fabric_name}'{note_str}). "
            f"Tailor {target_area} in that EXACT fabric color, weave, texture, and design pattern shown in Image {fabric_img_num}, "
            "matching the full calf/ankle length, long sleeves, standing band collar, and tailored drape of Image 2. "
        )
        plain_zone_clause = (
            "Keep the upper back panel, back of the standing collar, sleeves, and sleeve cuffs clean tailored fabric with NO embroidery "
            "and NO colored trim yet. "
        )
    else:
        fabric_clause = (
            "Edit Image 1 ONLY to dress the customer from the back in this exact plain white Bohra Saya robe, "
            "matching the crisp white cotton fabric, full calf/ankle length, long sleeves, standing band collar, and tailored drape of Image 2. "
        )
        plain_zone_clause = (
            "Keep the upper back panel, back of the standing collar, sleeves, and sleeve cuffs PLAIN smooth white cotton with NO embroidery "
            "and NO colored trim yet. "
        )
    back_length_clause = f"GARMENT LENGTH (CRITICAL): Tailor the outer Saya robe from the back strictly to {s_len_prompt}. "
    return (
        f"Image 1 is a full-length BACK photograph of a customer standing facing away from the standee camera. "
        f"{master_desc} "
        f"{back_length_clause}"
        f"{fabric_clause}"
        f"{lower_bottom_clause}"
        f"{headwear_clause}"
        f"{back_head_keep}"
        "background, wall, floor, and lighting 100% unchanged from Image 1. "
        f"{plain_zone_clause}"
        "Do not add text or logos. Output one photorealistic full-length back photograph."
    )


def _build_customize_prompt(
    view: str,
    embroidery_name: Optional[str],
    makhi_color: Optional[str],
    makhi_color_name: Optional[str],
    fabric_name: Optional[str] = None,
    fabric_category: Optional[str] = None,
    fabric_notes: Optional[str] = None,
    has_makhi_ref: bool = False,
    reset_to_white_fabric: bool = False,
    izar_style_change: Optional[str] = None,
    has_orig_pants_ref: bool = False,
    outfit_mode: str = DEFAULT_OUTFIT_MODE,
    outfit_mode_changed: bool = False,
    izar_fabric_name: Optional[str] = None,
    izar_fabric_notes: Optional[str] = None,
    topi_style_change: Optional[str] = None,
    has_topi_ref: bool = False,
    has_topi_ref2: bool = False,
    headwear_name: Optional[str] = None,
    headwear_notes: Optional[str] = None,
    has_upright_paan_sheet: bool = False,
    kurta_length: str = DEFAULT_KURTA_LENGTH,
    saya_length: str = DEFAULT_SAYA_LENGTH,
    kurta_length_changed: bool = False,
    saya_length_changed: bool = False,
    initial_kurta_length: str = DEFAULT_KURTA_LENGTH,
    initial_saya_length: str = DEFAULT_SAYA_LENGTH,
    has_orig_legs_ref: bool = False,
) -> str:
    mode = _normalize_outfit_mode(outfit_mode)
    is_kurta_only = mode == "kurta_only"
    is_sherwani = mode == "sherwani"
    k_len = _normalize_kurta_length(kurta_length)
    s_len = _normalize_saya_length(saya_length)
    init_k_len = _normalize_kurta_length(initial_kurta_length)
    init_s_len = _normalize_saya_length(initial_saya_length)
    k_len_prompt = KURTA_LENGTHS[k_len]["prompt"]
    s_len_prompt = SAYA_LENGTHS[s_len]["prompt"]
    k_delta = KURTA_LENGTH_ORDER.index(k_len) - KURTA_LENGTH_ORDER.index(init_k_len)
    s_delta = SAYA_LENGTH_ORDER.index(s_len) - SAYA_LENGTH_ORDER.index(init_s_len)
    has_length_change = bool(
        (kurta_length_changed and mode in ("kurta_saya", "kurta_only"))
        or (saya_length_changed and mode in ("kurta_saya", "sherwani"))
    )
    has_fabric = bool(fabric_name)
    has_izar_fabric = bool(izar_fabric_name) and izar_style_change != "original"
    has_emb = bool(embroidery_name)
    has_makhi = bool(makhi_color)
    has_izar_change = bool(izar_style_change) or has_izar_fabric
    has_topi_change = bool(topi_style_change)
    use_topi_ref = bool(has_topi_ref and topi_style_change and topi_style_change != "original")
    use_topi_ref2 = bool(has_topi_ref2 and use_topi_ref and topi_style_change == "pagri")
    need_orig_ref = bool(
        (has_orig_pants_ref and (izar_style_change == "original" or topi_style_change == "original"))
        or (has_orig_legs_ref and has_length_change)
    )
    color_label = (
        f"{makhi_color_name} ({makhi_color})" if makhi_color_name else (makhi_color or "")
    )

    next_img = 2
    fabric_img_num = None
    if has_fabric:
        fabric_img_num = next_img
        next_img += 1
    izar_fab_img_num = None
    if has_izar_fabric:
        izar_fab_img_num = next_img
        next_img += 1
    emb_img_num = None
    if has_emb:
        emb_img_num = next_img
        next_img += 1
    makhi_ref_img_num = None
    if has_makhi and has_makhi_ref:
        makhi_ref_img_num = next_img
        next_img += 1
    topi_ref_img_num = None
    if use_topi_ref:
        topi_ref_img_num = next_img
        next_img += 1
    topi_ref2_img_num = None
    if use_topi_ref2:
        topi_ref2_img_num = next_img
        next_img += 1
    orig_photo_img_num = None
    if need_orig_ref:
        orig_photo_img_num = next_img
        next_img += 1
    orig_pants_img_num = orig_photo_img_num if izar_style_change == "original" else None

    if makhi_ref_img_num:
        if view == "back":
            makhi_ref_clause = (
                f" Match the EXACT top-rim back-collar placement (right where the collar top touches the neck skin) and tiny triangular picot-tooth stitch shown in Image {makhi_ref_img_num} "
                f"(use Image {makhi_ref_img_num} ONLY for the top-rim placement & stitch style; render the thread strictly in {color_label}, NOT the dark navy color of Image {makhi_ref_img_num}, and keep the customer and background 100% from Image 1)."
            )
        else:
            makhi_ref_clause = (
                f" Match the EXACT delicate braided cord + tiny uniform triangular picot-tooth stitch construction shown in Image {makhi_ref_img_num} "
                f"(use Image {makhi_ref_img_num} ONLY for the stitch texture & craftsmanship; render the thread strictly in {color_label}, NOT the blue color of Image {makhi_ref_img_num})."
            )
    else:
        makhi_ref_clause = ""

    def _outfit_switch_instruction(v: str) -> Optional[str]:
        if not outfit_mode_changed:
            return None
        if is_sherwani:
            if v == "front":
                return (
                    "OUTFIT SILHOUETTE CHANGE (SWITCH TO TRADITIONAL CEREMONIAL SHERWANI): Replace the Kurta / Saya with an authentic tailored ceremonial SHERWANI coat "
                    "(structured tailored Indian/Bohra Sherwani with crisp high standing Mandarin/band collar, neat full-length center-front button closure with subtle bottom front vent, "
                    f"structured shoulders, chest welt pocket, and tailored long sleeves), tailored strictly to {s_len_prompt}. "
                    "Keep the customer's face, hands, posture, lower pants/izar, shoes, and background 100% unchanged."
                )
            return (
                "OUTFIT SILHOUETTE CHANGE (SWITCH TO TRADITIONAL CEREMONIAL SHERWANI — BACK VIEW): Replace the back garment with an authentic tailored ceremonial SHERWANI coat from the back "
                f"(high standing band collar, structured shoulders, clean tailored back center seam/vent, long sleeves), tailored strictly to {s_len_prompt}. "
                "Keep the customer's head/topi, posture, lower pants/izar, shoes, and background 100% unchanged."
            )
        if is_kurta_only:
            if v == "front":
                return (
                    "OUTFIT SILHOUETTE CHANGE (SWITCH TO KURTA ONLY — REMOVE OUTER SAYA): Remove the outer open-front saya robe / coat completely so the customer is "
                    "wearing ONLY a tailored straight-cut Dawoodi Bohra Kurta with its crisp standing band collar, neat vertical front button placket, "
                    f"side slits, and long sleeves, tailored strictly to {k_len_prompt}. Keep the customer's face, hands, posture, lower pants/izar, shoes, and background 100% unchanged."
                )
            return (
                "OUTFIT SILHOUETTE CHANGE (SWITCH TO KURTA ONLY — REMOVE OUTER SAYA): Replace the outer saya robe / coat with ONLY a tailored straight-cut "
                f"Dawoodi Bohra Kurta from the back (standing band collar, clean straight hem, long sleeves), tailored strictly to {k_len_prompt}. "
                "Keep the customer's head/topi, posture, lower pants/izar, shoes, and background 100% unchanged."
            )
        if v == "front":
            return (
                "OUTFIT SILHOUETTE CHANGE (SWITCH TO FULL KURTA & SAYA): Dress the customer in the traditional tailored open-front Dawoodi Bohra Saya robe "
                f"(tailored strictly to {s_len_prompt}, standing band collar, open front showing the inner kurta placket, long sleeves) neatly over the inner Kurta (tailored strictly to {k_len_prompt})."
            )
        return (
            f"OUTFIT SILHOUETTE CHANGE (SWITCH TO FULL KURTA & SAYA): Dress the back in the traditional Dawoodi Bohra Saya robe "
            f"(tailored strictly to {s_len_prompt}, standing band collar, full tailored drape, long sleeves)."
        )

    def _length_adjustment_instruction(v: str) -> Optional[str]:
        if not has_length_change:
            return None
        legs_hint = (
            f" Wherever raising/shortening the hem exposes more of the customer's legs, reveal the customer's exact original trousers/jeans from Image {orig_photo_img_num} naturally underneath."
            if (orig_photo_img_num and has_orig_legs_ref)
            else " Wherever raising/shortening the hem exposes more of the customer's legs, continue the customer's exact trousers/izar cleanly and naturally underneath."
        )
        if is_sherwani:
            direction = (
                "SIGNIFICANTLY SHORTEN / RAISE the Sherwani's bottom hem UPWARD (do NOT keep the old hem height from Image 1!)"
                if s_delta < 0
                else ("SIGNIFICANTLY LENGTHEN / EXTEND the Sherwani's bottom hem DOWNWARD (do NOT keep the shorter hem from Image 1!)" if s_delta > 0 else "Set the Sherwani's bottom hem")
            )
            return (
                f"GARMENT LENGTH ADJUSTMENT (SHERWANI LENGTH — CRITICAL): {direction} strictly to {s_len_prompt}.{legs_hint} "
                "Keep the upper Sherwani tailoring, shoulders, collar, face, shoes, and floor/background 100% consistent with Image 1."
            )
        if is_kurta_only:
            direction = (
                "SIGNIFICANTLY SHORTEN / RAISE the Kurta's horizontal bottom hem UPWARD (do NOT keep the old long hem from Image 1!)"
                if k_delta < 0
                else ("SIGNIFICANTLY LENGTHEN / EXTEND the Kurta's horizontal bottom hem DOWNWARD (do NOT keep the shorter hem from Image 1!)" if k_delta > 0 else "Set the Kurta's bottom hem")
            )
            return (
                f"GARMENT LENGTH ADJUSTMENT (KURTA LENGTH — CRITICAL): {direction} strictly to {k_len_prompt}.{legs_hint} "
                "Make the new Kurta hem height unmistakably visible relative to the customer's knees and thighs! "
                "Keep the collar, placket, sleeves, face, shoes, and background 100% consistent with Image 1."
            )
        if v == "front":
            clauses = []
            if kurta_length_changed:
                k_dir = (
                    "SIGNIFICANTLY SHORTEN / RAISE the INNER KURTA's horizontal bottom hem (visible down the center front opening between the left and right outer Saya panels) UPWARD"
                    if k_delta < 0
                    else "SIGNIFICANTLY LENGTHEN / EXTEND the INNER KURTA's horizontal bottom hem (visible down the center front opening between the left and right outer Saya panels) DOWNWARD"
                )
                clauses.append(
                    f"(1) INNER KURTA HEM (MUST CLEARLY MOVE!): {k_dir} strictly to {k_len_prompt}! "
                    "Do NOT leave the inner Kurta hem at the old height from Image 1 — make the inner Kurta's horizontal bottom hem line clearly and unmistakably visible at that exact target height inside the open front of the Saya (clearly revealing the trousers/izar inside the center front opening below a shorter Kurta hem, or extending the inner Kurta cleanly down to the target height when lengthened)!"
                )
            if saya_length_changed:
                s_dir = (
                    "SIGNIFICANTLY SHORTEN / RAISE the OUTER SAYA robe's bottom hem (left and right open-front panels) UPWARD"
                    if s_delta < 0
                    else "SIGNIFICANTLY LENGTHEN / EXTEND the OUTER SAYA robe's bottom hem (left and right open-front panels) DOWNWARD"
                )
                clauses.append(
                    f"(2) OUTER SAYA HEM (MUST CLEARLY MOVE!): {s_dir} strictly to {s_len_prompt}! "
                    "Do NOT leave the outer Saya hem at the old height from Image 1."
                )
            elif kurta_length_changed:
                clauses.append(
                    "(2) OUTER SAYA HEM: Keep the outer open-front Saya robe hem at its exact length from Image 1 so the difference between the adjusted INNER Kurta hem and the outer Saya hem is clearly visible inside the front opening."
                )
            return (
                "GARMENT LENGTH ADJUSTMENT (CRITICAL — MUST CLEARLY CHANGE HEM POSITION): "
                + " ".join(clauses)
                + f"{legs_hint} Keep the customer's face, body proportions, posture, sleeves, collar, shoes, and floor/background 100% unchanged from Image 1."
            )
        if not saya_length_changed:
            return None
        s_dir = (
            "SIGNIFICANTLY SHORTEN / RAISE the back bottom hem of the outer Saya robe UPWARD (do NOT keep the old hem height from Image 1!)"
            if s_delta < 0
            else "SIGNIFICANTLY LENGTHEN / EXTEND the back bottom hem of the outer Saya robe DOWNWARD (do NOT keep the old hem height from Image 1!)"
        )
        return (
            f"GARMENT LENGTH ADJUSTMENT (CRITICAL — BACK SAYA HEM LENGTH): {s_dir} strictly to {s_len_prompt}.{legs_hint} "
            "Keep the customer's head, shoulders, sleeves, shoes, and floor/background 100% unchanged from Image 1."
        )

    def _fabric_instruction(v: str) -> str:
        if reset_to_white_fabric:
            if is_sherwani:
                area = "the entire ceremonial Sherwani coat"
            elif is_kurta_only:
                area = "the entire Bohra Kurta"
            else:
                area = (
                    "BOTH the outer open-front saya robe AND the inner kurta"
                    if v == "front"
                    else "the visible outer saya robe from the back"
                )
            return (
                f"FABRIC RESET TO PLAIN WHITE: Replace the current garment fabric/pattern on {area} completely with "
                "clean, plain crisp white/ivory traditional tailored cloth, "
                "preserving all natural tailoring seams, draping folds, shadows, and lighting from Image 1."
            )
        cat = fabric_category or ("kurta" if is_kurta_only else "saya_kurta")
        if is_sherwani:
            target_area = "the ENTIRE ceremonial Sherwani coat"
        elif is_kurta_only:
            target_area = "the ENTIRE Bohra Kurta"
        elif v == "front":
            target_area = {
                "saya_kurta": "BOTH the outer open-front saya robe AND the inner kurta",
                "saya": "ONLY the outer open-front saya robe (keeping the inner kurta plain crisp white)",
                "kurta": "ONLY the inner kurta underneath (keeping the outer open-front saya robe plain crisp white)",
            }.get(cat, "the kurta and saya")
        else:
            target_area = (
                "the visible outer saya robe from the back"
                if cat in ("saya_kurta", "saya")
                else "any visible inner kurta collar/hem while keeping the outer back saya crisp white"
            )
        note_str = f" ({fabric_notes})" if fabric_notes else ""
        return (
            f"FABRIC (from Image {fabric_img_num} — '{fabric_name}'{note_str}): Look closely at the fabric color, weave, "
            f"texture, and design/pattern in Image {fabric_img_num}. Replace the existing garment fabric on {target_area} "
            "completely with that EXACT fabric material, maintaining realistic pattern scale, natural tailoring seams, "
            "draping folds, shadows, and lighting from Image 1."
        )

    def _izar_instruction() -> Optional[str]:
        if not has_izar_change:
            return None
        garment_name = "Sherwani" if is_sherwani else ("Kurta" if is_kurta_only else "Kurta Saya")
        if izar_style_change == "original":
            if orig_pants_img_num:
                return (
                    f"LOWER BOTTOM / PANTS (from Image {orig_pants_img_num} — RESTORE CUSTOMER'S OWN PANTS): "
                    f"Replace ONLY the lower trousers visible below the {garment_name} hem with the customer's EXACT original "
                    f"jeans/pants from Image {orig_pants_img_num} (matching the exact denim/fabric, color, fit, cuffs, and shoes "
                    f"visible in Image {orig_pants_img_num}). Keep the upper {garment_name}, hem length, face, and background from Image 1."
                )
            return (
                f"LOWER BOTTOM / PANTS: Keep the customer's own original jeans/pants visible below the {garment_name} hem unchanged."
            )
        style_key = _normalize_izar_style(izar_style_change or "parallel_izar")
        style_info = IZAR_STYLES[style_key]
        if izar_fab_img_num:
            iz_note = f" ({izar_fabric_notes})" if izar_fabric_notes else ""
            upper_fabric_rule = (
                f"the separate fabric from Image {fabric_img_num}"
                if fabric_img_num
                else ("plain crisp white cotton" if reset_to_white_fabric else "its existing fabric from Image 1 100% unchanged")
            )
            return (
                f"LOWER BOTTOM / IZAR ({style_info['label']} tailored in FABRIC from Image {izar_fab_img_num} — '{izar_fabric_name}'{iz_note}): "
                f"Replace ONLY the lower pants/trousers visible below the {garment_name} hem with {style_info.get('cut_prompt', style_info['prompt'])}, "
                f"tailored specifically from the EXACT fabric color, weave, texture, and pattern shown in Image {izar_fab_img_num} "
                "(maintaining realistic pattern scale, draping folds, shadows, and studio lighting). "
                f"CRITICAL FABRIC SEPARATION: Apply Image {izar_fab_img_num} STRICTLY ONLY to the lower Izar trousers below the {garment_name} hem — "
                f"NEVER apply Image {izar_fab_img_num}'s color, weave, or pattern to the upper {garment_name} (keep the upper {garment_name} strictly {upper_fabric_rule}). "
                f"Keep the shoes/socks, posture, and floor 100% identical to Image 1."
            )
        return (
            f"LOWER BOTTOM / IZAR ({style_info['label']}): Replace ONLY the lower pants/trousers visible below the {garment_name} hem "
            f"with {style_info['prompt']}. Keep the {garment_name} length/hem, shoes/socks, posture, and floor 100% identical to Image 1."
        )

    keep_trousers_word = "" if (has_izar_change or has_length_change or outfit_mode_changed) else "trousers, "
    keep_topi_front_word = "" if has_topi_change else "topi, "
    keep_head_back_word = "neck, ears, " if has_topi_change else "head/topi, "
    edit_zones_word = "garment silhouette, hem length, headwear/topi, fabric, lower-bottom, embroidery, and makhi trim zones" if has_topi_change else "garment silhouette, hem length, fabric, lower-bottom, embroidery, and makhi trim zones"
    izar_part = _izar_instruction()
    outfit_part = _outfit_switch_instruction(view)
    length_part = _length_adjustment_instruction(view)
    topi_part = (
        _build_headwear_clause(
            view,
            topi_style_change or DEFAULT_TOPI_STYLE,
            topi_ref_img_num=topi_ref_img_num,
            orig_photo_img_num=orig_photo_img_num,
            is_customize=True,
            headwear_name=headwear_name,
            headwear_notes=headwear_notes,
            topi_ref2_img_num=topi_ref2_img_num,
        )
        if has_topi_change
        else None
    )
    garment_desc = (
        "traditional ceremonial Sherwani"
        if is_sherwani
        else ("traditional Dawoodi Bohra Kurta" if is_kurta_only else "traditional Dawoodi Bohra Kurta Saya")
    )

    folds_keep_phrase = (
        "the entire room/wall/floor background, and lighting 100% IDENTICAL to Image 1."
        if (has_length_change or outfit_mode_changed)
        else "the entire room/wall/floor background, lighting, and natural cloth folds 100% IDENTICAL to Image 1."
    )
    if view == "front":
        parts = [
            f"Image 1 is a full-length FRONT photograph of a customer wearing a {garment_desc}.",
            f"Edit Image 1 ONLY on the designated {edit_zones_word}. "
            f"Keep the customer's face, glasses, {keep_topi_front_word}beard, hands, body shape, posture, {keep_trousers_word}shoes/feet, "
            f"{folds_keep_phrase}",
        ]
        if outfit_part:
            parts.append(outfit_part)
        if length_part:
            parts.append(length_part)
        if topi_part:
            parts.append(topi_part)
        if has_fabric or reset_to_white_fabric:
            parts.append(_fabric_instruction("front"))
        else:
            parts.append(
                "FABRIC: Preserve the exact existing garment fabric color, weave, texture, and pattern from Image 1 100% unchanged."
            )
        if izar_part:
            parts.append(izar_part)
        if has_emb:
            if is_sherwani:
                parts.append(
                    f"EMBROIDERY (from Image {emb_img_num} — '{embroidery_name}'): Look closely at the embroidery pattern, motifs, stitch density, "
                    f"and thread colors in Image {emb_img_num}. Apply that EXACT border/strip embroidery design cleanly onto the SHERWANI STANDING COLLAR BAND ONLY:\n"
                    "  (A) SHERWANI STANDING COLLAR BAND: Wrapping neatly around the high standing Mandarin collar of the Sherwani and stopping cleanly at the front collar corners.\n"
                    "CRITICAL EXCLUSIONS —\n"
                    "  1. NO EMBROIDERY ON SLEEVES OR SLEEVE CUFFS! Keep both sleeves and cuffs free of embroidery strips.\n"
                    f"  2. If Image {emb_img_num} has both a border strip and a large heart/paan motif, use ONLY the strip/border on the front standing collar (never paste the back paan motif onto the front chest)."
                )
            elif is_kurta_only:
                parts.append(
                    f"EMBROIDERY (from Image {emb_img_num} — '{embroidery_name}'): Look closely at the embroidery pattern, motifs, stitch density, "
                    f"and thread colors in Image {emb_img_num}. Apply that EXACT border/strip embroidery design STRICTLY ONLY onto the KURTA STANDING COLLAR BAND:\n"
                    "  (A) KURTA STANDING COLLAR BAND ONLY: Wrapping neatly around the standing band collar of the kurta and STOPPING COMPLETELY at the front corners of the collar.\n"
                    "CRITICAL EXCLUSIONS —\n"
                    "  1. NO EMBROIDERY ON SLEEVES OR SLEEVE CUFFS! Keep both sleeves and both sleeve cuffs 100% FREE of any embroidery band, motif, or border strip (receiving ONLY thin ~3–4 mm makhi edging around the outer wrist rim if makhi is requested).\n"
                    "  2. DO NOT put wide embroidery strips down the chest or over the button placket! Keep the kurta placket clean garment fabric (receiving ONLY a single thin ~3–4 mm makhi edge line if makhi is requested).\n"
                    f"  3. If Image {emb_img_num} has both a border strip and a large heart/paan motif, use ONLY the strip/border on the standing collar (NEVER paste the back paan motif onto the front chest)."
                )
            else:
                parts.append(
                    f"EMBROIDERY (from Image {emb_img_num} — '{embroidery_name}'): Look closely at the embroidery pattern, motifs, stitch density, "
                    f"and thread colors in Image {emb_img_num}. Apply that EXACT border/strip embroidery design STRICTLY ONLY onto ONE zone on the front:\n"
                    "  (A) OUTER SAYA STANDING COLLAR BAND ONLY: Wrapping neatly around the left and right standing collar panels and STOPPING COMPLETELY at the bottom front corners of the collar.\n"
                    "CRITICAL EXCLUSIONS —\n"
                    "  1. NO EMBROIDERY ON SLEEVES OR SLEEVE CUFFS! Keep both sleeves and both sleeve cuffs 100% FREE of any embroidery band, motif, or border strip (sleeve cuffs MUST remain clean garment fabric — receiving ONLY thin ~3–4 mm makhi edging around the outer wrist rim if makhi is requested, NEVER any embroidery!).\n"
                    "  2. DO NOT put any wide embroidery strip/band down the vertical front opening edges of the outer saya coat, down the chest, or along the inner kurta placket! "
                    "Both vertical front opening edges of the outer saya coat below the collar MUST remain clean matching garment fabric (receiving ONLY thin ~3–4 mm makhi edging if makhi is requested, NEVER wide embroidered strips).\n"
                    f"  3. If Image {emb_img_num} has both a border strip and a large heart/paan motif, use ONLY the strip/border on the standing collar (NEVER paste the back paan motif onto the front chest, and NEVER place any embroidery on the sleeves/cuffs)."
                )
        else:
            parts.append(
                "EMBROIDERY: Keep the standing collar, sleeves, and sleeve cuffs completely free of any embroidery pattern."
            )

        if has_makhi:
            if is_sherwani:
                parts.append(
                    f"MAKHI / PIPING TRIM ({color_label}): Apply delicate ~3–4 mm hand-stitched piping/makhi edging in exact color {color_label} "
                    f"with realistic matte-silk sheen.{makhi_ref_clause} Place this fine edging neatly ONLY along: "
                    "1. The TOP upper rim of the Sherwani standing collar, "
                    "2. A single crisp vertical edge line down the Sherwani center-front button placket, and "
                    "3. The outer wrist rims of both Sherwani sleeve cuffs (thin edging only, no embroidery on sleeves)."
                )
            elif is_kurta_only:
                parts.append(
                    f"MAKHI COLOR ({color_label}): Apply authentic Dawoodi Bohra hand-stitched 'single makhi' trim — "
                    f"a crisp, delicate ~3–4 mm wide narrow braided border lined with tiny, uniform triangular/scalloped "
                    f"picot teeth (sawtooth/zig-zag hand-embroidery edging) — in exact color {color_label} with realistic "
                    f"matte-silk zari thread sheen and subtle fabric shadow.{makhi_ref_clause} Place this exact thin scalloped makhi trim STRICTLY ONLY in these exact three places on the Kurta:\n"
                    "1. KURTA STANDING COLLAR (TOP RIM ONLY): Tracing neatly along ONLY the TOP upper rim of the kurta's standing band collar (nearest the neck; "
                    "if collar embroidery is also selected, along the top edge of the embroidered band). Leave the bottom base seam of the collar 100% clean with NO makhi.\n"
                    "2. KURTA FRONT BUTTON PLACKET (SINGLE VERTICAL EDGE ONLY): Running as a SINGLE straight vertical line down ONLY the viewer's LEFT overlapping edge of the kurta button placket "
                    "(from the neck opening straight down to the end of the placket). Do NOT put makhi on the viewer's RIGHT side of the placket and do NOT wrap makhi around the bottom U-tip.\n"
                    "3. SLEEVE CUFFS (THIN MAKHI ONLY — NO EMBROIDERY): Edging the outer wrist rims of both kurta sleeve cuffs ONLY with this fine ~3–4 mm scalloped picot makhi stitch — keep both sleeves and cuffs completely free of any embroidery band."
                )
            else:
                parts.append(
                    f"MAKHI COLOR ({color_label}): Apply authentic Dawoodi Bohra hand-stitched 'single makhi' trim — "
                    f"a crisp, delicate ~3–4 mm wide narrow braided border lined with tiny, uniform triangular/scalloped "
                    f"picot teeth (sawtooth/zig-zag hand-embroidery edging) — in exact color {color_label} with realistic "
                    f"matte-silk zari thread sheen and subtle fabric shadow.{makhi_ref_clause} Place this exact thin scalloped makhi trim STRICTLY ONLY in these exact four places:\n"
                    "1. OUTER SAYA UPPER FRONT EDGES (CHEST ONLY — THIN MAKHI ONLY, NO WIDE EMBROIDERY): Running along BOTH vertical front opening edges of the outer saya coat ONLY on the upper chest — "
                    "starting right below the collar corners and STOPPING CLEANLY AT MID-CHEST LEVEL (aligned with the bottom end of the inner kurta placket). "
                    "These two vertical chest edges must have ONLY this thin ~3–4 mm scalloped makhi edging on clean garment fabric (NEVER wide embroidery strips running down the front opening edges!). "
                    "Leave the entire lower half of both outer saya front edges (below mid-chest, past the waist and down to the bottom hem) 100% clean matching fabric with NO makhi and NO embroidery.\n"
                    "2. OUTER SAYA COLLAR (TOP RIM ONLY): Tracing neatly along ONLY the TOP upper rim of the saya's standing band collar (nearest the beard/neck; "
                    "if collar embroidery is also selected, along the top edge of the embroidered band). Leave the BOTTOM base seam of the collar (where the collar meets the shoulders) 100% clean with NO makhi.\n"
                    "3. INNER KURTA PLACKET (SINGLE VERTICAL EDGE ONLY): Running as a SINGLE straight vertical line down ONLY the viewer's LEFT overlapping edge of the inner kurta button placket "
                    "(from the neck opening straight down to the end of the placket, matching the single straight vertical line in the reference photo). "
                    "Do NOT put makhi on the viewer's RIGHT side of the button placket and do NOT wrap makhi around the bottom edge/U-tip of the placket.\n"
                    "4. SLEEVE CUFFS (THIN MAKHI ONLY — NO EMBROIDERY): Edging the outer wrist rims of both saya sleeve cuffs ONLY with this fine ~3–4 mm scalloped picot makhi stitch — keep both sleeves and cuffs completely free of any embroidery band."
                )
        else:
            parts.append(
                "MAKHI: Keep the front edges, kurta placket, collar rims, and sleeve cuffs clean with no colored makhi trim."
            )

        parts.append(
            "Output one photorealistic full-length front photograph matching Image 1's exact framing, with no text or watermarks."
        )
        return "\n\n".join(parts)

    # Back view customization
    back_garment = (
        "traditional ceremonial Sherwani"
        if is_sherwani
        else ("traditional Dawoodi Bohra Kurta" if is_kurta_only else "traditional Dawoodi Bohra Saya")
    )
    parts = [
        f"Image 1 is a full-length BACK photograph of a customer wearing a {back_garment}.",
        f"Edit Image 1 ONLY on the designated {edit_zones_word}. "
        f"Keep the customer's {keep_head_back_word}posture, arms, hands, {keep_trousers_word}shoes/feet, {folds_keep_phrase}",
    ]
    if outfit_part:
        parts.append(outfit_part)
    if length_part:
        parts.append(length_part)
    if topi_part:
        parts.append(topi_part)
    if has_fabric or reset_to_white_fabric:
        parts.append(_fabric_instruction("back"))
    else:
        parts.append(
            "FABRIC: Preserve the exact existing garment fabric color, weave, texture, and pattern from Image 1 100% unchanged."
        )
    if izar_part:
        parts.append(izar_part)
    if has_emb:
        back_target = (
            "upper back of the Sherwani"
            if is_sherwani
            else ("upper back of the kurta" if is_kurta_only else "upper back of the saya")
        )
        if has_upright_paan_sheet:
            parts.append(
                f"BACK EMBROIDERY (from Image {emb_img_num} — '{embroidery_name}' — EXACT UPRIGHT LAYOUT REFERENCE): "
                f"Image {emb_img_num} shows the EXACT upright back embroidery layout on plain white: "
                f"(1) Wrap the horizontal strip/border embroidery at the TOP of Image {emb_img_num} cleanly across the back of the standing collar band ONLY. "
                f"(2) Embroider the EXACT heart-shaped paan motif shown in the center of Image {emb_img_num} centered neatly on the {back_target} "
                "(just below the back collar, between the shoulder blades, appropriately sized ~12–16 cm and conforming naturally to the cloth folds) "
                "in THAT EXACT SAME UPRIGHT HEART ORIENTATION (♥): TWO ROUNDED LOBES AT THE TOP closest to the back collar/neck, and the SINGLE SHARP POINTED TIP "
                "POINTING STRAIGHT DOWNWARD toward the waist and floor! NEVER flip it upside-down (NEVER point the tip upward toward the neck like a spade ♠!). "
                "CRITICAL EXCLUSION: DO NOT put any embroidery on the sleeves or sleeve cuffs! Keep both sleeves and sleeve cuffs 100% FREE of any embroidery band/pattern (they receive ONLY thin makhi edging if makhi is requested)."
            )
        else:
            parts.append(
                f"BACK EMBROIDERY (from Image {emb_img_num} — '{embroidery_name}'): Look closely at the embroidery design in Image {emb_img_num}. "
                f"If Image {emb_img_num} shows a heart-shaped / leaf-shaped (paan) or central ornamental motif, embroider that EXACT motif "
                f"centered neatly on the {back_target} (just below the back collar, between the shoulder blades, "
                "appropriately sized ~12–16 cm and conforming naturally to the cloth folds). "
                "CRITICAL PAAN / HEART ORIENTATION (MUST FOLLOW — DO NOT COPY AN UPSIDE-DOWN FOLDED-CLOTH PHOTO ORIENTATION): "
                f"Even if the paan/heart motif appears angled or upside-down in Image {emb_img_num}, you MUST rotate it so it sits on the customer's upper back "
                "STRICTLY LIKE A CLASSIC UPRIGHT HEART (♥): the TWO ROUNDED LOBES (with the center dip between them) MUST be at the TOP closest to the back collar/neck, "
                "and the SINGLE SHARP POINTED TIP MUST point STRAIGHT DOWNWARD toward the waist and floor! NEVER draw the pointed tip pointing upward toward the neck (NEVER like a spade ♠)! "
                f"Also wrap the matching strip/border embroidery from Image {emb_img_num} cleanly across the back of the standing collar band ONLY. "
                "CRITICAL EXCLUSION: DO NOT put any embroidery on the sleeves or sleeve cuffs! Keep both sleeves and sleeve cuffs 100% FREE of any embroidery band/pattern (they receive ONLY thin makhi edging if makhi is requested)."
            )
    else:
        parts.append(
            "BACK EMBROIDERY: Keep the back collar, upper back panel, sleeves, and sleeve cuffs completely free of any embroidery."
        )

    if has_makhi:
        parts.append(
            f"MAKHI COLOR ({color_label}): Apply authentic Dawoodi Bohra hand-stitched 'single makhi' trim — "
            f"a crisp, delicate ~3–4 mm wide narrow braided border lined with tiny, uniform triangular/scalloped "
            f"picot teeth (sawtooth/zig-zag hand-embroidery edging) — in exact color {color_label} with realistic "
            f"matte-silk zari thread sheen.{makhi_ref_clause} Place it STRICTLY along ONLY the VERY TOP EDGE of the back standing collar "
            "RIGHT WHERE THE TOP OF THE COLLAR TOUCHES THE SKIN OF THE BACK OF THE NECK (with the standing collar band clearly visible BELOW the makhi line, "
            "leaving the bottom collar-to-shoulder seam 100% clean with NO makhi underneath), and along the outer wrist edges of both sleeve cuffs "
            "(thin ~3–4 mm makhi edging only on the cuffs, with NO embroidery on the sleeves or cuffs)."
        )
    else:
        parts.append(
            "MAKHI: Keep the back collar edge and cuff edges clean with no colored makhi trim."
        )

    parts.append(
        "Output one photorealistic full-length back photograph matching Image 1's exact framing, with no text or watermarks."
    )
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Session storage helpers
# ---------------------------------------------------------------------------

def _session_dir(session_id: str) -> Path:
    if not re.fullmatch(r"[a-f0-9]{16}", session_id):
        raise HTTPException(404, "Session not found.")
    d = SESSIONS_DIR / session_id
    if not d.is_dir():
        raise HTTPException(404, "Session not found.")
    return d


def _read_session_meta(session_id: str) -> dict[str, Any]:
    d = _session_dir(session_id)
    meta_file = d / "meta.json"
    if not meta_file.exists():
        raise HTTPException(404, "Session metadata missing.")
    return json.loads(meta_file.read_text(encoding="utf-8"))


def _write_session_meta(session_id: str, meta: dict[str, Any]) -> None:
    d = _session_dir(session_id)
    (d / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@router.get("/studio")
def studio_page():
    return FileResponse(ROOT / "static" / "gemini_studio.html")


def _build_config_payload(include_admin_fields: bool = False) -> dict[str, Any]:
    key = _get_api_key()
    mf = _master_path("front")
    mb = _master_path("back")
    mkuf = _master_path("kurta_front")
    mkub = _master_path("kurta_back")
    mshf = _master_path("sherwani_front")
    mshb = _master_path("sherwani_back")
    mkf = _master_path("makhi_front")
    mkb = _master_path("makhi_back")
    hw_topi = _master_path("headwear_topi")
    hw_pagri = _master_path("headwear_pagri")
    hw_pheta = _master_path("headwear_pheta")
    hw_urls = {
        "headwear_topi": f"/api/gemini/master-outfit/headwear_topi?v={int(hw_topi.stat().st_mtime)}" if hw_topi.is_file() else None,
        "headwear_pagri": f"/api/gemini/master-outfit/headwear_pagri?v={int(hw_pagri.stat().st_mtime)}" if hw_pagri.is_file() else None,
        "headwear_pheta": f"/api/gemini/master-outfit/headwear_pheta?v={int(hw_pheta.stat().st_mtime)}" if hw_pheta.is_file() else None,
    }
    data: dict[str, Any] = {
        "configured": bool(key),
        "model": _get_model(),
        "image_size": _get_image_size(),
        "models": [{"id": k, "label": v} for k, v in ALLOWED_MODELS.items()],
        "outfit_modes": [
            {"id": k, "label": v["label"], "short": v["short"], "desc": v["desc"]}
            for k, v in OUTFIT_MODES.items()
        ],
        "kurta_lengths": [
            {"id": k, "label": v["label"], "short": v["short"], "desc": v["desc"]}
            for k, v in KURTA_LENGTHS.items()
        ],
        "saya_lengths": [
            {"id": k, "label": v["label"], "short": v["short"], "desc": v["desc"]}
            for k, v in SAYA_LENGTHS.items()
        ],
        "fabric_categories": [
            {"id": k, "label": v} for k, v in FABRIC_CATEGORIES.items()
        ],
        "izar_styles": [
            {"id": k, "label": v["label"], "short": v["short"], "desc": v["desc"]}
            for k, v in IZAR_STYLES.items()
        ],
        "topi_styles": [
            {
                "id": k,
                "label": v["label"],
                "short": v["short"],
                "desc": v["desc"],
                "supports_designs": v.get("supports_designs") == "true",
                "ref_url": hw_urls.get(v.get("master_side", "")),
            }
            for k, v in TOPI_STYLES.items()
        ],
        "has_master_front": mf.is_file(),
        "has_master_back": mb.is_file(),
        "has_master_kurta_front": mkuf.is_file(),
        "has_master_kurta_back": mkub.is_file(),
        "has_master_sherwani_front": mshf.is_file(),
        "has_master_sherwani_back": mshb.is_file(),
        "has_makhi_ref_front": mkf.is_file(),
        "has_makhi_ref_back": mkb.is_file(),
        "has_headwear_topi": hw_topi.is_file(),
        "has_headwear_pagri": hw_pagri.is_file(),
        "has_headwear_pheta": hw_pheta.is_file(),
        "master_front_url": f"/api/gemini/master-outfit/front?v={int(mf.stat().st_mtime)}" if mf.is_file() else None,
        "master_back_url": f"/api/gemini/master-outfit/back?v={int(mb.stat().st_mtime)}" if mb.is_file() else None,
        "master_kurta_front_url": f"/api/gemini/master-outfit/kurta_front?v={int(mkuf.stat().st_mtime)}" if mkuf.is_file() else None,
        "master_kurta_back_url": f"/api/gemini/master-outfit/kurta_back?v={int(mkub.stat().st_mtime)}" if mkub.is_file() else None,
        "master_sherwani_front_url": f"/api/gemini/master-outfit/sherwani_front?v={int(mshf.stat().st_mtime)}" if mshf.is_file() else None,
        "master_sherwani_back_url": f"/api/gemini/master-outfit/sherwani_back?v={int(mshb.stat().st_mtime)}" if mshb.is_file() else None,
        "makhi_ref_front_url": f"/api/gemini/master-outfit/makhi_front?v={int(mkf.stat().st_mtime)}" if mkf.is_file() else None,
        "makhi_ref_back_url": f"/api/gemini/master-outfit/makhi_back?v={int(mkb.stat().st_mtime)}" if mkb.is_file() else None,
        "headwear_topi_url": hw_urls["headwear_topi"],
        "headwear_pagri_url": hw_urls["headwear_pagri"],
        "headwear_pheta_url": hw_urls["headwear_pheta"],
        "master_front_updated_at": int(mf.stat().st_mtime) if mf.is_file() else None,
        "master_back_updated_at": int(mb.stat().st_mtime) if mb.is_file() else None,
        "master_kurta_front_updated_at": int(mkuf.stat().st_mtime) if mkuf.is_file() else None,
        "master_kurta_back_updated_at": int(mkub.stat().st_mtime) if mkub.is_file() else None,
        "master_sherwani_front_updated_at": int(mshf.stat().st_mtime) if mshf.is_file() else None,
        "master_sherwani_back_updated_at": int(mshb.stat().st_mtime) if mshb.is_file() else None,
        "makhi_ref_front_updated_at": int(mkf.stat().st_mtime) if mkf.is_file() else None,
        "makhi_ref_back_updated_at": int(mkb.stat().st_mtime) if mkb.is_file() else None,
        "headwear_topi_updated_at": int(hw_topi.stat().st_mtime) if hw_topi.is_file() else None,
        "headwear_pagri_updated_at": int(hw_pagri.stat().st_mtime) if hw_pagri.is_file() else None,
        "headwear_pheta_updated_at": int(hw_pheta.stat().st_mtime) if hw_pheta.is_file() else None,
        "has_sample_front": (SAMPLES_DIR / "sample_front.jpg").is_file(),
    }
    if include_admin_fields:
        data["masked_key"] = _mask_key(key)
    return data


@router.get("/api/gemini/config")
def get_config(x_admin_password: Optional[str] = Header(None)):
    is_admin = bool(x_admin_password and x_admin_password == os.environ.get("ADMIN_PASSWORD", "demo123"))
    return _build_config_payload(include_admin_fields=is_admin)


@router.post("/api/gemini/config")
async def update_config(
    api_key: Optional[str] = Form(None),
    model: Optional[str] = Form(None),
    image_size: Optional[str] = Form(None),
    x_admin_password: Optional[str] = Header(None),
):
    _check_admin_password(x_admin_password)
    updates: dict[str, str] = {}
    if api_key is not None and api_key.strip():
        updates["GEMINI_API_KEY"] = api_key.strip()
    if model is not None and model.strip():
        updates["GEMINI_MODEL"] = _normalize_model(model)
    if image_size is not None and image_size.strip():
        updates["GEMINI_IMAGE_SIZE"] = _normalize_size(image_size)
    if updates:
        _save_env_values(updates)
    return _build_config_payload(include_admin_fields=True)


@router.post("/api/gemini/test")
async def test_api_key(
    api_key: Optional[str] = Form(None),
    x_admin_password: Optional[str] = Header(None),
):
    _check_admin_password(x_admin_password)
    key = (api_key or "").strip() or _get_api_key()
    if not key:
        raise HTTPException(400, "Enter an API key first.")

    def _ping() -> str:
        from google import genai

        client = genai.Client(api_key=key)
        chosen = _get_model()
        label = ALLOWED_MODELS.get(chosen, "Studio Engine")
        try:
            client.models.get(model=chosen)
            return f"Key valid · {label}"
        except Exception as first_err:
            status = getattr(first_err, "status_code", None)
            if status in (400, 401, 403):
                raise
            models_iter = iter(client.models.list())
            first = next(models_iter, None)
            if first is None:
                raise first_err
            return f"Key valid · {label}"

    try:
        reply = await run_in_threadpool(_ping)
        return {"ok": True, "reply": reply, "model": _get_model()}
    except Exception as e:
        raise HTTPException(400, f"API connection check failed: {type(e).__name__}: {str(e)[:220]}")


@router.post("/api/gemini/master-outfit")
async def upload_master_outfit(
    side: str = Form("front"),
    image: UploadFile = File(...),
    x_admin_password: Optional[str] = Header(None),
):
    _check_admin_password(x_admin_password)
    target = _master_path(side)
    im = await _read_uploaded_image(image, max_side=1600)
    im.save(target, format="JPEG", quality=93)
    return {
        "ok": True,
        "side": side,
        "url": f"/api/gemini/master-outfit/{side}?v={int(target.stat().st_mtime)}",
    }


@router.get("/api/gemini/master-outfit/{side}")
def get_master_outfit(side: str):
    p = _master_path(side)
    if not p.is_file():
        raise HTTPException(404, f"Master {side} outfit not uploaded yet.")
    return FileResponse(p, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@router.delete("/api/gemini/master-outfit/{side}")
def delete_master_outfit(side: str, x_admin_password: Optional[str] = Header(None)):
    _check_admin_password(x_admin_password)
    if side == "front":
        raise HTTPException(400, "Master Front outfit is required and can only be replaced, not deleted.")
    p = _master_path(side)
    if p.is_file():
        try:
            p.unlink()
        except OSError:
            pass
    return {"ok": True, "side": side}


@router.get("/api/gemini/sample/{name}")
def get_sample(name: str):
    if name not in ("front", "expected"):
        raise HTTPException(404, "Sample not found.")
    p = SAMPLES_DIR / f"sample_{name}.jpg"
    if not p.is_file():
        raise HTTPException(404, "Sample not available.")
    return FileResponse(p, media_type="image/jpeg")


@router.post("/api/gemini/admin/verify")
def verify_admin_login(x_admin_password: Optional[str] = Header(None)):
    _check_admin_password(x_admin_password)
    return {"ok": True}


@router.get("/api/gemini/embroideries")
def list_embroideries(all: bool = False):
    return {"items": _load_embroideries(include_disabled=all)}


@router.post("/api/gemini/embroideries")
async def upload_embroidery(
    name: str = Form(...),
    image: UploadFile = File(...),
    placement: str = Form("both"),
    notes: str = Form(""),
    source: str = Form(""),
    x_admin_password: Optional[str] = Header(None),
):
    clean_name = name.strip()[:80]
    if not clean_name:
        raise HTTPException(400, "Please enter a name for this embroidery design.")
    clean_placement = placement if placement in EMB_PLACEMENTS else "both"
    clean_notes = notes.strip()[:120]
    clean_source = _resolve_upload_source(source, x_admin_password)
    orig_filename = Path(image.filename or "").name[:120]
    im = await _read_uploaded_image(image, max_side=1400, preserve_alpha=True)
    emb_id = uuid.uuid4().hex[:12]
    fname = f"{emb_id}.png" if im.mode == "RGBA" else f"{emb_id}.jpg"
    now = int(time.time())
    with _CATALOG_LOCK:
        # Load BEFORE saving the image file so auto-registration NEVER duplicates the new upload!
        items = _load_embroideries(include_disabled=True)
        im.save(EMB_DIR / fname, quality=93)
        entry = {
            "id": emb_id,
            "name": clean_name,
            "filename": fname,
            "placement": clean_placement,
            "notes": clean_notes,
            "enabled": True,
            "uploaded_from": clean_source,
            "original_filename": orig_filename or fname,
            "created_at": now,
        }
        items.append(entry)
        _save_embroideries(items)
    return {
        "ok": True,
        "item": {
            **entry,
            "placement_label": EMB_PLACEMENTS[clean_placement],
            "image_url": f"/api/gemini/embroideries/{emb_id}/image",
            "thread_hex": lc.extract_dominant_thread_hex(EMB_DIR / fname),
        },
    }


@router.patch("/api/gemini/embroideries/{emb_id}")
def update_embroidery(
    emb_id: str,
    enabled: Optional[bool] = Form(None),
    name: Optional[str] = Form(None),
    placement: Optional[str] = Form(None),
    notes: Optional[str] = Form(None),
):
    with _CATALOG_LOCK:
        items = _load_embroideries(include_disabled=True)
        found = None
        for it in items:
            if it["id"] == emb_id:
                if enabled is not None:
                    it["enabled"] = bool(enabled)
                if name is not None and name.strip():
                    it["name"] = name.strip()[:80]
                if placement is not None and placement in EMB_PLACEMENTS:
                    it["placement"] = placement
                if notes is not None:
                    it["notes"] = notes.strip()[:120]
                found = it
                break
        if not found:
            raise HTTPException(404, "Embroidery design not found.")
        _save_embroideries(items)
    return {
        "ok": True,
        "item": {
            **found,
            "placement_label": EMB_PLACEMENTS.get(found["placement"], EMB_PLACEMENTS["both"]),
            "image_url": f"/api/gemini/embroideries/{emb_id}/image",
        },
    }


@router.delete("/api/gemini/embroideries/{emb_id}")
def delete_embroidery(emb_id: str):
    with _CATALOG_LOCK:
        items = _load_embroideries(include_disabled=True)
        kept = []
        removed = None
        for it in items:
            if it["id"] == emb_id:
                removed = it
            else:
                kept.append(it)
        if not removed:
            raise HTTPException(404, "Embroidery design not found.")
        still_referenced = any(it.get("filename") == removed["filename"] for it in kept)
        paths_to_remove = [
            EMB_DIR / f"{emb_id}_strip.png",
            EMB_DIR / f"{emb_id}_paan.png",
        ]
        if not still_referenced:
            paths_to_remove.append(EMB_DIR / removed["filename"])
        for p in paths_to_remove:
            if p.is_file():
                try:
                    p.unlink()
                except OSError:
                    pass
        _save_embroideries(kept)
    return {"ok": True}


@router.get("/api/gemini/embroideries/{emb_id}/image")
def get_embroidery_image(emb_id: str):
    it = _find_embroidery(emb_id)
    if not it:
        raise HTTPException(404, "Embroidery design not found.")
    p = EMB_DIR / it["filename"]
    if not p.is_file():
        raise HTTPException(404, "Embroidery image missing.")
    return FileResponse(p)


# ---------------------------------------------------------------------------
# Fabrics catalogue routes
# ---------------------------------------------------------------------------

@router.get("/api/gemini/fabrics")
def list_fabrics(all: bool = False):
    return {"items": _load_fabrics(include_disabled=all)}


@router.post("/api/gemini/fabrics")
async def upload_fabric(
    name: str = Form(...),
    image: UploadFile = File(...),
    category: str = Form("saya_kurta"),
    notes: str = Form(""),
    source: str = Form(""),
    x_admin_password: Optional[str] = Header(None),
):
    clean_name = name.strip()[:80]
    if not clean_name:
        raise HTTPException(400, "Please enter a name for this fabric.")
    clean_cat = category if category in FABRIC_CATEGORIES else "saya_kurta"
    clean_notes = notes.strip()[:120]
    clean_source = _resolve_upload_source(source, x_admin_password)
    orig_filename = Path(image.filename or "").name[:120]
    im = await _read_uploaded_image(image, max_side=1400)
    fabric_id = uuid.uuid4().hex[:12]
    fname = f"{fabric_id}.jpg"
    now = int(time.time())
    with _CATALOG_LOCK:
        # Load BEFORE saving the image file so auto-registration NEVER duplicates the new upload!
        items = _load_fabrics(include_disabled=True)
        im.save(FABRICS_DIR / fname, format="JPEG", quality=93)
        entry = {
            "id": fabric_id,
            "name": clean_name,
            "filename": fname,
            "category": clean_cat,
            "notes": clean_notes,
            "enabled": True,
            "uploaded_from": clean_source,
            "original_filename": orig_filename or fname,
            "created_at": now,
        }
        items.append(entry)
        _save_fabrics(items)
    return {
        "ok": True,
        "item": {
            **entry,
            "category_label": FABRIC_CATEGORIES[clean_cat],
            "image_url": f"/api/gemini/fabrics/{fabric_id}/image",
        },
    }


@router.patch("/api/gemini/fabrics/{fabric_id}")
def update_fabric(
    fabric_id: str,
    enabled: Optional[bool] = Form(None),
    name: Optional[str] = Form(None),
    category: Optional[str] = Form(None),
    notes: Optional[str] = Form(None),
):
    with _CATALOG_LOCK:
        items = _load_fabrics(include_disabled=True)
        found = None
        for it in items:
            if it["id"] == fabric_id:
                if enabled is not None:
                    it["enabled"] = bool(enabled)
                if name is not None and name.strip():
                    it["name"] = name.strip()[:80]
                if category is not None and category in FABRIC_CATEGORIES:
                    it["category"] = category
                if notes is not None:
                    it["notes"] = notes.strip()[:120]
                found = it
                break
        if not found:
            raise HTTPException(404, "Fabric not found.")
        _save_fabrics(items)
    return {
        "ok": True,
        "item": {
            **found,
            "category_label": FABRIC_CATEGORIES.get(found["category"], FABRIC_CATEGORIES["saya_kurta"]),
            "image_url": f"/api/gemini/fabrics/{fabric_id}/image",
        },
    }


@router.delete("/api/gemini/fabrics/{fabric_id}")
def delete_fabric(fabric_id: str):
    with _CATALOG_LOCK:
        items = _load_fabrics(include_disabled=True)
        kept = []
        removed = None
        for it in items:
            if it["id"] == fabric_id:
                removed = it
            else:
                kept.append(it)
        if not removed:
            raise HTTPException(404, "Fabric not found.")
        still_referenced = any(it.get("filename") == removed["filename"] for it in kept)
        if not still_referenced:
            p = FABRICS_DIR / removed["filename"]
            if p.is_file():
                try:
                    p.unlink()
                except OSError:
                    pass
        _save_fabrics(kept)
    return {"ok": True}


@router.get("/api/gemini/fabrics/{fabric_id}/image")
def get_fabric_image(fabric_id: str):
    it = _find_fabric(fabric_id)
    if not it:
        raise HTTPException(404, "Fabric not found.")
    p = FABRICS_DIR / it["filename"]
    if not p.is_file():
        raise HTTPException(404, "Fabric image missing.")
    return FileResponse(p, media_type="image/jpeg")


# ---------------------------------------------------------------------------
# Headwear (Topi Designs & Pagri Colors/Designs) catalogue routes
# ---------------------------------------------------------------------------

@router.get("/api/gemini/headwear")
def list_headwear(all: bool = False, kind: Optional[str] = None):
    return {"items": _load_headwear(include_disabled=all, kind=kind)}


@router.post("/api/gemini/headwear")
async def upload_headwear(
    name: str = Form(...),
    kind: str = Form("topi"),
    image: UploadFile = File(...),
    notes: str = Form(""),
    source: str = Form(""),
    x_admin_password: Optional[str] = Header(None),
):
    clean_name = name.strip()[:80]
    if not clean_name:
        raise HTTPException(400, "Please enter a name for this Topi, Pagri, or Pheta design.")
    clean_kind = kind.strip().lower()
    if clean_kind not in HEADWEAR_KINDS:
        raise HTTPException(400, "Headwear kind must be 'topi', 'pagri', or 'pheta'.")
    clean_notes = notes.strip()[:120]
    clean_source = _resolve_upload_source(source, x_admin_password)
    orig_filename = Path(image.filename or "").name[:120]
    im = await _read_uploaded_image(image, max_side=1200)
    hw_id = uuid.uuid4().hex[:12]
    fname = f"{clean_kind}_{hw_id}.jpg"
    now = int(time.time())
    with _CATALOG_LOCK:
        items = _load_headwear(include_disabled=True)
        im.save(HEADWEAR_DIR / fname, format="JPEG", quality=93)
        entry = {
            "id": hw_id,
            "kind": clean_kind,
            "name": clean_name,
            "filename": fname,
            "notes": clean_notes,
            "enabled": True,
            "uploaded_from": clean_source,
            "original_filename": orig_filename or fname,
            "created_at": now,
        }
        items.append(entry)
        _save_headwear(items)
    return {
        "ok": True,
        "item": {
            **entry,
            "kind_label": HEADWEAR_KINDS[clean_kind],
            "image_url": f"/api/gemini/headwear/{hw_id}/image",
        },
    }


@router.patch("/api/gemini/headwear/{hw_id}")
def update_headwear(
    hw_id: str,
    enabled: Optional[bool] = Form(None),
    name: Optional[str] = Form(None),
    kind: Optional[str] = Form(None),
    notes: Optional[str] = Form(None),
):
    with _CATALOG_LOCK:
        items = _load_headwear(include_disabled=True)
        found = None
        for it in items:
            if it["id"] == hw_id:
                if enabled is not None:
                    it["enabled"] = bool(enabled)
                if name is not None and name.strip():
                    it["name"] = name.strip()[:80]
                if kind is not None and kind.strip().lower() in HEADWEAR_KINDS:
                    it["kind"] = kind.strip().lower()
                if notes is not None:
                    it["notes"] = notes.strip()[:120]
                found = it
                break
        if not found:
            raise HTTPException(404, "Headwear design not found.")
        _save_headwear(items)
    return {
        "ok": True,
        "item": {
            **found,
            "kind_label": HEADWEAR_KINDS.get(found["kind"], HEADWEAR_KINDS["topi"]),
            "image_url": f"/api/gemini/headwear/{hw_id}/image",
        },
    }


@router.delete("/api/gemini/headwear/{hw_id}")
def delete_headwear(hw_id: str):
    with _CATALOG_LOCK:
        items = _load_headwear(include_disabled=True)
        kept = []
        removed = None
        for it in items:
            if it["id"] == hw_id:
                removed = it
            else:
                kept.append(it)
        if not removed:
            raise HTTPException(404, "Headwear design not found.")
        still_referenced = any(it.get("filename") == removed["filename"] for it in kept)
        if not still_referenced:
            p = HEADWEAR_DIR / removed["filename"]
            if p.is_file():
                try:
                    p.unlink()
                except OSError:
                    pass
        _save_headwear(kept)
    return {"ok": True}


@router.get("/api/gemini/headwear/{hw_id}/image")
def get_headwear_image(hw_id: str):
    it = _find_headwear(hw_id)
    if not it:
        raise HTTPException(404, "Headwear design not found.")
    p = HEADWEAR_DIR / it["filename"]
    if not p.is_file():
        raise HTTPException(404, "Headwear image missing.")
    return FileResponse(p, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


# ---------------------------------------------------------------------------
# Makhi Color palette routes
# ---------------------------------------------------------------------------

@router.get("/api/gemini/makhi-colors")
def list_makhi_colors(all: bool = False):
    return {"items": _load_makhi_colors(include_disabled=all)}


@router.post("/api/gemini/makhi-colors")
def add_makhi_color(
    name: str = Form(...),
    hex: str = Form(...),
    source: str = Form(""),
    x_admin_password: Optional[str] = Header(None),
):
    clean_name = name.strip()[:50]
    clean_hex = hex.strip().upper()
    if not clean_name:
        raise HTTPException(400, "Please enter a name for this Makhi color.")
    if not re.fullmatch(r"#[0-9A-F]{6}", clean_hex):
        raise HTTPException(422, "Makhi color must be a valid hex code like #7A3E26.")
    clean_source = _resolve_upload_source(source, x_admin_password)
    with _CATALOG_LOCK:
        items = _load_makhi_colors(include_disabled=True)
        for existing in items:
            if existing["hex"].upper() == clean_hex and existing["name"].strip().lower() == clean_name.lower():
                existing["enabled"] = True
                _save_makhi_colors(items)
                return {"ok": True, "item": existing, "duplicate": True}
        entry = {
            "id": uuid.uuid4().hex[:10],
            "name": clean_name,
            "hex": clean_hex,
            "enabled": True,
            "uploaded_from": clean_source,
            "created_at": int(time.time()),
        }
        items.append(entry)
        _save_makhi_colors(items)
    return {"ok": True, "item": entry}


@router.patch("/api/gemini/makhi-colors/{color_id}")
def update_makhi_color(
    color_id: str,
    enabled: Optional[bool] = Form(None),
    name: Optional[str] = Form(None),
    hex: Optional[str] = Form(None),
):
    with _CATALOG_LOCK:
        items = _load_makhi_colors(include_disabled=True)
        found = None
        for it in items:
            if it["id"] == color_id:
                if enabled is not None:
                    it["enabled"] = bool(enabled)
                if name is not None and name.strip():
                    it["name"] = name.strip()[:50]
                if hex is not None and hex.strip():
                    hx = hex.strip().upper()
                    if not re.fullmatch(r"#[0-9A-F]{6}", hx):
                        raise HTTPException(422, "Invalid hex color.")
                    it["hex"] = hx
                found = it
                break
        if not found:
            raise HTTPException(404, "Makhi color not found.")
        _save_makhi_colors(items)
    return {"ok": True, "item": found}


@router.delete("/api/gemini/makhi-colors/{color_id}")
def delete_makhi_color(color_id: str):
    with _CATALOG_LOCK:
        items = _load_makhi_colors(include_disabled=True)
        kept = [it for it in items if it["id"] != color_id]
        if len(kept) == len(items):
            raise HTTPException(404, "Makhi color not found.")
        _save_makhi_colors(kept)
    return {"ok": True}


@router.post("/api/gemini/makhi-colors/reset")
def reset_makhi_colors():
    now = int(time.time())
    with _CATALOG_LOCK:
        items = [{**c, "uploaded_from": "seed", "created_at": now} for c in DEFAULT_MAKHI_COLORS]
        _save_makhi_colors(items)
    return {"ok": True, "items": items}


def _find_session_by_photo_hash(photo_hash: str, need_back: bool) -> Optional[dict[str, Any]]:
    if not photo_hash:
        return None
    for sdir in sorted(SESSIONS_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not sdir.is_dir():
            continue
        mf = sdir / "meta.json"
        if not mf.is_file():
            continue
        try:
            meta = json.loads(mf.read_text(encoding="utf-8"))
        except Exception:
            continue
        if meta.get("photo_hash") != photo_hash:
            continue
        if not (sdir / "base_front.png").is_file():
            continue
        if need_back and not (sdir / "base_back.png").is_file():
            continue
        return meta
    return None


@router.get("/api/gemini/sessions")
def list_stored_sessions():
    """List all stored dressed customer sessions so users can reopen them anytime with 0 API cost."""
    out = []
    for sdir in sorted(SESSIONS_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not sdir.is_dir():
            continue
        mf = sdir / "meta.json"
        if not mf.is_file() or not (sdir / "base_front.png").is_file():
            continue
        try:
            meta = json.loads(mf.read_text(encoding="utf-8"))
        except Exception:
            continue
        sid = meta.get("session_id") or sdir.name
        if not re.fullmatch(r"[a-f0-9]{16}", sid):
            continue
        latest = meta.get("latest_urls") or {}
        base = meta.get("base_urls") or {}
        thumb = latest.get("front") or base.get("front") or f"/api/gemini/session/{sid}/image/base_front"
        has_makhi_mask = _has_makhi_layer(sdir, "front")
        out.append(
            {
                "session_id": sid,
                "label": meta.get("label") or f"Saved Look {sid[:6]}",
                "created_at": meta.get("created_at", int(mf.stat().st_mtime)),
                "views": meta.get("views", ["front"]),
                "thumb_url": thumb,
                "base_front_url": f"/api/gemini/session/{sid}/image/base_front",
                "has_makhi_layer": has_makhi_mask,
                "saved_state": meta.get("saved_state") or {},
            }
        )
    return {"items": out[:40]}


def _has_makhi_layer(sdir: Path, view: str) -> bool:
    rdir = sdir / "renders"
    if not rdir.is_dir():
        return False
    return any(rdir.glob("km_*.png"))


@router.get("/api/gemini/session/{session_id}")
def get_stored_session(session_id: str):
    """Reload a permanently stored dressed session (0 API calls)."""
    meta = _read_session_meta(session_id)
    sdir = _session_dir(session_id)
    meta["makhi_layers_ready"] = {
        v: _has_makhi_layer(sdir, v)
        for v in meta.get("views", [])
    }
    return meta


def _collect_admin_sessions() -> list[dict[str, Any]]:
    """Collect all customer upload sessions (both dressed looks and original-only uploads) for the Admin Panel."""
    fab_map = {f["id"]: f["name"] for f in _load_fabrics(include_disabled=True)}
    emb_map = {e["id"]: e["name"] for e in _load_embroideries(include_disabled=True)}
    hw_map = {h["id"]: h["name"] for h in _load_headwear(include_disabled=True)}
    out: list[dict[str, Any]] = []
    for sdir in sorted(SESSIONS_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not sdir.is_dir():
            continue
        sid = sdir.name
        if not re.fullmatch(r"[a-f0-9]{16}", sid):
            continue
        has_orig_front = (sdir / "original_front.jpg").is_file()
        has_orig_back = (sdir / "original_back.jpg").is_file()
        has_base_front = (sdir / "base_front.png").is_file()
        has_base_back = (sdir / "base_back.png").is_file()
        if not (has_orig_front or has_base_front):
            continue

        mf = sdir / "meta.json"
        meta: dict[str, Any] = {}
        if mf.is_file():
            try:
                meta = json.loads(mf.read_text(encoding="utf-8"))
            except Exception:
                meta = {}

        rdir = sdir / "renders"
        render_count = sum(1 for _ in rdir.glob("*.png")) if rdir.is_dir() else 0

        original_urls: dict[str, str] = {}
        if has_orig_front:
            original_urls["front"] = f"/api/gemini/session/{sid}/image/original_front"
        if has_orig_back:
            original_urls["back"] = f"/api/gemini/session/{sid}/image/original_back"

        base_urls: dict[str, str] = {}
        if has_base_front:
            base_urls["front"] = f"/api/gemini/session/{sid}/image/base_front"
        if has_base_back:
            base_urls["back"] = f"/api/gemini/session/{sid}/image/base_back"

        latest_raw = meta.get("latest_urls") or {}
        latest_urls: dict[str, str] = {}
        if has_base_front:
            latest_urls["front"] = latest_raw.get("front") or base_urls["front"]
        if has_base_back:
            latest_urls["back"] = latest_raw.get("back") or base_urls["back"]

        views = []
        if has_base_front or has_orig_front:
            views.append("front")
        if has_base_back or has_orig_back:
            views.append("back")

        saved_state = meta.get("saved_state") or {}
        outfit_mode = _normalize_outfit_mode(saved_state.get("outfit_mode") or meta.get("initial_outfit_mode"))
        kurta_len = _normalize_kurta_length(saved_state.get("kurta_length") or meta.get("initial_kurta_length"))
        saya_len = _normalize_saya_length(saved_state.get("saya_length") or meta.get("initial_saya_length"))
        topi_id = _normalize_topi_style(saved_state.get("topi_style") or meta.get("initial_topi_style"))
        topi_item_id = (saved_state.get("topi_item_id") or meta.get("initial_topi_item_id") or "").strip()
        fab_id = (saved_state.get("fabric_id") or "").strip()
        izar_fab_id = (saved_state.get("izar_fabric_id") or "").strip()
        emb_id = (saved_state.get("embroidery_id") or "").strip()
        izar_id = _normalize_izar_style(saved_state.get("izar_style"))

        created_at = int(meta.get("created_at") or (mf.stat().st_mtime if mf.is_file() else sdir.stat().st_mtime))
        status = "ready" if has_base_front else (meta.get("status") or "original_only")
        thumb = (
            latest_urls.get("front")
            or base_urls.get("front")
            or original_urls.get("front")
        )
        out.append(
            {
                "session_id": sid,
                "label": meta.get("label") or f"Customer Upload {sid[:6]}",
                "created_at": created_at,
                "status": status,
                "error": meta.get("error") or "",
                "model": meta.get("model") or ("pending" if not has_base_front else ""),
                "views": views,
                "has_dressed": has_base_front,
                "has_back": "back" in views,
                "thumb_url": thumb,
                "original_urls": original_urls,
                "base_urls": base_urls,
                "latest_urls": latest_urls,
                "render_count": render_count,
                "has_makhi_layer": _has_makhi_layer(sdir, "front"),
                "saved_state": {
                    "outfit_mode": outfit_mode,
                    "outfit_mode_label": OUTFIT_MODES[outfit_mode]["short"],
                    "kurta_length": kurta_len,
                    "kurta_length_label": KURTA_LENGTHS[kurta_len]["short"],
                    "saya_length": saya_len,
                    "saya_length_label": SAYA_LENGTHS[saya_len]["short"],
                    "topi_style": topi_id,
                    "topi_label": TOPI_STYLES.get(topi_id, TOPI_STYLES[DEFAULT_TOPI_STYLE])["label"],
                    "topi_item_id": topi_item_id,
                    "topi_item_name": hw_map.get(topi_item_id, "") if topi_item_id else "",
                    "fabric_id": fab_id,
                    "fabric_name": fab_map.get(fab_id, "Default White") if fab_id else "Default White",
                    "izar_fabric_id": izar_fab_id,
                    "izar_fabric_name": fab_map.get(izar_fab_id, "Matching Cotton") if izar_fab_id else "Matching Cotton",
                    "embroidery_id": emb_id,
                    "embroidery_name": emb_map.get(emb_id, "None") if emb_id else "None",
                    "izar_style": izar_id,
                    "izar_label": IZAR_STYLES.get(izar_id, IZAR_STYLES[DEFAULT_IZAR_STYLE])["label"],
                    "makhi_color": saved_state.get("makhi_color") or "",
                    "makhi_color_name": saved_state.get("makhi_color_name") or "Plain White",
                },
            }
        )
    out.sort(key=lambda x: x["created_at"], reverse=True)
    return out


@router.get("/api/gemini/admin/sessions")
def admin_list_sessions(x_admin_password: Optional[str] = Header(None)):
    _check_admin_password(x_admin_password)
    return {"items": _collect_admin_sessions()}


@router.get("/api/gemini/admin/overview")
def admin_overview(x_admin_password: Optional[str] = Header(None)):
    """Unified Admin Panel feed of EVERYTHING uploaded across Embroideries, Fabrics, Customer Photos, Master Outfits, and Makhi Colors."""
    _check_admin_password(x_admin_password)
    embroideries = _load_embroideries(include_disabled=True)
    fabrics = _load_fabrics(include_disabled=True)
    headwear = _load_headwear(include_disabled=True)
    makhi_colors = _load_makhi_colors(include_disabled=True)
    sessions = _collect_admin_sessions()
    cfg = _build_config_payload(include_admin_fields=True)

    uploads: list[dict[str, Any]] = []
    for it in embroideries:
        uploads.append(
            {
                "kind": "embroidery",
                "kind_label": "Embroidery",
                "id": it["id"],
                "name": it["name"],
                "subtitle": it.get("placement_label") or "Collar & Back Paan",
                "notes": it.get("notes") or "",
                "image_url": it["image_url"],
                "enabled": it["enabled"],
                "uploaded_from": it.get("uploaded_from") or "admin",
                "created_at": it.get("created_at", 0),
                "tab": "embroidery",
            }
        )
    for it in fabrics:
        uploads.append(
            {
                "kind": "fabric",
                "kind_label": "Fabric",
                "id": it["id"],
                "name": it["name"],
                "subtitle": it.get("category_label") or "Full Kurta & Saya",
                "notes": it.get("notes") or "",
                "image_url": it["image_url"],
                "enabled": it["enabled"],
                "uploaded_from": it.get("uploaded_from") or "admin",
                "created_at": it.get("created_at", 0),
                "tab": "fabrics",
            }
        )
    for it in headwear:
        uploads.append(
            {
                "kind": "headwear",
                "kind_label": it.get("kind_label") or "Topi / Pagri",
                "id": it["id"],
                "name": it["name"],
                "subtitle": it.get("kind_label") or "Topi Design",
                "notes": it.get("notes") or "",
                "image_url": it["image_url"],
                "enabled": it["enabled"],
                "uploaded_from": it.get("uploaded_from") or "admin",
                "created_at": it.get("created_at", 0),
                "tab": "headwear",
            }
        )
    for s in sessions:
        views_txt = "Front & Back" if s["has_back"] else "Front Only"
        status_txt = "Dressed Ready" if s["has_dressed"] else "Original Photo Only"
        uploads.append(
            {
                "kind": "session",
                "kind_label": "Customer Photo",
                "id": s["session_id"],
                "name": s["label"],
                "subtitle": f"{views_txt} · {status_txt}",
                "notes": f"Fabric: {s['saved_state']['fabric_name']} · Embroidery: {s['saved_state']['embroidery_name']}",
                "image_url": s["thumb_url"],
                "enabled": s["has_dressed"],
                "uploaded_from": "studio",
                "created_at": s["created_at"],
                "tab": "sessions",
            }
        )
    master_defs = [
        ("front", "Master Front Outfit (Kurta & Saya)", cfg.get("master_front_url"), cfg.get("master_front_updated_at")),
        ("back", "Master Back Outfit (Kurta & Saya)", cfg.get("master_back_url"), cfg.get("master_back_updated_at")),
        ("kurta_front", "Master Kurta Only (Front)", cfg.get("master_kurta_front_url"), cfg.get("master_kurta_front_updated_at")),
        ("kurta_back", "Master Kurta Only (Back)", cfg.get("master_kurta_back_url"), cfg.get("master_kurta_back_updated_at")),
        ("sherwani_front", "Master Sherwani (Front)", cfg.get("master_sherwani_front_url"), cfg.get("master_sherwani_front_updated_at")),
        ("sherwani_back", "Master Sherwani (Back)", cfg.get("master_sherwani_back_url"), cfg.get("master_sherwani_back_updated_at")),
        ("makhi_front", "Makhi Stitch Reference (Front)", cfg.get("makhi_ref_front_url"), cfg.get("makhi_ref_front_updated_at")),
        ("makhi_back", "Makhi Stitch Reference (Back)", cfg.get("makhi_ref_back_url"), cfg.get("makhi_ref_back_updated_at")),
        ("headwear_topi", "Topi Display Picture", cfg.get("headwear_topi_url"), cfg.get("headwear_topi_updated_at")),
        ("headwear_pagri", "Pagri Display Picture", cfg.get("headwear_pagri_url"), cfg.get("headwear_pagri_updated_at")),
        ("headwear_pheta", "Pheta Display Picture", cfg.get("headwear_pheta_url"), cfg.get("headwear_pheta_updated_at")),
    ]
    for side, title, url, ts in master_defs:
        if url:
            uploads.append(
                {
                    "kind": "master",
                    "kind_label": "Master / Ref",
                    "id": f"master-{side}",
                    "name": title,
                    "subtitle": "Base Studio Reference",
                    "notes": "",
                    "image_url": url,
                    "enabled": True,
                    "uploaded_from": "admin",
                    "created_at": ts or 0,
                    "tab": "settings",
                }
            )

    uploads.sort(key=lambda x: x.get("created_at") or 0, reverse=True)
    return {
        "counts": {
            "total_uploads": len(uploads),
            "embroideries": len(embroideries),
            "embroideries_visible": sum(1 for x in embroideries if x["enabled"]),
            "fabrics": len(fabrics),
            "fabrics_visible": sum(1 for x in fabrics if x["enabled"]),
            "headwear": len(headwear),
            "headwear_visible": sum(1 for x in headwear if x["enabled"]),
            "makhi_colors": len(makhi_colors),
            "makhi_visible": sum(1 for x in makhi_colors if x["enabled"]),
            "sessions": len(sessions),
            "sessions_ready": sum(1 for x in sessions if x["has_dressed"]),
        },
        "uploads": uploads,
        "embroideries": embroideries,
        "fabrics": fabrics,
        "headwear": headwear,
        "makhi_colors": makhi_colors,
        "sessions": sessions,
        "config": cfg,
    }


@router.post("/api/gemini/session/{session_id}/label")
def rename_stored_session(session_id: str, label: str = Form(...)):
    sdir = _session_dir(session_id)
    clean = label.strip()[:60]
    if not clean:
        raise HTTPException(400, "Label cannot be empty.")
    mf = sdir / "meta.json"
    if mf.is_file():
        meta = json.loads(mf.read_text(encoding="utf-8"))
    else:
        meta = {
            "session_id": session_id,
            "created_at": int(sdir.stat().st_mtime),
            "status": "ready" if (sdir / "base_front.png").is_file() else "original_only",
        }
    meta["label"] = clean
    _write_session_meta(session_id, meta)
    return {"ok": True, "label": clean}


@router.delete("/api/gemini/session/{session_id}")
def delete_stored_session(session_id: str):
    sdir = _session_dir(session_id)
    shutil.rmtree(sdir, ignore_errors=True)
    return {"ok": True}


@router.post("/api/gemini/session/dress")
async def create_dressed_session(
    front_photo: UploadFile = File(...),
    back_photo: Optional[UploadFile] = File(None),
    label: str = Form(""),
    outfit_mode: str = Form(DEFAULT_OUTFIT_MODE),
    kurta_length: str = Form(DEFAULT_KURTA_LENGTH),
    saya_length: str = Form(DEFAULT_SAYA_LENGTH),
    topi_style: str = Form(DEFAULT_TOPI_STYLE),
    topi_item_id: str = Form(""),
    fabric_id: str = Form(""),
    izar_style: str = Form(DEFAULT_IZAR_STYLE),
    izar_fabric_id: str = Form(""),
    skip_ai_dress: bool = Form(False),
    reuse_existing: bool = Form(True),
):
    front_im = await _read_uploaded_image(front_photo, max_side=1536)
    back_im = await _read_uploaded_image(back_photo, max_side=1536) if back_photo else None

    mode = _normalize_outfit_mode(outfit_mode)
    k_len = _normalize_kurta_length(kurta_length)
    s_len = _normalize_saya_length(saya_length)
    topi = _normalize_topi_style(topi_style)
    hw_id = topi_item_id.strip() if topi in ("topi", "pagri", "pheta") else ""
    hw_item = None
    if hw_id:
        hw_item = _find_headwear(hw_id)
        if not hw_item:
            raise HTTPException(404, "Selected Topi / Pagri / Pheta design no longer exists.")
        if hw_item.get("kind") != topi:
            hw_id = ""
            hw_item = None
    if not skip_ai_dress and topi in ("topi", "pagri", "pheta") and not hw_item:
        lbl = TOPI_STYLES[topi]["label"]
        raise HTTPException(400, f"Please upload and select a {lbl} design image first (or choose Keep Original).")
    fab_id = fabric_id.strip()
    fab_item = None
    if fab_id:
        fab_item = _find_fabric(fab_id)
        if not fab_item:
            raise HTTPException(404, "Selected fabric no longer exists.")
        if fab_item.get("category") == "izar":
            raise HTTPException(400, "Izar fabrics can only be used for Lower Bottom / Izar, not Kurta & Saya.")

    izar = _normalize_izar_style(izar_style)
    iz_fab_id = izar_fabric_id.strip()
    iz_fab_item = None
    if iz_fab_id:
        iz_fab_item = _find_fabric(iz_fab_id)
        if not iz_fab_item:
            raise HTTPException(404, "Selected izar fabric no longer exists.")
        # If user chose an Izar fabric while 'original' pants was selected, default to Parallel Fit Izar
        if izar == "original":
            izar = "parallel_izar"
    if izar == "original":
        iz_fab_id = ""
        iz_fab_item = None

    # Compute photo + outfit-mode + topi + fabric + lower-bottom fingerprint so re-uploading the same combo reuses the stored dressed image (0 API calls!)
    hasher = hashlib.sha256()
    hasher.update(front_im.resize((128, 128)).tobytes())
    if back_im is not None:
        hasher.update(b"|BACK|")
        hasher.update(back_im.resize((128, 128)).tobytes())
    hasher.update(b"|DIRECT" if skip_ai_dress else b"|AI")
    hasher.update(f"|MODE:{mode}".encode("utf-8"))
    if not skip_ai_dress:
        if k_len != DEFAULT_KURTA_LENGTH:
            hasher.update(f"|KLEN2:{k_len}".encode("utf-8"))
        if s_len != DEFAULT_SAYA_LENGTH:
            hasher.update(f"|SLEN2:{s_len}".encode("utf-8"))
        if topi != DEFAULT_TOPI_STYLE:
            hasher.update(f"|TOPI4:{topi}".encode("utf-8"))
            if hw_id:
                hasher.update(f"|TOPIITEM:{hw_id}".encode("utf-8"))
        if fab_id:
            hasher.update(f"|FAB:{fab_id}".encode("utf-8"))
        hasher.update(f"|IZAR2:{izar}".encode("utf-8"))
        if iz_fab_id:
            hasher.update(f"|IZARFAB:{iz_fab_id}".encode("utf-8"))
    photo_hash = hasher.hexdigest()[:16]

    if reuse_existing:
        existing = await run_in_threadpool(_find_session_by_photo_hash, photo_hash, back_im is not None)
        if existing is not None:
            return {**existing, "reused": True}

    fabric_im: Optional[Image.Image] = None
    izar_fabric_im: Optional[Image.Image] = None
    topi_ref_im: Optional[Image.Image] = None
    topi_ref2_im: Optional[Image.Image] = None
    if not skip_ai_dress:
        if not _get_api_key():
            raise HTTPException(
                503,
                "Virtual Try-On engine is not configured yet. Please set up the API key in Admin Panel.",
            )
        kurta_front_path = _master_path("kurta_front")
        kurta_back_path = _master_path("kurta_back")
        sherwani_front_path = _master_path("sherwani_front")
        sherwani_back_path = _master_path("sherwani_back")
        if mode == "sherwani" and sherwani_front_path.is_file():
            master_front_path = sherwani_front_path
        elif mode == "kurta_only" and kurta_front_path.is_file():
            master_front_path = kurta_front_path
        else:
            master_front_path = _master_path("front")
        if not master_front_path.is_file():
            raise HTTPException(
                400,
                "Master Kurta Saya outfit image is missing. Please upload the master outfit in Admin Panel.",
            )
        if mode == "sherwani" and sherwani_back_path.is_file():
            master_back_path = sherwani_back_path
        elif mode == "kurta_only" and kurta_back_path.is_file():
            master_back_path = kurta_back_path
        else:
            master_back_path = _master_path("back")
        master_front_im = Image.open(master_front_path).convert("RGB")
        master_back_im = (
            Image.open(master_back_path).convert("RGB")
            if master_back_path.is_file()
            else master_front_im
        )
        if fab_item:
            fabric_im = Image.open(FABRICS_DIR / fab_item["filename"]).convert("RGB")
        if iz_fab_item:
            izar_fabric_im = Image.open(FABRICS_DIR / iz_fab_item["filename"]).convert("RGB")
        if topi != "original" and hw_item:
            topi_ref_im = Image.open(HEADWEAR_DIR / hw_item["filename"]).convert("RGB")
            if topi == "pagri":
                pfit = _pagri_fit_ref_path()
                if pfit is not None:
                    topi_ref2_im = Image.open(pfit).convert("RGB")
    else:
        master_back_path = _master_path("back")
        master_front_im = None
        master_back_im = None

    session_id = uuid.uuid4().hex[:16]
    sdir = SESSIONS_DIR / session_id
    renders_dir = sdir / "renders"
    renders_dir.mkdir(parents=True, exist_ok=True)

    front_im.save(sdir / "original_front.jpg", format="JPEG", quality=93)
    if back_im is not None:
        back_im.save(sdir / "original_back.jpg", format="JPEG", quality=93)

    initial_outfit_mode = mode
    initial_kurta_length = DEFAULT_KURTA_LENGTH if skip_ai_dress else k_len
    initial_saya_length = DEFAULT_SAYA_LENGTH if skip_ai_dress else s_len
    initial_topi_style = DEFAULT_TOPI_STYLE if skip_ai_dress else topi
    initial_topi_item_id = "" if skip_ai_dress else hw_id
    initial_fabric_id = "" if skip_ai_dress else fab_id
    initial_izar_style = DEFAULT_IZAR_STYLE if skip_ai_dress else izar
    initial_izar_fabric_id = "" if skip_ai_dress else iz_fab_id
    clean_label = label.strip()[:60] or time.strftime("Customer %d %b · %I:%M %p")
    created_ts = int(time.time())
    init_original_urls = {"front": f"/api/gemini/session/{session_id}/image/original_front"}
    if back_im is not None:
        init_original_urls["back"] = f"/api/gemini/session/{session_id}/image/original_back"
    # Persist initial metadata immediately so every customer photo upload is tracked in Admin Panel
    pending_meta = {
        "session_id": session_id,
        "label": clean_label,
        "status": "processing",
        "photo_hash": photo_hash,
        "created_at": created_ts,
        "model": "local-direct" if skip_ai_dress else _get_model(),
        "views": ["front", "back"] if back_im is not None else ["front"],
        "original_urls": init_original_urls,
        "base_urls": {},
        "latest_urls": {},
        "initial_outfit_mode": initial_outfit_mode,
        "initial_kurta_length": initial_kurta_length,
        "initial_saya_length": initial_saya_length,
        "initial_topi_style": initial_topi_style,
        "initial_topi_item_id": initial_topi_item_id,
        "initial_fabric_id": initial_fabric_id,
        "initial_izar_style": initial_izar_style,
        "initial_izar_fabric_id": initial_izar_fabric_id,
        "saved_state": {
            "outfit_mode": initial_outfit_mode,
            "kurta_length": initial_kurta_length,
            "saya_length": initial_saya_length,
            "topi_style": initial_topi_style,
            "topi_item_id": initial_topi_item_id,
            "fabric_id": initial_fabric_id,
            "izar_style": initial_izar_style,
            "izar_fabric_id": initial_izar_fabric_id,
            "embroidery_id": "",
            "makhi_color": "",
            "makhi_color_name": "Plain White",
        },
    }
    (sdir / "meta.json").write_text(json.dumps(pending_meta, indent=2), encoding="utf-8")

    def _prepare_view(view: str, cust_im: Image.Image, ref_im: Optional[Image.Image]):
        if skip_ai_dress:
            dressed = cust_im.copy()
        else:
            ar = _closest_aspect_ratio(cust_im.width, cust_im.height)
            prompt = _build_dress_prompt(
                view,
                has_back_master=master_back_path.is_file(),
                fabric_name=fab_item["name"] if fab_item else None,
                fabric_category=fab_item["category"] if fab_item else None,
                fabric_notes=fab_item.get("notes") if fab_item else None,
                izar_style=izar,
                outfit_mode=mode,
                izar_fabric_name=iz_fab_item["name"] if iz_fab_item else None,
                izar_fabric_notes=iz_fab_item.get("notes") if iz_fab_item else None,
                topi_style=topi,
                has_topi_ref=topi_ref_im is not None,
                has_topi_ref2=topi_ref2_im is not None,
                headwear_name=hw_item["name"] if hw_item else None,
                headwear_notes=hw_item.get("notes") if hw_item else None,
                kurta_length=k_len,
                saya_length=s_len,
            )
            assert ref_im is not None
            imgs = [cust_im, ref_im]
            if fabric_im is not None:
                imgs.append(fabric_im)
            if izar_fabric_im is not None:
                imgs.append(izar_fabric_im)
            if topi_ref_im is not None:
                imgs.append(topi_ref_im)
            if topi_ref2_im is not None:
                imgs.append(topi_ref2_im)
            dressed = _call_gemini_image(prompt, imgs, aspect_ratio=ar)
        # Save immediately so a dressed base image is NEVER lost
        dressed.save(sdir / f"base_{view}.png", format="PNG")
        anchors = lc.detect_zoom_anchors_from_mask(None, dressed, view)
        return dressed, anchors

    try:
        _, front_anchors = await run_in_threadpool(
            _prepare_view, "front", front_im, master_front_im
        )

        views = ["front"]
        anchors: dict[str, Any] = {"front": front_anchors}
        base_urls = {"front": f"/api/gemini/session/{session_id}/image/base_front"}
        original_urls = {"front": f"/api/gemini/session/{session_id}/image/original_front"}
        latest_urls = {"front": base_urls["front"]}

        if back_im is not None:
            _, back_anchors = await run_in_threadpool(
                _prepare_view, "back", back_im, master_back_im
            )
            views.append("back")
            anchors["back"] = back_anchors
            base_urls["back"] = f"/api/gemini/session/{session_id}/image/base_back"
            original_urls["back"] = f"/api/gemini/session/{session_id}/image/original_back"
            latest_urls["back"] = base_urls["back"]

        meta = {
            "session_id": session_id,
            "label": clean_label,
            "status": "ready",
            "photo_hash": photo_hash,
            "created_at": created_ts,
            "model": "local-direct" if skip_ai_dress else _get_model(),
            "views": views,
            "anchors": anchors,
            "base_urls": base_urls,
            "original_urls": original_urls,
            "latest_urls": latest_urls,
            "initial_outfit_mode": initial_outfit_mode,
            "initial_kurta_length": initial_kurta_length,
            "initial_saya_length": initial_saya_length,
            "initial_topi_style": initial_topi_style,
            "initial_topi_item_id": initial_topi_item_id,
            "initial_fabric_id": initial_fabric_id,
            "initial_izar_style": initial_izar_style,
            "initial_izar_fabric_id": initial_izar_fabric_id,
            "saved_state": {
                "outfit_mode": initial_outfit_mode,
                "kurta_length": initial_kurta_length,
                "saya_length": initial_saya_length,
                "topi_style": initial_topi_style,
                "topi_item_id": initial_topi_item_id,
                "fabric_id": initial_fabric_id,
                "izar_style": initial_izar_style,
                "izar_fabric_id": initial_izar_fabric_id,
                "embroidery_id": "",
                "makhi_color": "",
                "makhi_color_name": "Plain White",
            },
        }
        (sdir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return {**meta, "reused": False, "makhi_layers_ready": {v: False for v in views}}
    except HTTPException:
        pending_meta["status"] = "failed"
        (sdir / "meta.json").write_text(json.dumps(pending_meta, indent=2), encoding="utf-8")
        raise
    except Exception as e:
        pending_meta["status"] = "failed"
        pending_meta["error"] = f"{type(e).__name__}: {str(e)[:220]}"
        (sdir / "meta.json").write_text(json.dumps(pending_meta, indent=2), encoding="utf-8")
        raise HTTPException(
            502, f"Virtual try-on failed: {type(e).__name__}: {str(e)[:280]}"
        )


@router.post("/api/gemini/session/{session_id}/customize")
async def customize_session(
    session_id: str,
    view: str = Form("front"),
    outfit_mode: str = Form(""),
    kurta_length: str = Form(""),
    saya_length: str = Form(""),
    topi_style: str = Form(""),
    topi_item_id: str = Form(""),
    fabric_id: str = Form(""),
    izar_style: str = Form(DEFAULT_IZAR_STYLE),
    izar_fabric_id: str = Form(""),
    embroidery_id: str = Form(""),
    makhi_color: str = Form(""),
    makhi_color_name: str = Form(""),
    force: bool = Form(False),
):
    """Apply outfit mode (Kurta & Saya / Kurta Only / Sherwani), Kurta & Saya lengths, topi/pagri/pheta, fabric, lower-bottom/izar style & fabric, embroidery, and Makhi color."""
    if view not in ("front", "back"):
        raise HTTPException(400, "View must be 'front' or 'back'.")
    meta = _read_session_meta(session_id)
    if view not in meta.get("views", []):
        raise HTTPException(400, f"This session does not have a {view} photo.")

    sdir = _session_dir(session_id)
    base_path = sdir / f"base_{view}.png"
    if not base_path.is_file():
        raise HTTPException(404, "Base dressed image not found.")

    initial_outfit_mode = _normalize_outfit_mode(meta.get("initial_outfit_mode", DEFAULT_OUTFIT_MODE))
    initial_kurta_length = _normalize_kurta_length(meta.get("initial_kurta_length", DEFAULT_KURTA_LENGTH))
    initial_saya_length = _normalize_saya_length(meta.get("initial_saya_length", DEFAULT_SAYA_LENGTH))
    initial_topi_style = _normalize_topi_style(meta.get("initial_topi_style", DEFAULT_TOPI_STYLE))
    initial_topi_item_id = (meta.get("initial_topi_item_id") or "").strip()
    initial_fabric_id = (meta.get("initial_fabric_id") or "").strip()
    has_tracked_izar = "initial_izar_style" in meta
    initial_izar_style = _normalize_izar_style(meta.get("initial_izar_style", DEFAULT_IZAR_STYLE))
    initial_izar_fabric_id = (meta.get("initial_izar_fabric_id") or "").strip()

    mode = _normalize_outfit_mode(outfit_mode or initial_outfit_mode)
    k_len = _normalize_kurta_length(kurta_length or initial_kurta_length)
    s_len = _normalize_saya_length(saya_length or initial_saya_length)
    topi = _normalize_topi_style(topi_style or initial_topi_style)
    hw_id = topi_item_id.strip() if topi in ("topi", "pagri", "pheta") else ""
    fab_id = fabric_id.strip()
    izar = _normalize_izar_style(izar_style)
    iz_fab_id = izar_fabric_id.strip()
    if iz_fab_id and izar == "original":
        izar = "parallel_izar"
    if izar == "original":
        iz_fab_id = ""
    emb_id = embroidery_id.strip()
    color = makhi_color.strip()
    color_name = makhi_color_name.strip()[:40]

    if color and not re.fullmatch(r"#[0-9a-fA-F]{6}", color):
        raise HTTPException(422, "Makhi color must be a valid hex code like #7A3E26.")

    hw_item = None
    if hw_id:
        hw_item = _find_headwear(hw_id)
        if not hw_item:
            raise HTTPException(404, "Selected Topi / Pagri / Pheta design no longer exists.")
        if hw_item.get("kind") != topi:
            hw_id = ""
            hw_item = None

    meta["saved_state"] = {
        "outfit_mode": mode,
        "kurta_length": k_len,
        "saya_length": s_len,
        "topi_style": topi,
        "topi_item_id": hw_id,
        "fabric_id": fab_id,
        "izar_style": izar,
        "izar_fabric_id": iz_fab_id,
        "embroidery_id": emb_id,
        "makhi_color": color.upper(),
        "makhi_color_name": color_name or ("Plain White" if not color else color.upper()),
    }

    outfit_mode_changed = mode != initial_outfit_mode
    kurta_len_changed = (k_len != initial_kurta_length) and (mode in ("kurta_saya", "kurta_only"))
    saya_len_changed = (s_len != initial_saya_length) and (mode in ("kurta_saya", "sherwani"))
    need_length_change = bool(kurta_len_changed or saya_len_changed)
    need_topi_change = (topi != initial_topi_style) or (hw_id != initial_topi_item_id)
    # Older sessions (before initial_izar_style existed) had white izar on front; allow restoring original pants on front!
    legacy_front_izar = (not has_tracked_izar) and (view == "front") and (izar == "original")
    need_izar_change = (izar != initial_izar_style) or (iz_fab_id != initial_izar_fabric_id) or (legacy_front_izar and force)

    # Matches the session's initial dressed base -> instant stored base image!
    if (
        not outfit_mode_changed
        and not need_length_change
        and not need_topi_change
        and fab_id == initial_fabric_id
        and not need_izar_change
        and not emb_id
        and not color
        and not force
    ):
        url = f"/api/gemini/session/{session_id}/image/base_{view}"
        meta.setdefault("latest_urls", {})[view] = url
        _write_session_meta(session_id, meta)
        return {
            "ok": True,
            "cached": True,
            "api_called": False,
            "mode": "cached",
            "image_url": url,
            "view": view,
        }

    fab_item = None
    if fab_id:
        fab_item = _find_fabric(fab_id)
        if not fab_item:
            raise HTTPException(404, "Selected fabric no longer exists.")
        if fab_item.get("category") == "izar":
            raise HTTPException(400, "Izar fabrics can only be used for Lower Bottom / Izar, not Kurta & Saya.")

    iz_fab_item = None
    if iz_fab_id:
        iz_fab_item = _find_fabric(iz_fab_id)
        if not iz_fab_item:
            raise HTTPException(404, "Selected izar fabric no longer exists.")

    emb_item = None
    if emb_id:
        emb_item = _find_embroidery(emb_id)
        if not emb_item:
            raise HTTPException(404, "Selected embroidery design no longer exists.")

    need_fabric_swap = bool(fab_item and (fab_id != initial_fabric_id or outfit_mode_changed))
    reset_to_white = bool(not fab_id and initial_fabric_id)
    active_fab_path = (FABRICS_DIR / fab_item["filename"]) if fab_item else None
    orig_photo_path = sdir / f"original_{view}.jpg"
    use_orig_legs_ref = bool(orig_photo_path.is_file() and need_length_change and izar == "original")
    use_orig_photo_ref = bool(
        orig_photo_path.is_file()
        and (
            (need_izar_change and izar == "original")
            or (need_topi_change and topi == "original")
            or use_orig_legs_ref
        )
    )
    izar_change_arg = izar if need_izar_change else None
    topi_change_arg = topi if need_topi_change else None
    topi_ref_path: Optional[Path] = None
    topi_ref2_path: Optional[Path] = None
    if need_topi_change and topi != "original":
        if not hw_item:
            lbl = TOPI_STYLES[topi]["label"]
            raise HTTPException(400, f"Please upload and select a {lbl} design image first (or choose Keep Original).")
        topi_ref_path = HEADWEAR_DIR / hw_item["filename"]
        if topi == "pagri":
            topi_ref2_path = _pagri_fit_ref_path()
    use_topi_ref = bool(topi_ref_path and topi_ref_path.is_file())
    use_topi_ref2 = bool(use_topi_ref and topi_ref2_path and topi_ref2_path.is_file())
    use_izar_fab = bool(need_izar_change and iz_fab_item and izar != "original")

    model = _get_model()
    size = _get_image_size()

    # ------------------------------------------------------------------
    # CASE 1: No Makhi color selected (Outfit Mode / Topi / Embroidery / Fabric / Izar only)
    # 1 Gemini call per combo, cached permanently on disk!
    # ------------------------------------------------------------------
    if not color:
        plain_ver = "PLAIN_EMB_V5" if emb_id else "PLAIN_FAB_V3"
        mode_tag = f"|MODE:{mode}" if outfit_mode_changed or mode != DEFAULT_OUTFIT_MODE else ""
        len_tag = f"|KL2:{k_len}|SL2:{s_len}" if (need_length_change or k_len != DEFAULT_KURTA_LENGTH or s_len != DEFAULT_SAYA_LENGTH) else ""
        topi_tag = f"|TOPI4:{topi}|TI:{hw_id}" if need_topi_change else ""
        izar_tag = f"|IZAR:{izar}|IFAB:{iz_fab_id}" if need_izar_change else ""
        cache_src = f"{plain_ver}|{session_id}|{view}|{initial_fabric_id}|{fab_id}|{emb_id}|{model}|{size}{mode_tag}{len_tag}{topi_tag}{izar_tag}"
        render_key = hashlib.sha256(cache_src.encode("utf-8")).hexdigest()[:20]
        render_path = sdir / "renders" / f"{render_key}.png"

        if render_path.is_file() and not force:
            url = f"/api/gemini/session/{session_id}/render/{render_key}"
            meta.setdefault("latest_urls", {})[view] = url
            _write_session_meta(session_id, meta)
            return {
                "ok": True,
                "cached": True,
                "api_called": False,
                "mode": "cached",
                "image_url": url,
                "view": view,
            }

        if not _get_api_key():
            raise HTTPException(503, "Studio API key is not configured. Please add it in Admin Panel.")

        def _run_emb_only() -> Image.Image:
            base_im = Image.open(base_path).convert("RGB")
            imgs = [base_im]
            if need_fabric_swap and fab_item:
                imgs.append(Image.open(FABRICS_DIR / fab_item["filename"]).convert("RGB"))
            if use_izar_fab and iz_fab_item:
                imgs.append(Image.open(FABRICS_DIR / iz_fab_item["filename"]).convert("RGB"))
            has_upright_sheet = False
            if emb_item:
                emb_ref_im, has_upright_sheet = _prepare_embroidery_ref_for_view(emb_item, view)
                imgs.append(emb_ref_im)
            if use_topi_ref and topi_ref_path is not None:
                imgs.append(Image.open(topi_ref_path).convert("RGB"))
            if use_topi_ref2 and topi_ref2_path is not None:
                imgs.append(Image.open(topi_ref2_path).convert("RGB"))
            if use_orig_photo_ref:
                imgs.append(Image.open(orig_photo_path).convert("RGB"))
            prompt = _build_customize_prompt(
                view=view,
                embroidery_name=emb_item["name"] if emb_item else None,
                makhi_color=None,
                makhi_color_name=None,
                fabric_name=fab_item["name"] if need_fabric_swap and fab_item else None,
                fabric_category=fab_item["category"] if need_fabric_swap and fab_item else None,
                fabric_notes=fab_item.get("notes") if need_fabric_swap and fab_item else None,
                has_makhi_ref=False,
                reset_to_white_fabric=reset_to_white,
                izar_style_change=izar_change_arg,
                has_orig_pants_ref=use_orig_photo_ref,
                outfit_mode=mode,
                outfit_mode_changed=outfit_mode_changed,
                izar_fabric_name=iz_fab_item["name"] if use_izar_fab and iz_fab_item else None,
                izar_fabric_notes=iz_fab_item.get("notes") if use_izar_fab and iz_fab_item else None,
                topi_style_change=topi_change_arg,
                has_topi_ref=use_topi_ref,
                has_topi_ref2=use_topi_ref2,
                headwear_name=hw_item["name"] if hw_item else None,
                headwear_notes=hw_item.get("notes") if hw_item else None,
                has_upright_paan_sheet=has_upright_sheet,
                kurta_length=k_len,
                saya_length=s_len,
                kurta_length_changed=kurta_len_changed,
                saya_length_changed=saya_len_changed,
                initial_kurta_length=initial_kurta_length,
                initial_saya_length=initial_saya_length,
                has_orig_legs_ref=use_orig_legs_ref,
            )
            ar = _closest_aspect_ratio(base_im.width, base_im.height)
            return _call_gemini_image(prompt, imgs, aspect_ratio=ar, model=model, image_size=size)

        try:
            out_im = await run_in_threadpool(_run_emb_only)
            out_im.save(render_path, format="PNG")
            url = f"/api/gemini/session/{session_id}/render/{render_key}"
            meta.setdefault("latest_urls", {})[view] = url
            _write_session_meta(session_id, meta)
            return {
                "ok": True,
                "cached": False,
                "api_called": True,
                "mode": "gemini",
                "image_url": url,
                "view": view,
            }
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(
                502, f"Virtual customization failed: {type(e).__name__}: {str(e)[:280]}"
            )

    # ------------------------------------------------------------------
    # CASE 2: Makhi color selected (with or without Outfit Mode / Topi / Embroidery / Fabric / Izar)
    # 1 Gemini call per combo renders real Embroidery + real Single Makhi in chroma key color.
    # ALL 15+ Makhi color swaps & custom colors recolor IN-PLACE with 0 API calls!
    # ------------------------------------------------------------------
    makhi_ref_path = MASTER_DIR / ("makhi_back_ref.jpg" if view == "back" else "makhi_ref.jpg")
    if not makhi_ref_path.is_file():
        makhi_ref_path = MASTER_DIR / "makhi_ref.jpg"
    use_makhi_ref = makhi_ref_path.is_file()

    emb_file_path = (EMB_DIR / emb_item["filename"]) if emb_item else None
    key_info = lc.pick_key_makhi_for_embroidery(emb_file_path, fabric_path=active_fab_path)

    km_ver_tag = "KEYMASTER_V5" if emb_id else "KEYMASTER_V3"
    mode_tag = f"|MODE:{mode}" if outfit_mode_changed or mode != DEFAULT_OUTFIT_MODE else ""
    len_tag = f"|KL2:{k_len}|SL2:{s_len}" if (need_length_change or k_len != DEFAULT_KURTA_LENGTH or s_len != DEFAULT_SAYA_LENGTH) else ""
    topi_tag = f"|TOPI4:{topi}|TI:{hw_id}" if need_topi_change else ""
    izar_tag = f"|IZAR:{izar}|IFAB:{iz_fab_id}" if need_izar_change else ""
    km_src = f"{km_ver_tag}|{session_id}|{view}|{initial_fabric_id}|{fab_id}|{emb_id}|{key_info['channel']}|{model}|{size}|{int(use_makhi_ref)}{mode_tag}{len_tag}{topi_tag}{izar_tag}"
    km_key = hashlib.sha256(km_src.encode("utf-8")).hexdigest()[:20]
    km_path = sdir / "renders" / f"km_{km_key}.png"

    api_called = False
    if not km_path.is_file() or force:
        if not _get_api_key():
            raise HTTPException(503, "Studio API key is not configured. Please add it in Admin Panel.")

        def _gen_keymaster() -> Image.Image:
            base_im = Image.open(base_path).convert("RGB")
            imgs = [base_im]
            if need_fabric_swap and fab_item:
                imgs.append(Image.open(FABRICS_DIR / fab_item["filename"]).convert("RGB"))
            if use_izar_fab and iz_fab_item:
                imgs.append(Image.open(FABRICS_DIR / iz_fab_item["filename"]).convert("RGB"))
            has_upright_sheet = False
            if emb_item:
                emb_ref_im, has_upright_sheet = _prepare_embroidery_ref_for_view(emb_item, view)
                imgs.append(emb_ref_im)
            if use_makhi_ref:
                imgs.append(Image.open(makhi_ref_path).convert("RGB"))
            if use_topi_ref and topi_ref_path is not None:
                imgs.append(Image.open(topi_ref_path).convert("RGB"))
            if use_topi_ref2 and topi_ref2_path is not None:
                imgs.append(Image.open(topi_ref2_path).convert("RGB"))
            if use_orig_photo_ref:
                imgs.append(Image.open(orig_photo_path).convert("RGB"))
            prompt = _build_customize_prompt(
                view=view,
                embroidery_name=emb_item["name"] if emb_item else None,
                makhi_color=key_info["hex"],
                makhi_color_name=key_info["name"],
                fabric_name=fab_item["name"] if need_fabric_swap and fab_item else None,
                fabric_category=fab_item["category"] if need_fabric_swap and fab_item else None,
                fabric_notes=fab_item.get("notes") if need_fabric_swap and fab_item else None,
                has_makhi_ref=use_makhi_ref,
                reset_to_white_fabric=reset_to_white,
                izar_style_change=izar_change_arg,
                has_orig_pants_ref=use_orig_photo_ref,
                outfit_mode=mode,
                outfit_mode_changed=outfit_mode_changed,
                izar_fabric_name=iz_fab_item["name"] if use_izar_fab and iz_fab_item else None,
                izar_fabric_notes=iz_fab_item.get("notes") if use_izar_fab and iz_fab_item else None,
                topi_style_change=topi_change_arg,
                has_topi_ref=use_topi_ref,
                has_topi_ref2=use_topi_ref2,
                headwear_name=hw_item["name"] if hw_item else None,
                headwear_notes=hw_item.get("notes") if hw_item else None,
                has_upright_paan_sheet=has_upright_sheet,
                kurta_length=k_len,
                saya_length=s_len,
                kurta_length_changed=kurta_len_changed,
                saya_length_changed=saya_len_changed,
                initial_kurta_length=initial_kurta_length,
                initial_saya_length=initial_saya_length,
                has_orig_legs_ref=use_orig_legs_ref,
            )
            ar = _closest_aspect_ratio(base_im.width, base_im.height)
            return _call_gemini_image(prompt, imgs, aspect_ratio=ar, model=model, image_size=size)

        try:
            km_im = await run_in_threadpool(_gen_keymaster)
            km_im.save(km_path, format="PNG")
            api_called = True
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(
                502, f"Virtual customization failed: {type(e).__name__}: {str(e)[:280]}"
            )

    km_ver = km_path.stat().st_mtime_ns
    cache_src = f"INPLACE_V4|{km_key}|{km_ver}|{color.upper()}"
    render_key = hashlib.sha256(cache_src.encode("utf-8")).hexdigest()[:20]
    render_path = sdir / "renders" / f"{render_key}.png"

    if render_path.is_file() and not force:
        url = f"/api/gemini/session/{session_id}/render/{render_key}"
        meta.setdefault("latest_urls", {})[view] = url
        _write_session_meta(session_id, meta)
        return {
            "ok": True,
            "cached": True,
            "api_called": api_called,
            "mode": "cached",
            "image_url": url,
            "view": view,
        }

    def _recolor_inplace() -> tuple[Image.Image, int]:
        km_im = Image.open(km_path).convert("RGB")
        base_im = Image.open(base_path).convert("RGB")
        return lc.recolor_inplace_makhi(
            km_im,
            base_im,
            color.upper(),
            key_channel=key_info["channel"],
            colored_fabric=bool(fab_id),
        )

    out_im, stitch_px = await run_in_threadpool(_recolor_inplace)
    out_im.save(render_path, format="PNG")
    url = f"/api/gemini/session/{session_id}/render/{render_key}"
    meta.setdefault("latest_urls", {})[view] = url
    _write_session_meta(session_id, meta)
    return {
        "ok": True,
        "cached": False,
        "api_called": api_called,
        "mode": "gemini_locked" if api_called else "inplace_recolor",
        "stitch_pixels": stitch_px,
        "image_url": url,
        "view": view,
    }


@router.get("/api/gemini/session/{session_id}/image/{kind}")
def get_session_image(session_id: str, kind: str):
    if kind not in ("original_front", "original_back", "base_front", "base_back"):
        raise HTTPException(404, "Image not found.")
    sdir = _session_dir(session_id)
    ext = "png" if kind.startswith("base_") else "jpg"
    p = sdir / f"{kind}.{ext}"
    if not p.is_file():
        raise HTTPException(404, "Image not found.")
    media = "image/png" if ext == "png" else "image/jpeg"
    return FileResponse(p, media_type=media, headers={"Cache-Control": "no-store"})


@router.get("/api/gemini/session/{session_id}/render/{render_key}")
def get_session_render(session_id: str, render_key: str):
    if not re.fullmatch(r"[a-f0-9]{20}", render_key):
        raise HTTPException(404, "Render not found.")
    sdir = _session_dir(session_id)
    p = sdir / "renders" / f"{render_key}.png"
    if not p.is_file():
        raise HTTPException(404, "Render not found.")
    return FileResponse(p, media_type="image/png", headers={"Cache-Control": "public, max-age=3600"})


@router.get("/api/gemini/session/{session_id}/qr.png")
def get_session_qr(session_id: str, request: Request):
    _session_dir(session_id)
    public = os.getenv("PUBLIC_URL", "").rstrip("/") or str(request.base_url).rstrip("/")
    buf = io.BytesIO()
    qrcode.make(f"{public}/share/{session_id}", box_size=10, border=2).save(buf, "PNG")
    return Response(buf.getvalue(), media_type="image/png")


@router.get("/share/{session_id}", response_class=HTMLResponse)
def share_session_page(session_id: str):
    meta = _read_session_meta(session_id)
    latest = meta.get("latest_urls") or meta.get("base_urls") or {}
    cards = []
    for side, label in (("front", "Front View"), ("back", "Back View")):
        if side in latest:
            url = latest[side]
            cards.append(
                f'<div class="card"><h2>{label}</h2>'
                f'<img src="{url}" alt="{label}">'
                f'<a class="btn" href="{url}" download="kurta-saya-{side}.png">Download {label}</a></div>'
            )
    cards_html = "".join(cards)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name="theme-color" content="#f6f3ec">
<title>Your Bohra Kurta Saya Look</title>
<style>
  body{{margin:0;background:radial-gradient(circle at 85% 0%,#fff 0%,#f6f3ec 60%,#eee9de 100%);color:#1a2621;font:15px/1.45 system-ui,-apple-system,sans-serif;padding:24px 16px 40px;text-align:center;min-height:100vh}}
  h1{{font-family:Georgia,serif;font-weight:700;margin:0 0 6px;color:#145c49;font-size:26px}}
  .grid{{display:flex;flex-wrap:wrap;gap:18px;justify-content:center;max-width:960px;margin:20px auto}}
  .card{{background:#ffffff;border:1px solid #e4ddd0;border-radius:18px;padding:16px;max-width:420px;width:100%;box-shadow:0 8px 26px rgba(24,38,33,0.08)}}
  .card h2{{margin:0 0 12px;font-size:17px;color:#1a2621}}
  img{{width:100%;border-radius:12px;display:block;background:#f4f1ea}}
  .btn{{display:block;margin-top:14px;padding:13px;border-radius:12px;background:linear-gradient(135deg,#196b55,#114b3b);color:#ffffff;font-weight:700;text-decoration:none;box-shadow:0 6px 16px rgba(20,92,73,0.22)}}
</style>
</head>
<body>
  <h1>Your Custom Kurta Saya</h1>
  <p style="color:#5f6f67;margin:0">Tap below to save your virtual try-on photos.</p>
  <div class="grid">{cards_html}</div>
</body>
</html>"""

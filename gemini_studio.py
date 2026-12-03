"""Gemini-powered Bohra Kurta Saya Standee Virtual Try-On Studio.

Uses the official `google-genai` SDK Interactions API (`client.interactions.create`)
with `gemini-nano-banana-2.1` (default) or `gemini-3-pro-image` for:
1. Dressing customer Front and Back photos into the single Master Kurta Saya outfit.
2. Applying uploaded Embroidery designs (collar / cuffs on front, upper-back paan & collar on back)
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
SAMPLES_DIR = STUDIO_DATA / "samples"
SESSIONS_DIR = STUDIO_DATA / "sessions"
EMB_META_FILE = EMB_DIR / "catalog.json"
FABRICS_META_FILE = FABRICS_DIR / "catalog.json"
MAKHI_COLORS_FILE = STUDIO_DATA / "makhi_colors.json"

for _p in (MASTER_DIR, EMB_DIR, FABRICS_DIR, SAMPLES_DIR, SESSIONS_DIR):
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
}

EMB_PLACEMENTS = {
    "both": "Collar, Cuffs & Back Paan",
    "front": "Front Collar & Cuffs",
    "back": "Back Paan & Collar",
}

ALLOWED_MODELS = {
    "gemini-nano-banana-2.1": "Nano Banana 2.1 (Recommended — fast, high fidelity)",
    "gemini-3-pro-image": "Nano Banana Pro (Premium detail & reasoning)",
}
DEFAULT_MODEL = "gemini-nano-banana-2.1"
ALLOWED_SIZES = {"1K", "2K"}
MAX_UPLOAD_BYTES = 15 * 1024 * 1024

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


async def _read_uploaded_image(up: UploadFile, max_side: int = 1600) -> Image.Image:
    raw = await up.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Image exceeds 15 MB limit.")
    try:
        im = Image.open(io.BytesIO(raw))
        im.load()
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        return im
    except Exception:
        raise HTTPException(400, "Invalid or unsupported image file.")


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
    hint = f" Model response: {txt[:220]}" if txt else ""
    raise RuntimeError(f"Gemini did not return an image.{hint}")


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
            "GEMINI_API_KEY is not configured. Click 'Setup & API Key' in the top bar to enter your Gemini API key."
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

def _load_embroideries(include_disabled: bool = False) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if EMB_META_FILE.exists():
        try:
            items = json.loads(EMB_META_FILE.read_text(encoding="utf-8"))
        except Exception:
            items = []

    # Remove entries whose image file no longer exists
    items = [it for it in items if (EMB_DIR / it["filename"]).is_file()]
    known_files = {it["filename"] for it in items}

    # Auto-register any seeded image files (e.g., classic_brown_floral.jpg), skipping extracted _strip/_paan PNGs
    changed = False
    for img_path in sorted(EMB_DIR.glob("*")):
        if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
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
                "created_at": int(time.time()),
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
            "created_at": it.get("created_at", int(time.time())),
        }
        normalized.append(entry)

    if changed or not EMB_META_FILE.exists():
        EMB_META_FILE.write_text(json.dumps(normalized, indent=2), encoding="utf-8")

    out = []
    for it in normalized:
        if not (include_disabled or it["enabled"]):
            continue
        strip_p = EMB_DIR / f"{it['id']}_strip.png"
        paan_p = EMB_DIR / f"{it['id']}_paan.png"
        sv = int(strip_p.stat().st_mtime) if strip_p.is_file() else 0
        pv = int(paan_p.stat().st_mtime) if paan_p.is_file() else 0
        out.append(
            {
                **it,
                "placement_label": EMB_PLACEMENTS.get(it["placement"], EMB_PLACEMENTS["both"]),
                "image_url": f"/api/gemini/embroideries/{it['id']}/image",
                "strip_url": f"/api/gemini/embroideries/{it['id']}/asset/strip?v={sv}",
                "paan_url": f"/api/gemini/embroideries/{it['id']}/asset/paan?v={pv}",
            }
        )
    return out


def _ensure_embroidery_assets(emb_item: dict[str, Any]) -> tuple[Path, Path]:
    """Ensure local transparent strip.png & upright paan.png exist for this embroidery item (0 API calls)."""
    emb_id = emb_item["id"]
    src_path = EMB_DIR / emb_item["filename"]
    strip_path = EMB_DIR / f"{emb_id}_strip.png"
    paan_path = EMB_DIR / f"{emb_id}_paan.png"
    if src_path.is_file() and (not strip_path.is_file() or not paan_path.is_file()):
        try:
            lc.extract_embroidery_assets(src_path, strip_path, paan_path)
        except Exception:
            pass
    return strip_path, paan_path


def _save_embroideries(items: list[dict[str, Any]]) -> None:
    clean = [
        {
            "id": it["id"],
            "name": it["name"],
            "filename": it["filename"],
            "placement": it.get("placement") if it.get("placement") in EMB_PLACEMENTS else "both",
            "notes": (it.get("notes") or "").strip(),
            "enabled": bool(it.get("enabled", True)),
            "created_at": it.get("created_at", int(time.time())),
        }
        for it in items
    ]
    EMB_META_FILE.write_text(json.dumps(clean, indent=2), encoding="utf-8")


def _find_embroidery(emb_id: str) -> Optional[dict[str, Any]]:
    for it in _load_embroideries(include_disabled=True):
        if it["id"] == emb_id:
            return it
    return None


def _load_fabrics(include_disabled: bool = False) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if FABRICS_META_FILE.exists():
        try:
            items = json.loads(FABRICS_META_FILE.read_text(encoding="utf-8"))
        except Exception:
            items = []

    items = [it for it in items if (FABRICS_DIR / it["filename"]).is_file()]
    known_files = {it["filename"] for it in items}

    changed = False
    for img_path in sorted(FABRICS_DIR.glob("*")):
        if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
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
                "created_at": int(time.time()),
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
                "created_at": it.get("created_at", int(time.time())),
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
    clean = [
        {
            "id": it["id"],
            "name": it["name"],
            "filename": it["filename"],
            "category": it.get("category") if it.get("category") in FABRIC_CATEGORIES else "saya_kurta",
            "notes": (it.get("notes") or "").strip(),
            "enabled": bool(it.get("enabled", True)),
            "created_at": it.get("created_at", int(time.time())),
        }
        for it in items
    ]
    FABRICS_META_FILE.write_text(json.dumps(clean, indent=2), encoding="utf-8")


def _find_fabric(fabric_id: str) -> Optional[dict[str, Any]]:
    for it in _load_fabrics(include_disabled=True):
        if it["id"] == fabric_id:
            return it
    return None


def _load_makhi_colors(include_disabled: bool = False) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if MAKHI_COLORS_FILE.exists():
        try:
            items = json.loads(MAKHI_COLORS_FILE.read_text(encoding="utf-8"))
        except Exception:
            items = []
    if not items and not MAKHI_COLORS_FILE.exists():
        now = int(time.time())
        items = [{**c, "created_at": now} for c in DEFAULT_MAKHI_COLORS]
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
                "created_at": it.get("created_at", int(time.time())),
            }
        )
    return [it for it in normalized if include_disabled or it["enabled"]]


def _save_makhi_colors(items: list[dict[str, Any]]) -> None:
    clean = [
        {
            "id": it["id"],
            "name": it["name"],
            "hex": it["hex"].upper(),
            "enabled": bool(it.get("enabled", True)),
            "created_at": it.get("created_at", int(time.time())),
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

def _master_path(side: str) -> Path:
    if side not in ("front", "back"):
        raise HTTPException(400, "Invalid outfit side.")
    return MASTER_DIR / f"master_{side}.jpg"


# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------

def _build_dress_prompt(view: str, has_back_master: bool) -> str:
    if view == "front":
        return (
            "Image 1 is a full-length FRONT photograph of a customer standing in front of a standee camera. "
            "Image 2 is the master reference photograph of a traditional Dawoodi Bohra white Kurta Saya outfit "
            "(white inner kurta with standing collar and front button placket, long tailored open-front white saya coat "
            "with standing band collar and long sleeves, and plain light grey/white izar trousers). "
            "Edit Image 1 ONLY to dress the customer in this exact plain white Bohra Kurta Saya outfit matching the cut, "
            "length, silhouette, and natural fabric drape of Image 2. "
            "Preserve the customer's exact face, expression, glasses, topi (cap), beard, skin tone, hands, body proportions, "
            "posture, feet/socks/shoes, and the ENTIRE background, floor, wall, and lighting 100% unchanged from Image 1. "
            "Keep the saya collar, front opening edges, inner kurta placket, and sleeve cuffs PLAIN crisp white cotton with "
            "clean tailoring seams and NO embroidery and NO colored makhi trim yet (so embroidery and makhi color can be "
            "customized cleanly afterwards). Do not transfer the identity or background of Image 2. "
            "Output one photorealistic full-length front photograph with no text or logos."
        )
    master_desc = (
        "Image 2 is the master reference photograph of the BACK of the traditional Dawoodi Bohra white Kurta Saya outfit."
        if has_back_master
        else "Image 2 shows the master front reference of the traditional Dawoodi Bohra white Kurta Saya outfit for fabric, length, collar, and tailoring consistency."
    )
    return (
        f"Image 1 is a full-length BACK photograph of a customer standing facing away from the standee camera. "
        f"{master_desc} "
        "Edit Image 1 ONLY to dress the customer from the back in this exact plain white Bohra Saya robe over izar trousers, "
        "matching the crisp white cotton fabric, full calf/ankle length, long sleeves, standing band collar, and tailored drape of Image 2. "
        "Preserve the customer's exact back of head/topi, shoulders, body proportions, posture, arms, hands, feet, and the ENTIRE "
        "background, wall, floor, and lighting 100% unchanged from Image 1. "
        "Keep the upper back panel, back of the standing collar, and sleeve cuffs PLAIN smooth white cotton with NO embroidery "
        "and NO colored trim yet. Do not add text or logos. Output one photorealistic full-length back photograph."
    )


def _build_customize_prompt(
    view: str,
    embroidery_name: Optional[str],
    makhi_color: Optional[str],
    makhi_color_name: Optional[str],
    fabric_name: Optional[str] = None,
    fabric_category: Optional[str] = None,
    fabric_notes: Optional[str] = None,
) -> str:
    has_fabric = bool(fabric_name)
    has_emb = bool(embroidery_name)
    has_makhi = bool(makhi_color)
    color_label = (
        f"{makhi_color_name} ({makhi_color})" if makhi_color_name else (makhi_color or "")
    )
    fabric_img_num = 2 if has_fabric else None
    emb_img_num = (3 if has_fabric else 2) if has_emb else None

    def _fabric_instruction(v: str) -> str:
        cat = fabric_category or "saya_kurta"
        if v == "front":
            target_area = {
                "saya_kurta": "BOTH the outer open-front saya robe AND the inner kurta (keeping izar trousers natural/complementary)",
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
            f"texture, and subtle pattern in Image {fabric_img_num}. Re-render {target_area} in that EXACT fabric material, "
            "preserving all natural tailoring seams, draping folds, shadows, and lighting from Image 1."
        )

    if view == "front":
        parts = [
            "Image 1 is a full-length FRONT photograph of a customer wearing a plain white traditional Dawoodi Bohra Kurta Saya.",
            "Edit Image 1 ONLY on the designated garment fabric, embroidery, and makhi trim zones. "
            "Keep the customer's face, glasses, topi, beard, hands, body shape, posture, trousers, feet, "
            "the entire room/wall/floor background, lighting, and natural cloth folds 100% IDENTICAL to Image 1.",
        ]
        if has_fabric:
            parts.append(_fabric_instruction("front"))
        if has_emb:
            parts.append(
                f"EMBROIDERY (from Image {emb_img_num} — '{embroidery_name}'): Look closely at the embroidery pattern, motifs, stitch density, "
                f"and thread colors in Image {emb_img_num}. Apply that EXACT border/strip embroidery design cleanly onto the standing collar band "
                "of the saya (wrapping naturally around the left and right collar panels) and as a matching neat embroidered trim "
                f"along the outer edges of both sleeve cuffs. If Image {emb_img_num} has a narrow border strip and a large heart/paan motif, use ONLY "
                "the strip/border embroidery on the front collar and cuffs (do NOT paste the large back paan motif onto the front chest)."
            )
        else:
            parts.append(
                "EMBROIDERY: Keep the standing saya collar free of any embroidery pattern."
            )

        if has_makhi:
            parts.append(
                f"MAKHI COLOR ({color_label}): Apply fine, crisp, authentic hand-stitched makhi (delicate narrow decorative scalloped edging / "
                f"piping trim about 3–5 mm wide) in exact color {color_label} STRICTLY ONLY on the UPPER CHEST zone and sleeve cuffs: "
                "(1) along the inner kurta front button placket edge from the neck down to the bottom of the chest placket; "
                "(2) along the left and right UPPER front opening edges of the open-front saya ONLY from the bottom of the collar down to mid-chest / "
                "bottom-of-placket level — STOP AT CHEST HEIGHT and DO NOT run makhi down the lower front opening edges toward the hem (keep the lower "
                "half of both front saya opening edges completely plain white with NO colored makhi); "
                "(3) finely edging the lower rim of both sleeve cuffs. Make the thread sheen, tiny stitch texture, and shadows completely photorealistic."
            )
        else:
            parts.append(
                "MAKHI: Keep the front saya opening edges and placket clean with no colored makhi trim."
            )

        parts.append(
            "Output one photorealistic full-length front photograph matching Image 1's exact framing, with no text or watermarks."
        )
        return "\n\n".join(parts)

    # Back view customization
    parts = [
        "Image 1 is a full-length BACK photograph of a customer wearing a plain white traditional Dawoodi Bohra Saya.",
        "Edit Image 1 ONLY on the designated garment fabric, embroidery, and makhi trim zones. "
        "Keep the customer's head/topi, posture, arms, hands, trousers, feet, the entire room/wall/floor background, "
        "lighting, and natural cloth folds 100% IDENTICAL to Image 1.",
    ]
    if has_fabric:
        parts.append(_fabric_instruction("back"))
    if has_emb:
        parts.append(
            f"BACK EMBROIDERY (from Image {emb_img_num} — '{embroidery_name}'): Look closely at the embroidery design in Image {emb_img_num}. "
            f"If Image {emb_img_num} shows a heart-shaped / leaf-shaped (paan) or central ornamental motif, embroider that EXACT motif "
            "centered neatly on the upper back of the saya (just below the back collar yoke, between the shoulder blades, "
            "appropriately sized ~12–16 cm and conforming naturally to the cloth folds). "
            "CRITICAL ORIENTATION REQUIREMENT FOR THE BACK PAAN: The paan/heart motif MUST be oriented UPRIGHT like a classic heart (♥) — "
            "with the TWO ROUNDED CURVED LOBES and top cleft at the TOP (closest to the back collar/shoulders) and the SINGLE SHARP POINTED TIP "
            "pointing STRAIGHT DOWNWARD toward the waist/lower back. Even if the motif appears tilted or upside-down in Image "
            f"{emb_img_num}, you MUST rotate it so the rounded lobes are at the TOP and the pointed tip points STRAIGHT DOWNWARD — NEVER upside-down like a spade (♠). "
            f"Also wrap the matching strip/border embroidery from Image {emb_img_num} cleanly across the back of the standing collar band "
            "and along the visible edges of both sleeve cuffs."
        )
    else:
        parts.append(
            "BACK EMBROIDERY: Keep the back collar and upper back panel free of any embroidery."
        )

    if has_makhi:
        parts.append(
            f"MAKHI COLOR ({color_label}): Apply fine, crisp hand-stitched makhi (delicate narrow decorative edging/piping, ~3–5 mm wide) "
            f"in exact color {color_label} neatly along the top/bottom edge of the back standing collar and along the edges of both sleeve cuffs. "
            "Ensure realistic thread texture and natural shadows."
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


@router.get("/api/gemini/config")
def get_config():
    key = _get_api_key()
    mf = _master_path("front")
    mb = _master_path("back")
    return {
        "configured": bool(key),
        "masked_key": _mask_key(key),
        "model": _get_model(),
        "image_size": _get_image_size(),
        "models": [{"id": k, "label": v} for k, v in ALLOWED_MODELS.items()],
        "has_master_front": mf.is_file(),
        "has_master_back": mb.is_file(),
        "master_front_url": f"/api/gemini/master-outfit/front?v={int(mf.stat().st_mtime)}" if mf.is_file() else None,
        "master_back_url": f"/api/gemini/master-outfit/back?v={int(mb.stat().st_mtime)}" if mb.is_file() else None,
        "has_sample_front": (SAMPLES_DIR / "sample_front.jpg").is_file(),
    }


@router.post("/api/gemini/config")
async def update_config(
    api_key: Optional[str] = Form(None),
    model: Optional[str] = Form(None),
    image_size: Optional[str] = Form(None),
):
    updates: dict[str, str] = {}
    if api_key is not None and api_key.strip():
        updates["GEMINI_API_KEY"] = api_key.strip()
    if model is not None and model.strip():
        updates["GEMINI_MODEL"] = _normalize_model(model)
    if image_size is not None and image_size.strip():
        updates["GEMINI_IMAGE_SIZE"] = _normalize_size(image_size)
    if updates:
        _save_env_values(updates)
    return get_config()


@router.post("/api/gemini/test")
async def test_api_key(api_key: Optional[str] = Form(None)):
    key = (api_key or "").strip() or _get_api_key()
    if not key:
        raise HTTPException(400, "Enter a Gemini API key first.")

    def _ping() -> str:
        from google import genai

        client = genai.Client(api_key=key)
        # Validate key directly via lightweight models lookup first (unaffected by generation traffic spikes)
        chosen = _get_model()
        try:
            m = client.models.get(model=chosen)
            name = getattr(m, "display_name", None) or getattr(m, "name", None) or chosen
            return f"Key valid · {name}"
        except Exception as first_err:
            # If the specific model lookup isn't supported, fall back to listing first available model
            status = getattr(first_err, "status_code", None)
            if status in (400, 401, 403):
                raise
            models_iter = iter(client.models.list())
            first = next(models_iter, None)
            if first is None:
                raise first_err
            return f"Key valid · {chosen}"

    try:
        reply = await run_in_threadpool(_ping)
        return {"ok": True, "reply": reply, "model": _get_model()}
    except Exception as e:
        raise HTTPException(400, f"Gemini API check failed: {type(e).__name__}: {str(e)[:220]}")


@router.post("/api/gemini/master-outfit")
async def upload_master_outfit(
    side: str = Form("front"),
    image: UploadFile = File(...),
):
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
):
    clean_name = name.strip()[:80]
    if not clean_name:
        raise HTTPException(400, "Please enter a name for this embroidery design.")
    clean_placement = placement if placement in EMB_PLACEMENTS else "both"
    clean_notes = notes.strip()[:120]
    im = await _read_uploaded_image(image, max_side=1400)
    emb_id = uuid.uuid4().hex[:12]
    fname = f"{emb_id}.jpg"
    im.save(EMB_DIR / fname, format="JPEG", quality=93)
    items = _load_embroideries(include_disabled=True)
    entry = {
        "id": emb_id,
        "name": clean_name,
        "filename": fname,
        "placement": clean_placement,
        "notes": clean_notes,
        "enabled": True,
        "created_at": int(time.time()),
    }
    items.append(entry)
    _save_embroideries(items)
    # Extract clean horizontal border strip + upright back paan ONCE (0 API calls)
    strip_p, paan_p = await run_in_threadpool(_ensure_embroidery_assets, entry)
    sv = int(strip_p.stat().st_mtime) if strip_p.is_file() else 0
    pv = int(paan_p.stat().st_mtime) if paan_p.is_file() else 0
    return {
        "ok": True,
        "item": {
            **entry,
            "placement_label": EMB_PLACEMENTS[clean_placement],
            "image_url": f"/api/gemini/embroideries/{emb_id}/image",
            "strip_url": f"/api/gemini/embroideries/{emb_id}/asset/strip?v={sv}",
            "paan_url": f"/api/gemini/embroideries/{emb_id}/asset/paan?v={pv}",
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
    for p in (
        EMB_DIR / removed["filename"],
        EMB_DIR / f"{emb_id}_strip.png",
        EMB_DIR / f"{emb_id}_paan.png",
    ):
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
    return FileResponse(p, media_type="image/jpeg")


@router.get("/api/gemini/embroideries/{emb_id}/asset/{kind}")
async def get_embroidery_asset(emb_id: str, kind: str):
    if kind not in ("strip", "paan"):
        raise HTTPException(404, "Unknown embroidery asset type.")
    it = _find_embroidery(emb_id)
    if not it:
        raise HTTPException(404, "Embroidery design not found.")
    strip_p, paan_p = await run_in_threadpool(_ensure_embroidery_assets, it)
    p = strip_p if kind == "strip" else paan_p
    if not p.is_file():
        raise HTTPException(404, f"Embroidery {kind} asset unavailable.")
    return FileResponse(p, media_type="image/png", headers={"Cache-Control": "no-store"})


@router.post("/api/gemini/embroideries/{emb_id}/flip-paan")
async def flip_embroidery_paan(emb_id: str):
    it = _find_embroidery(emb_id)
    if not it:
        raise HTTPException(404, "Embroidery design not found.")
    _, paan_p = await run_in_threadpool(_ensure_embroidery_assets, it)
    ok = await run_in_threadpool(lc.flip_paan_asset, paan_p)
    if not ok:
        raise HTTPException(400, "Could not flip paan motif.")
    v = int(paan_p.stat().st_mtime)
    return {"ok": True, "paan_url": f"/api/gemini/embroideries/{emb_id}/asset/paan?v={v}"}


@router.post("/api/gemini/embroideries/{emb_id}/asset/{kind}")
async def upload_embroidery_asset(emb_id: str, kind: str, image: UploadFile = File(...)):
    if kind not in ("strip", "paan"):
        raise HTTPException(400, "Asset kind must be 'strip' or 'paan'.")
    it = _find_embroidery(emb_id)
    if not it:
        raise HTTPException(404, "Embroidery design not found.")
    raw = await image.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Image exceeds 15 MB limit.")
    try:
        im = Image.open(io.BytesIO(raw))
        im.load()
        im = ImageOps.exif_transpose(im).convert("RGBA")
        im.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
    except Exception:
        raise HTTPException(400, "Invalid image file.")
    target = EMB_DIR / f"{emb_id}_{kind}.png"
    im.save(target, format="PNG")
    v = int(target.stat().st_mtime)
    return {"ok": True, "url": f"/api/gemini/embroideries/{emb_id}/asset/{kind}?v={v}"}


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
):
    clean_name = name.strip()[:80]
    if not clean_name:
        raise HTTPException(400, "Please enter a name for this fabric.")
    clean_cat = category if category in FABRIC_CATEGORIES else "saya_kurta"
    clean_notes = notes.strip()[:120]
    im = await _read_uploaded_image(image, max_side=1400)
    fabric_id = uuid.uuid4().hex[:12]
    fname = f"{fabric_id}.jpg"
    im.save(FABRICS_DIR / fname, format="JPEG", quality=93)
    items = _load_fabrics(include_disabled=True)
    entry = {
        "id": fabric_id,
        "name": clean_name,
        "filename": fname,
        "category": clean_cat,
        "notes": clean_notes,
        "enabled": True,
        "created_at": int(time.time()),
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
# Makhi Color palette routes
# ---------------------------------------------------------------------------

@router.get("/api/gemini/makhi-colors")
def list_makhi_colors(all: bool = False):
    return {"items": _load_makhi_colors(include_disabled=all)}


@router.post("/api/gemini/makhi-colors")
def add_makhi_color(
    name: str = Form(...),
    hex: str = Form(...),
):
    clean_name = name.strip()[:50]
    clean_hex = hex.strip().upper()
    if not clean_name:
        raise HTTPException(400, "Please enter a name for this Makhi color.")
    if not re.fullmatch(r"#[0-9A-F]{6}", clean_hex):
        raise HTTPException(422, "Makhi color must be a valid hex code like #7A3E26.")
    items = _load_makhi_colors(include_disabled=True)
    entry = {
        "id": uuid.uuid4().hex[:10],
        "name": clean_name,
        "hex": clean_hex,
        "enabled": True,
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
    items = _load_makhi_colors(include_disabled=True)
    kept = [it for it in items if it["id"] != color_id]
    if len(kept) == len(items):
        raise HTTPException(404, "Makhi color not found.")
    _save_makhi_colors(kept)
    return {"ok": True}


@router.post("/api/gemini/makhi-colors/reset")
def reset_makhi_colors():
    now = int(time.time())
    items = [{**c, "created_at": now} for c in DEFAULT_MAKHI_COLORS]
    _save_makhi_colors(items)
    return {"ok": True, "items": items}


def _ensure_session_zones(session_id: str, meta: dict[str, Any]) -> dict[str, Any]:
    """Ensure local garment zones exist for all views in meta.json (backfills older sessions automatically)."""
    sdir = _session_dir(session_id)
    zones = meta.setdefault("zones", {})
    anchors = meta.setdefault("anchors", {})
    changed = False
    for view in meta.get("views", []):
        if view not in zones:
            bp = sdir / f"base_{view}.png"
            if bp.is_file():
                im = Image.open(bp).convert("RGB")
                z = lc.detect_garment_zones(im, view)
                zones[view] = z
                anchors[view] = lc.zones_to_zoom_anchors(z, view)
                changed = True
    if changed:
        _write_session_meta(session_id, meta)
    return meta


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
        return _ensure_session_zones(meta["session_id"], meta)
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
        zones = meta.get("zones") or {}
        calibrated = any(bool((zones.get(v) or {}).get("calibrated")) for v in meta.get("views", []))
        out.append(
            {
                "session_id": sid,
                "label": meta.get("label") or f"Saved Look {sid[:6]}",
                "created_at": meta.get("created_at", int(mf.stat().st_mtime)),
                "views": meta.get("views", ["front"]),
                "thumb_url": thumb,
                "base_front_url": f"/api/gemini/session/{sid}/image/base_front",
                "calibrated": calibrated,
                "saved_state": meta.get("saved_state") or {},
            }
        )
    return {"items": out[:40]}


@router.get("/api/gemini/session/{session_id}")
async def get_stored_session(session_id: str):
    """Reload a permanently stored dressed session (0 API calls)."""
    meta = _read_session_meta(session_id)
    meta = await run_in_threadpool(_ensure_session_zones, session_id, meta)
    return meta


@router.post("/api/gemini/session/{session_id}/label")
def rename_stored_session(session_id: str, label: str = Form(...)):
    meta = _read_session_meta(session_id)
    clean = label.strip()[:60]
    if not clean:
        raise HTTPException(400, "Label cannot be empty.")
    meta["label"] = clean
    _write_session_meta(session_id, meta)
    return {"ok": True, "label": clean}


@router.delete("/api/gemini/session/{session_id}")
def delete_stored_session(session_id: str):
    sdir = _session_dir(session_id)
    shutil.rmtree(sdir, ignore_errors=True)
    return {"ok": True}


@router.post("/api/gemini/session/{session_id}/zones")
def save_session_zones(
    session_id: str,
    view: str = Form(...),
    zones_json: str = Form(...),
):
    """Save 1-time calibrated garment zone coordinates (collar, cuffs, upper-chest makhi, back paan)."""
    if view not in ("front", "back"):
        raise HTTPException(400, "View must be 'front' or 'back'.")
    meta = _read_session_meta(session_id)
    try:
        z = json.loads(zones_json)
        if not isinstance(z, dict):
            raise ValueError("Zones must be a JSON object")
    except Exception as e:
        raise HTTPException(422, f"Invalid zones payload: {e}")

    z["calibrated"] = True
    meta.setdefault("zones", {})[view] = z
    meta.setdefault("anchors", {})[view] = lc.zones_to_zoom_anchors(z, view)
    _write_session_meta(session_id, meta)
    return {"ok": True, "zones": z, "anchors": meta["anchors"][view]}


@router.post("/api/gemini/session/{session_id}/zones/reset")
async def reset_session_zones(session_id: str, view: str = Form(...)):
    """Re-run automatic local zone detection for the specified view (0 API calls)."""
    if view not in ("front", "back"):
        raise HTTPException(400, "View must be 'front' or 'back'.")
    meta = _read_session_meta(session_id)
    sdir = _session_dir(session_id)
    bp = sdir / f"base_{view}.png"
    if not bp.is_file():
        raise HTTPException(404, "Base image not found.")
    z = await run_in_threadpool(lambda: lc.detect_garment_zones(Image.open(bp).convert("RGB"), view))
    meta.setdefault("zones", {})[view] = z
    meta.setdefault("anchors", {})[view] = lc.zones_to_zoom_anchors(z, view)
    _write_session_meta(session_id, meta)
    return {"ok": True, "zones": z, "anchors": meta["anchors"][view]}


@router.post("/api/gemini/session/dress")
async def create_dressed_session(
    front_photo: UploadFile = File(...),
    back_photo: Optional[UploadFile] = File(None),
    label: str = Form(""),
    skip_ai_dress: bool = Form(False),
    reuse_existing: bool = Form(True),
):
    front_im = await _read_uploaded_image(front_photo, max_side=1536)
    back_im = await _read_uploaded_image(back_photo, max_side=1536) if back_photo else None

    # Compute photo fingerprint so re-uploading the same customer reuses the stored dressed image (0 API calls!)
    hasher = hashlib.sha256()
    hasher.update(front_im.resize((128, 128)).tobytes())
    if back_im is not None:
        hasher.update(b"|BACK|")
        hasher.update(back_im.resize((128, 128)).tobytes())
    hasher.update(b"|DIRECT" if skip_ai_dress else b"|AI")
    photo_hash = hasher.hexdigest()[:16]

    if reuse_existing:
        existing = await run_in_threadpool(_find_session_by_photo_hash, photo_hash, back_im is not None)
        if existing is not None:
            return {**existing, "reused": True}

    if not skip_ai_dress:
        if not _get_api_key():
            raise HTTPException(
                503,
                "Gemini API key not set. Open 'Setup & API Key' in the top bar and paste your Gemini API key.",
            )
        master_front_path = _master_path("front")
        if not master_front_path.is_file():
            raise HTTPException(
                400,
                "Master Kurta Saya outfit image is missing. Upload the master outfit in 'Setup & API Key'.",
            )
        master_back_path = _master_path("back")
        master_front_im = Image.open(master_front_path).convert("RGB")
        master_back_im = (
            Image.open(master_back_path).convert("RGB")
            if master_back_path.is_file()
            else master_front_im
        )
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

    def _prepare_view(view: str, cust_im: Image.Image, ref_im: Optional[Image.Image]):
        if skip_ai_dress:
            dressed = cust_im.copy()
        else:
            ar = _closest_aspect_ratio(cust_im.width, cust_im.height)
            prompt = _build_dress_prompt(view, has_back_master=master_back_path.is_file())
            assert ref_im is not None
            dressed = _call_gemini_image(prompt, [cust_im, ref_im], aspect_ratio=ar)
        # Save base image to disk IMMEDIATELY so a dressed image is never lost
        dressed.save(sdir / f"base_{view}.png", format="PNG")
        try:
            zones = lc.detect_garment_zones(dressed, view)
        except Exception:
            zones = lc.default_zones(view)
        anchors = lc.zones_to_zoom_anchors(zones, view)
        return dressed, zones, anchors

    try:
        dressed_front, front_zones, front_anchors = await run_in_threadpool(
            _prepare_view, "front", front_im, master_front_im
        )

        views = ["front"]
        zones_map: dict[str, Any] = {"front": front_zones}
        anchors: dict[str, Any] = {"front": front_anchors}
        base_urls = {"front": f"/api/gemini/session/{session_id}/image/base_front"}
        original_urls = {"front": f"/api/gemini/session/{session_id}/image/original_front"}
        latest_urls = {"front": base_urls["front"]}

        if back_im is not None:
            dressed_back, back_zones, back_anchors = await run_in_threadpool(
                _prepare_view, "back", back_im, master_back_im
            )
            views.append("back")
            zones_map["back"] = back_zones
            anchors["back"] = back_anchors
            base_urls["back"] = f"/api/gemini/session/{session_id}/image/base_back"
            original_urls["back"] = f"/api/gemini/session/{session_id}/image/original_back"
            latest_urls["back"] = base_urls["back"]

        clean_label = label.strip()[:60] or time.strftime("Customer %d %b · %I:%M %p")
        meta = {
            "session_id": session_id,
            "label": clean_label,
            "photo_hash": photo_hash,
            "created_at": int(time.time()),
            "model": "local-direct" if skip_ai_dress else _get_model(),
            "views": views,
            "zones": zones_map,
            "anchors": anchors,
            "base_urls": base_urls,
            "original_urls": original_urls,
            "latest_urls": latest_urls,
            "saved_state": {"fabric_id": "", "embroidery_id": "", "makhi_color": "", "makhi_color_name": "Plain White"},
        }
        (sdir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return {**meta, "reused": False}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            502, f"Virtual try-on failed: {type(e).__name__}: {str(e)[:280]}"
        )


@router.post("/api/gemini/session/{session_id}/customize")
async def customize_session(
    session_id: str,
    view: str = Form("front"),
    fabric_id: str = Form(""),
    embroidery_id: str = Form(""),
    makhi_color: str = Form(""),
    makhi_color_name: str = Form(""),
    engine: str = Form("local"),
    force: bool = Form(False),
):
    if view not in ("front", "back"):
        raise HTTPException(400, "View must be 'front' or 'back'.")
    meta = _read_session_meta(session_id)
    if view not in meta.get("views", []):
        raise HTTPException(400, f"This session does not have a {view} photo.")

    sdir = _session_dir(session_id)
    base_path = sdir / f"base_{view}.png"
    if not base_path.is_file():
        raise HTTPException(404, "Base dressed image not found.")

    fab_id = fabric_id.strip()
    emb_id = embroidery_id.strip()
    color = makhi_color.strip()
    color_name = makhi_color_name.strip()[:40]
    chosen_engine = "gemini" if engine.strip().lower() == "gemini" else "local"

    if color and not re.fullmatch(r"#[0-9a-fA-F]{6}", color):
        raise HTTPException(422, "Makhi color must be a valid hex code like #7A3E26.")

    meta["saved_state"] = {
        "fabric_id": fab_id,
        "embroidery_id": emb_id,
        "makhi_color": color.upper(),
        "makhi_color_name": color_name or ("Plain White" if not color else color.upper()),
    }

    # Plain base look (no fabric, no embroidery, no makhi color) -> instant stored base image!
    if not fab_id and not emb_id and not color:
        url = f"/api/gemini/session/{session_id}/image/base_{view}"
        meta.setdefault("latest_urls", {})[view] = url
        _write_session_meta(session_id, meta)
        return {"ok": True, "cached": True, "engine_used": "local", "api_called": False, "image_url": url, "view": view}

    fab_item = None
    if fab_id:
        fab_item = _find_fabric(fab_id)
        if not fab_item:
            raise HTTPException(404, "Selected fabric no longer exists.")

    emb_item = None
    if emb_id:
        emb_item = _find_embroidery(emb_id)
        if not emb_item:
            raise HTTPException(404, "Selected embroidery design no longer exists.")

    # ------------------------------------------------------------------
    # ZERO-API LOCAL ENGINE (default for Makhi color & Embroidery swaps!)
    # ------------------------------------------------------------------
    if chosen_engine == "local":
        meta = await run_in_threadpool(_ensure_session_zones, session_id, meta)
        zones = meta.get("zones", {}).get(view) or {}

        # Determine base image: either plain dressed base OR cached fabric base (if fabric was selected)
        source_base_path = base_path
        api_called = False
        if fab_item is not None:
            # Check if plain fabric base is already cached on disk; only call Gemini ONCE per fabric!
            fab_base_path = sdir / "renders" / f"fabbase_{fab_id}_{view}.png"
            if not fab_base_path.is_file():
                if not _get_api_key():
                    raise HTTPException(
                        503,
                        "Applying a brand-new Fabric requires a 1-time Gemini API call (then cached forever). "
                        "Embroidery & Makhi changes remain 100% free locally.",
                    )
                def _gen_fabric_base() -> Image.Image:
                    b_im = Image.open(base_path).convert("RGB")
                    f_im = Image.open(FABRICS_DIR / fab_item["filename"]).convert("RGB")
                    prompt = _build_customize_prompt(
                        view=view,
                        embroidery_name=None,
                        makhi_color=None,
                        makhi_color_name=None,
                        fabric_name=fab_item["name"],
                        fabric_category=fab_item["category"],
                        fabric_notes=fab_item.get("notes"),
                    )
                    ar = _closest_aspect_ratio(b_im.width, b_im.height)
                    return _call_gemini_image(prompt, [b_im, f_im], aspect_ratio=ar)

                fab_im = await run_in_threadpool(_gen_fabric_base)
                fab_im.save(fab_base_path, format="PNG")
                api_called = True
            source_base_path = fab_base_path

        strip_p: Optional[Path] = None
        paan_p: Optional[Path] = None
        asset_stamp = "0"
        if emb_item is not None:
            strip_p, paan_p = await run_in_threadpool(_ensure_embroidery_assets, emb_item)
            sm = int(strip_p.stat().st_mtime) if strip_p.is_file() else 0
            pm = int(paan_p.stat().st_mtime) if paan_p.is_file() else 0
            asset_stamp = f"{sm}:{pm}:{emb_item.get('placement', 'both')}"

        zones_hash = hashlib.sha256(json.dumps(zones, sort_keys=True).encode("utf-8")).hexdigest()[:12]
        cache_src = f"LOCAL_V2|{session_id}|{view}|{fab_id}|{emb_id}|{asset_stamp}|{color.upper()}|{zones_hash}"
        render_key = hashlib.sha256(cache_src.encode("utf-8")).hexdigest()[:20]
        render_path = sdir / "renders" / f"{render_key}.png"

        if render_path.is_file() and not force:
            url = f"/api/gemini/session/{session_id}/render/{render_key}"
            meta.setdefault("latest_urls", {})[view] = url
            _write_session_meta(session_id, meta)
            return {
                "ok": True,
                "cached": True,
                "engine_used": "local",
                "api_called": api_called,
                "image_url": url,
                "view": view,
            }

        def _run_local() -> Image.Image:
            src_im = Image.open(source_base_path).convert("RGB")
            return lc.render_local_customization(
                base_img=src_im,
                view=view,
                zones=zones,
                strip_path=strip_p,
                paan_path=paan_p,
                makhi_color=color.upper() if color else None,
                emb_placement=emb_item.get("placement", "both") if emb_item else "both",
            )

        out_im = await run_in_threadpool(_run_local)
        out_im.save(render_path, format="PNG")
        url = f"/api/gemini/session/{session_id}/render/{render_key}"
        meta.setdefault("latest_urls", {})[view] = url
        _write_session_meta(session_id, meta)
        return {
            "ok": True,
            "cached": False,
            "engine_used": "local",
            "api_called": api_called,
            "image_url": url,
            "view": view,
        }

    # ------------------------------------------------------------------
    # OPTIONAL GEMINI AI ENGINE (only when user explicitly clicks AI Polish!)
    # ------------------------------------------------------------------
    model = _get_model()
    size = _get_image_size()
    cache_src = f"AI_V2|{session_id}|{view}|{fab_id}|{emb_id}|{color.upper()}|{model}|{size}"
    render_key = hashlib.sha256(cache_src.encode("utf-8")).hexdigest()[:20]
    render_path = sdir / "renders" / f"{render_key}.png"

    if render_path.is_file() and not force:
        url = f"/api/gemini/session/{session_id}/render/{render_key}"
        meta.setdefault("latest_urls", {})[view] = url
        _write_session_meta(session_id, meta)
        return {"ok": True, "cached": True, "engine_used": "gemini", "api_called": False, "image_url": url, "view": view}

    if not _get_api_key():
        raise HTTPException(503, "Gemini API key not configured.")

    def _run_edit() -> Image.Image:
        base_im = Image.open(base_path).convert("RGB")
        imgs = [base_im]
        if fab_item:
            imgs.append(Image.open(FABRICS_DIR / fab_item["filename"]).convert("RGB"))
        if emb_item:
            imgs.append(Image.open(EMB_DIR / emb_item["filename"]).convert("RGB"))
        prompt = _build_customize_prompt(
            view=view,
            embroidery_name=emb_item["name"] if emb_item else None,
            makhi_color=color.upper() if color else None,
            makhi_color_name=color_name or None,
            fabric_name=fab_item["name"] if fab_item else None,
            fabric_category=fab_item["category"] if fab_item else None,
            fabric_notes=fab_item.get("notes") if fab_item else None,
        )
        ar = _closest_aspect_ratio(base_im.width, base_im.height)
        return _call_gemini_image(prompt, imgs, aspect_ratio=ar, model=model, image_size=size)

    try:
        out_im = await run_in_threadpool(_run_edit)
        out_im.save(render_path, format="PNG")
        url = f"/api/gemini/session/{session_id}/render/{render_key}"
        meta.setdefault("latest_urls", {})[view] = url
        _write_session_meta(session_id, meta)
        return {"ok": True, "cached": False, "engine_used": "gemini", "api_called": True, "image_url": url, "view": view}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            502, f"Gemini customization failed: {type(e).__name__}: {str(e)[:280]}"
        )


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
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Your Bohra Kurta Saya Look</title>
<style>
  body{{margin:0;background:#16241f;color:#f7f4ec;font:16px system-ui,sans-serif;padding:24px 16px;text-align:center}}
  h1{{font-family:Georgia,serif;font-weight:500;margin:0 0 8px;color:#e6c98a}}
  .grid{{display:flex;flex-wrap:wrap;gap:20px;justify-content:center;max-width:960px;margin:20px auto}}
  .card{{background:#20332c;border:1px solid #355046;border-radius:16px;padding:16px;max-width:420px;width:100%}}
  .card h2{{margin:0 0 12px;font-size:18px;color:#f7f4ec}}
  img{{width:100%;border-radius:12px;display:block}}
  .btn{{display:block;margin-top:14px;padding:13px;border-radius:10px;background:#c49a52;color:#16241f;font-weight:700;text-decoration:none}}
</style>
</head>
<body>
  <h1>Your Custom Kurta Saya</h1>
  <p style="color:#b7c7be;margin:0">Tap below to save your virtual try-on photos.</p>
  <div class="grid">{cards_html}</div>
</body>
</html>"""

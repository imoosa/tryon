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
import time
import uuid
from pathlib import Path
from typing import Any, Optional

import qrcode
from dotenv import load_dotenv
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse, Response
from PIL import Image, ImageOps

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
SAMPLES_DIR = STUDIO_DATA / "samples"
SESSIONS_DIR = STUDIO_DATA / "sessions"
EMB_META_FILE = EMB_DIR / "catalog.json"

for _p in (MASTER_DIR, EMB_DIR, SAMPLES_DIR, SESSIONS_DIR):
    _p.mkdir(parents=True, exist_ok=True)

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
# Embroidery catalogue persistence
# ---------------------------------------------------------------------------

def _load_embroideries() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if EMB_META_FILE.exists():
        try:
            items = json.loads(EMB_META_FILE.read_text(encoding="utf-8"))
        except Exception:
            items = []

    # Remove entries whose image file no longer exists
    items = [it for it in items if (EMB_DIR / it["filename"]).is_file()]
    known_files = {it["filename"] for it in items}

    # Auto-register any seeded image files (e.g., classic_brown_floral.jpg)
    changed = False
    for img_path in sorted(EMB_DIR.glob("*")):
        if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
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
                "created_at": int(time.time()),
            }
        )
        changed = True

    if changed or not EMB_META_FILE.exists():
        EMB_META_FILE.write_text(json.dumps(items, indent=2), encoding="utf-8")

    return [
        {
            **it,
            "image_url": f"/api/gemini/embroideries/{it['id']}/image",
        }
        for it in items
    ]


def _save_embroideries(items: list[dict[str, Any]]) -> None:
    clean = [
        {
            "id": it["id"],
            "name": it["name"],
            "filename": it["filename"],
            "created_at": it.get("created_at", int(time.time())),
        }
        for it in items
    ]
    EMB_META_FILE.write_text(json.dumps(clean, indent=2), encoding="utf-8")


def _find_embroidery(emb_id: str) -> Optional[dict[str, Any]]:
    for it in _load_embroideries():
        if it["id"] == emb_id:
            return it
    return None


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
) -> str:
    has_emb = bool(embroidery_name)
    has_makhi = bool(makhi_color)
    color_label = (
        f"{makhi_color_name} ({makhi_color})" if makhi_color_name else (makhi_color or "")
    )

    if view == "front":
        parts = [
            "Image 1 is a full-length FRONT photograph of a customer wearing a plain white traditional Dawoodi Bohra Kurta Saya.",
            "Edit Image 1 ONLY on the designated embroidery and makhi trim zones of the garment. "
            "Keep the customer's face, glasses, topi, beard, hands, body shape, posture, trousers, feet, "
            "the entire room/wall/floor background, lighting, and all white kurta-saya fabric folds 100% IDENTICAL to Image 1.",
        ]
        if has_emb:
            parts.append(
                f"EMBROIDERY (from Image 2 — '{embroidery_name}'): Look closely at the embroidery pattern, motifs, stitch density, "
                "and thread colors in Image 2. Apply that EXACT border/strip embroidery design cleanly onto the standing collar band "
                "of the white saya (wrapping naturally around the left and right collar panels) and as a matching neat embroidered trim "
                "along the outer edges of both sleeve cuffs. If Image 2 has a narrow border strip and a large heart/paan motif, use ONLY "
                "the strip/border embroidery on the front collar and cuffs (do NOT paste the large back paan motif onto the front chest). "
                "Keep the rest of the white kurta and saya fabric completely clean white."
            )
        else:
            parts.append(
                "EMBROIDERY: Keep the standing saya collar plain white with NO embroidery pattern."
            )

        if has_makhi:
            parts.append(
                f"MAKHI COLOR ({color_label}): Apply fine, crisp, authentic hand-stitched makhi (delicate narrow decorative edging / "
                f"piping trim about 3–5 mm wide) in exact color {color_label} neatly running along BOTH vertical front opening edges "
                "of the open-front saya (from the bottom of the collar straight down the front edges to the hem), along the inner kurta "
                "placket/neck opening edge, and edging the sleeve cuffs. Make the thread sheen, tiny stitch texture, and shadows "
                "completely photorealistic against the white fabric."
            )
        else:
            parts.append(
                "MAKHI: Keep the front saya opening edges and placket plain white with no colored makhi trim."
            )

        parts.append(
            "Output one photorealistic full-length front photograph matching Image 1's exact framing, with no text or watermarks."
        )
        return "\n\n".join(parts)

    # Back view customization
    parts = [
        "Image 1 is a full-length BACK photograph of a customer wearing a plain white traditional Dawoodi Bohra Saya.",
        "Edit Image 1 ONLY on the garment embroidery and makhi trim zones. "
        "Keep the customer's head/topi, posture, arms, hands, trousers, feet, the entire room/wall/floor background, "
        "lighting, and all white saya fabric folds 100% IDENTICAL to Image 1.",
    ]
    if has_emb:
        parts.append(
            f"BACK EMBROIDERY (from Image 2 — '{embroidery_name}'): Look closely at the embroidery design in Image 2. "
            "If Image 2 shows a heart-shaped / leaf-shaped (paan) or central ornamental motif, embroider that EXACT motif "
            "centered neatly on the upper back of the white saya (just below the back collar, between the shoulder blades, "
            "appropriately sized ~12–16 cm and conforming naturally to the cloth folds). "
            "Also wrap the matching strip/border embroidery from Image 2 cleanly across the back of the standing collar band "
            "and along the visible edges of both sleeve cuffs. Keep all other white saya fabric completely plain white."
        )
    else:
        parts.append(
            "BACK EMBROIDERY: Keep the back collar and upper back panel completely plain white with NO embroidery."
        )

    if has_makhi:
        parts.append(
            f"MAKHI COLOR ({color_label}): Apply fine, crisp hand-stitched makhi (delicate narrow decorative edging/piping, ~3–5 mm wide) "
            f"in exact color {color_label} neatly along the top/bottom edge of the back standing collar and along the edges of both sleeve cuffs. "
            "Ensure realistic thread texture and natural shadows."
        )
    else:
        parts.append(
            "MAKHI: Keep the back collar edge and cuff edges plain white with no colored makhi trim."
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


@router.get("/api/gemini/embroideries")
def list_embroideries():
    return {"items": _load_embroideries()}


@router.post("/api/gemini/embroideries")
async def upload_embroidery(
    name: str = Form(...),
    image: UploadFile = File(...),
):
    clean_name = name.strip()[:80]
    if not clean_name:
        raise HTTPException(400, "Please enter a name for this embroidery design.")
    im = await _read_uploaded_image(image, max_side=1400)
    emb_id = uuid.uuid4().hex[:12]
    fname = f"{emb_id}.jpg"
    im.save(EMB_DIR / fname, format="JPEG", quality=93)
    items = _load_embroideries()
    entry = {
        "id": emb_id,
        "name": clean_name,
        "filename": fname,
        "created_at": int(time.time()),
    }
    items.append(entry)
    _save_embroideries(items)
    return {
        "ok": True,
        "item": {**entry, "image_url": f"/api/gemini/embroideries/{emb_id}/image"},
    }


@router.delete("/api/gemini/embroideries/{emb_id}")
def delete_embroidery(emb_id: str):
    items = _load_embroideries()
    kept = []
    removed = None
    for it in items:
        if it["id"] == emb_id:
            removed = it
        else:
            kept.append(it)
    if not removed:
        raise HTTPException(404, "Embroidery design not found.")
    p = EMB_DIR / removed["filename"]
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


@router.post("/api/gemini/session/dress")
async def create_dressed_session(
    front_photo: UploadFile = File(...),
    back_photo: Optional[UploadFile] = File(None),
):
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

    front_im = await _read_uploaded_image(front_photo, max_side=1536)
    back_im = await _read_uploaded_image(back_photo, max_side=1536) if back_photo else None

    session_id = uuid.uuid4().hex[:16]
    sdir = SESSIONS_DIR / session_id
    renders_dir = sdir / "renders"
    renders_dir.mkdir(parents=True, exist_ok=True)

    front_im.save(sdir / "original_front.jpg", format="JPEG", quality=93)
    if back_im is not None:
        back_im.save(sdir / "original_back.jpg", format="JPEG", quality=93)

    master_front_im = Image.open(master_front_path).convert("RGB")
    master_back_im = (
        Image.open(master_back_path).convert("RGB")
        if master_back_path.is_file()
        else master_front_im
    )

    def _dress_view(view: str, cust_im: Image.Image, ref_im: Image.Image) -> tuple[Image.Image, dict[str, dict[str, float]]]:
        ar = _closest_aspect_ratio(cust_im.width, cust_im.height)
        prompt = _build_dress_prompt(view, has_back_master=master_back_path.is_file())
        dressed = _call_gemini_image(prompt, [cust_im, ref_im], aspect_ratio=ar)
        anchors = _detect_zoom_anchors(dressed, view)
        return dressed, anchors

    try:
        dressed_front, front_anchors = await run_in_threadpool(
            _dress_view, "front", front_im, master_front_im
        )
        dressed_front.save(sdir / "base_front.png", format="PNG")

        views = ["front"]
        anchors: dict[str, Any] = {"front": front_anchors}
        base_urls = {"front": f"/api/gemini/session/{session_id}/image/base_front"}
        original_urls = {"front": f"/api/gemini/session/{session_id}/image/original_front"}
        latest_urls = {"front": base_urls["front"]}

        if back_im is not None:
            dressed_back, back_anchors = await run_in_threadpool(
                _dress_view, "back", back_im, master_back_im
            )
            dressed_back.save(sdir / "base_back.png", format="PNG")
            views.append("back")
            anchors["back"] = back_anchors
            base_urls["back"] = f"/api/gemini/session/{session_id}/image/base_back"
            original_urls["back"] = f"/api/gemini/session/{session_id}/image/original_back"
            latest_urls["back"] = base_urls["back"]

        meta = {
            "session_id": session_id,
            "created_at": int(time.time()),
            "model": _get_model(),
            "views": views,
            "anchors": anchors,
            "base_urls": base_urls,
            "original_urls": original_urls,
            "latest_urls": latest_urls,
        }
        (sdir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return meta
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            502, f"Gemini virtual try-on failed: {type(e).__name__}: {str(e)[:280]}"
        )


@router.post("/api/gemini/session/{session_id}/customize")
async def customize_session(
    session_id: str,
    view: str = Form("front"),
    embroidery_id: str = Form(""),
    makhi_color: str = Form(""),
    makhi_color_name: str = Form(""),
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

    emb_id = embroidery_id.strip()
    color = makhi_color.strip()
    color_name = makhi_color_name.strip()[:40]

    if color and not re.fullmatch(r"#[0-9a-fA-F]{6}", color):
        raise HTTPException(422, "Makhi color must be a valid hex code like #7A3E26.")

    # Plain base look (no embroidery and no makhi color) -> instant base image!
    if not emb_id and not color:
        url = f"/api/gemini/session/{session_id}/image/base_{view}"
        meta.setdefault("latest_urls", {})[view] = url
        _write_session_meta(session_id, meta)
        return {"ok": True, "cached": True, "image_url": url, "view": view}

    emb_item = None
    if emb_id:
        emb_item = _find_embroidery(emb_id)
        if not emb_item:
            raise HTTPException(404, "Selected embroidery design no longer exists.")

    model = _get_model()
    size = _get_image_size()
    cache_src = f"{session_id}|{view}|{emb_id}|{color.upper()}|{model}|{size}"
    render_key = hashlib.sha256(cache_src.encode("utf-8")).hexdigest()[:20]
    render_path = sdir / "renders" / f"{render_key}.png"

    if render_path.is_file() and not force:
        url = f"/api/gemini/session/{session_id}/render/{render_key}"
        meta.setdefault("latest_urls", {})[view] = url
        _write_session_meta(session_id, meta)
        return {"ok": True, "cached": True, "image_url": url, "view": view}

    if not _get_api_key():
        raise HTTPException(503, "Gemini API key not configured.")

    def _run_edit() -> Image.Image:
        base_im = Image.open(base_path).convert("RGB")
        imgs = [base_im]
        if emb_item:
            imgs.append(Image.open(EMB_DIR / emb_item["filename"]).convert("RGB"))
        prompt = _build_customize_prompt(
            view=view,
            embroidery_name=emb_item["name"] if emb_item else None,
            makhi_color=color.upper() if color else None,
            makhi_color_name=color_name or None,
        )
        ar = _closest_aspect_ratio(base_im.width, base_im.height)
        return _call_gemini_image(prompt, imgs, aspect_ratio=ar, model=model, image_size=size)

    try:
        out_im = await run_in_threadpool(_run_edit)
        out_im.save(render_path, format="PNG")
        url = f"/api/gemini/session/{session_id}/render/{render_key}"
        meta.setdefault("latest_urls", {})[view] = url
        _write_session_meta(session_id, meta)
        return {"ok": True, "cached": False, "image_url": url, "view": view}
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

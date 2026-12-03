"""Render studio variations against one immutable dressed photograph."""
import hashlib
import json
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from local_renderer import fabric_layer, polygon, recolor_design, stamp_path


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        name = tmp.name
        tmp.write(data)
    try:
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def save_json(path, value):
    atomic_write(path, json.dumps(value, sort_keys=True).encode())


def outfit_id(paths):
    digest = hashlib.sha256()
    for path in paths:
        if path.is_file():
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()[:20]


def face_anchor(path):
    with Image.open(path) as photo:
        photo.thumbnail((600, 800))
        gray = np.asarray(photo.convert("L"))
    h, w = gray.shape
    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    if detector.empty():
        return None
    faces = detector.detectMultiScale(gray, 1.1, 4, minSize=(24, 24))
    if not len(faces):
        return None
    x, y, fw, fh = map(int, max(faces, key=lambda f: f[2]*f[3]))
    return [(x+fw/2)/w, (y+fh/2)/h, fw/w, fh/h]


def fit_proposal(layout, target):
    if target is None:
        return layout
    cx, cy, w, h = layout["anchor"]
    tx, ty, tw, th = target
    scale = np.array([tw/w, th/h])
    zones = []
    for zone in layout["zones"]:
        points = (np.asarray(zone["points"]) - [cx,cy]) * scale + [tx,ty]
        zones.append({**zone, "points": np.clip(points,0,1).tolist(),
                      "width": float(np.clip(zone["width"]*scale[0], .0005, .15))})
    return {**layout, "zones": zones}


def validate(layout):
    if not isinstance(layout, dict) or not isinstance(layout.get("zones"), list) or len(layout["zones"]) > 48:
        raise ValueError("Choose up to 48 garment zones.")
    mode = layout.get("mode", "pattern")
    if mode not in ("pattern", "existing"):
        raise ValueError("Choose a Makhi stitch source.")
    zones = []
    for z in layout["zones"]:
        kind = z.get("kind")
        if kind not in ("makhi", "border", "paan", "saya", "kurta"):
            raise ValueError("Unknown garment zone.")
        pts = np.asarray(z["points"], dtype=float)
        minimum = 2 if kind in ("makhi", "border") else 3
        if pts.ndim != 2 or pts.shape[1] != 2 or not minimum <= len(pts) <= 150 or not np.isfinite(pts).all() or np.any((pts < 0) | (pts > 1)):
            raise ValueError("Mark the visible garment edge or area on the photo.")
        if kind == "paan" and len(pts) != 4:
            raise ValueError("Mark the four corners of the back design.")
        width = float(z.get("width", .005))
        if not .0005 <= width <= .15:
            raise ValueError("Invalid trim width.")
        zones.append(dict(kind=kind, points=pts.tolist(), width=width))
    return dict(mode=mode, zones=zones)


def stitch_tile():
    # Alpha and relative thread relief sampled from the supplied blue Makhi reference.
    return Image.open(Path(__file__).parent / "static" / "makhi-stitch.png").convert("RGBA")


def render(base, layout, color, fabric, category, border, motif):
    base = np.array(base.convert("RGB"))
    h, w = base.shape[:2]
    out = base.copy()
    zones = layout["zones"]
    kinds = {z["kind"] for z in zones}
    if color and "makhi" not in kinds:
        raise ValueError("Mark a Makhi path in Edit placement.")
    if (border or motif) and not kinds.intersection({"border", "paan"}):
        raise ValueError("Mark the collar, cuffs or back design in Edit placement.")
    if fabric:
        allowed = {"saya", "kurta"} if category == "saya_kurta" else {category}
        areas = [polygon(z["points"], w, h) for z in zones if z["kind"] in allowed]
        if not areas:
            raise ValueError("Outline the visible fabric area in Edit placement.")
        out = fabric_layer(out, fabric, np.maximum.reduce(areas))
    for z in zones:
        if z["kind"] == "border" and border:
            stamp_path(out, border, z["points"], max(2, z["width"]*w))
        elif z["kind"] == "paan" and motif:
            tex = np.array(motif.convert("RGBA"))
            th, tw = tex.shape[:2]
            dst = np.float32(z["points"]) * [w-1, h-1]
            mat = cv2.getPerspectiveTransform(np.float32([[0,0],[tw-1,0],[tw-1,th-1],[0,th-1]]), dst.astype(np.float32))
            layer = cv2.warpPerspective(tex, mat, (w,h))
            a = layer[:,:,3:4] / 255
            out = (out*(1-a)+layer[:,:,:3]*a).astype(np.uint8)
    if color:
        paths = [z for z in zones if z["kind"] == "makhi"]
        if layout["mode"] == "pattern":
            tile = recolor_design(stitch_tile(), color)
            for z in paths:
                stamp_path(out, tile, z["points"], max(2, z["width"]*w))
        else:
            # Isolate existing darker thread inside the traced corridor using local
            # cloth brightness. The mask and highlight map depend only on the base.
            gray = cv2.cvtColor(base, cv2.COLOR_RGB2GRAY).astype(np.float32)
            alpha = np.zeros((h,w),np.float32)
            for z in paths:
                width = max(1, round(z["width"]*w))
                mask = np.zeros((h,w),np.uint8)
                pts = np.rint(np.array(z["points"])*[w-1,h-1]).astype(np.int32)
                cv2.polylines(mask,[pts],False,255,width,cv2.LINE_AA)
                k = width*2+3
                cloth = cv2.morphologyEx(gray,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))
                alpha = np.maximum(alpha, mask/255 * np.clip((cloth-gray-2)/24,0,1))
            vis = alpha > .2
            if not vis.any():
                raise ValueError("No visible thread found along the marked path. Select the saved stitch pattern or refine the path.")
            rgb = np.array(list(bytes.fromhex(color[1:])))
            shade = np.clip(gray/max(1,np.median(gray[vis])),.55,1.45)
            a = alpha[:,:,None]
            out = np.clip(out*(1-a)+rgb*shade[:,:,None]*a,0,255).astype(np.uint8)
    return Image.fromarray(out)


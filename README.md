# Bohra Style Studio — Kurta Saya Demo

A **working photo-based demonstration** with a Python FastAPI backend. Customers upload a full-body front-facing photo and choose fabrics and embroidery designs from an admin-managed catalogue. The selected fabric texture and embroidery are composited onto an approximate 2D kurta-saya silhouette. It is **not** a trained virtual try-on model, and should not be presented as 98–99% realistic fitting or an accurate tailoring tool.

## Start locally (Windows / macOS / Ubuntu)

```bash
cd bohra_kurta_saya_demo
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open **http://127.0.0.1:8000/** for the customer demo and **http://127.0.0.1:8000/admin** for admin uploads.

Demo admin password: **demo123**. Set a different password before any shared deployment:

- Windows PowerShell: `$env:ADMIN_PASSWORD='your-long-unique-password'; python app.py`
- macOS / Linux: `ADMIN_PASSWORD='your-long-unique-password' python app.py`

## Features

- Customer photo upload (or built-in illustration), selectable **Fabrics**, **Designs**, **Adjust fit** tabs.
- Fabric tiling onto the front garment silhouette, embroidery overlay, embroidery colour selection.
- Approximate face-detection-based body positioning (OpenCV Haar cascade when a face is found), with manual sizing and x/y adjustments.
- Download final PNG preview; uploaded customer photos are processed in memory and not saved by the server.
- Admin can upload real swatch photos and design PNGs; disable/re-enable catalogue items; catalogue persists via SQLite.
- Three built-in embroidery demo assets and five fabric swatches.

## Tips for better results

- Use full-body portrait photos, standing straight with face visible.
- Upload **tileable** close-up fabric swatches, preferably square and evenly lit.
- Upload **transparent PNG embroidery motifs** for accurate shapes. For JPEG/opaque designs on white, the renderer makes an approximate white-background removal.
- You can adjust positioning with the **Adjust fit** tab.
- This illustrative overlay may cover arms/hands; cloth contours, collars and folds do not adapt to real pose. Fabric identification from arbitrary photos is not performed; fabric is selected from the catalogue.
- Only the **front design** is shown in this MVP; a true back view needs a back photo or a full 3D garment model.

## Production work needed

Implement strong user authentication/roles, CSRF/abuse protection, rate limits, catalog validation, configurable object storage, correct customer consent/deletion processes, reverse proxy + HTTPS, pose segmentation/landmark tracking, clothing-agnostic garment modelling, multi-view garments, and a proper AI VTON pipeline. The current admin password header is a minimal local-demo gate, not production authentication. Never expose the demo to the public Internet unchanged.

## Project structure

```
app.py                  FastAPI endpoints and SQLite catalogue
renderer.py             Photo overlay + procedural seed assets
static/index.html       Customer selection UI
static/admin.html       Admin upload UI
static/app.js           Customer preview interactions
static/admin.js         Admin upload/manage interactions
static/style.css        Responsive app styling
static/sample-person.png Sample illustrated person for no-photo demo
requirements.txt        Python dependencies
data/                   Created automatically on first launch
```


## Photo alignment (v0.2)

After uploading a customer photo, the application requires clicking **left shoulder**, **right shoulder**, and **kurta hem midpoint** on the original photo. The renderer no longer guesses garment position from a face detection and therefore does not silently place the tunic over the customer's face. To redo the points, use **Adjust fit → Mark fitting points**. This is still a 2D illustration: it does not perform garment segmentation, true body fitting, sleeves/hand occlusion, fabric drape, or photorealistic try-on.

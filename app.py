"""Bohra Kurta Saya Kiosk (FastAPI). Run: python app.py
Env: TRYON_ENGINE=stub|fashn  FASHN_API_KEY  ADMIN_PASSWORD  PUBLIC_URL (what the phone opens)  SHOP_WHATSAPP (digits)"""
import io, os, re, sqlite3, time, traceback, uuid
from pathlib import Path
from typing import Optional
import qrcode
from fastapi import BackgroundTasks, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except Exception:
    pass
from engines import check_photo, get_engine

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'; ASSETS = DATA / 'assets'; RESULTS = DATA / 'results'; STATIC = ROOT / 'static'
for p in (ASSETS, RESULTS): p.mkdir(parents=True, exist_ok=True)
DB = DATA / 'catalog.sqlite3'
PUBLIC_URL = os.getenv('PUBLIC_URL', 'http://127.0.0.1:8000').rstrip('/')
WHATSAPP = re.sub(r'\D', '', os.getenv('SHOP_WHATSAPP', ''))
MAX_UPLOAD = 12 * 1024 * 1024
JOBS: dict = {}
ENGINE = get_engine()
print('TRY-ON ENGINE:', type(ENGINE).__name__)
app = FastAPI(title='Bohra Kurta Saya Kiosk')
app.mount('/static', StaticFiles(directory=STATIC), name='static')
app.mount('/assets', StaticFiles(directory=ASSETS), name='assets')


@app.exception_handler(Exception)
async def server_error(request, exc):
    traceback.print_exc()
    return JSONResponse({'detail': f'Server error: {type(exc).__name__}: {exc}'[:200]}, status_code=500)


def db():
    con = sqlite3.connect(DB); con.row_factory = sqlite3.Row; return con


with db() as _c:
    _c.execute('''CREATE TABLE IF NOT EXISTS catalog (id TEXT PRIMARY KEY, kind TEXT NOT NULL, name TEXT NOT NULL,
        image TEXT NOT NULL, color TEXT NOT NULL DEFAULT '#FFFFFF', enabled INTEGER NOT NULL DEFAULT 1, created_at INTEGER NOT NULL)''')


def row_out(r):
    return {'id': r['id'], 'name': r['name'], 'kind': r['kind'], 'color': r['color'],
            'image_url': f"/assets/{r['image']}", 'enabled': bool(r['enabled'])}


def check_admin(pw):
    if not pw or pw != os.environ.get('ADMIN_PASSWORD', 'demo123'):
        raise HTTPException(401, 'Incorrect admin password')


async def read_image(up: UploadFile) -> Image.Image:
    raw = await up.read(MAX_UPLOAD + 1)
    if len(raw) > MAX_UPLOAD:
        raise HTTPException(413, 'Image exceeds 12 MB')
    try:
        im = Image.open(io.BytesIO(raw))
        if getattr(im, 'is_animated', False):
            im.seek(0)
        im.load()
        im = ImageOps.exif_transpose(im)
        if im.width * im.height > 25_000_000:
            raise ValueError
        if 'A' in im.getbands() or 'transparency' in im.info:
            rgba = im.convert('RGBA')
            bg = Image.new('RGBA', rgba.size, (255, 255, 255, 255))
            bg.alpha_composite(rgba)
            return bg.convert('RGB')
        return im.convert('RGB')
    except Exception:
        raise HTTPException(400, 'Invalid or unsupported image (supported: JPG, PNG, WebP, AVIF, HEIC, GIF, BMP, TIFF)')


def valid_job(job_id):
    if not re.fullmatch(r'[a-f0-9]{12}', job_id): raise HTTPException(404, 'Not found')
    return job_id


@app.get('/')
def home(): return FileResponse(STATIC / 'gemini_studio.html')


@app.get('/kiosk')
def kiosk(): return FileResponse(STATIC / 'kiosk.html')


@app.get('/admin')
def admin(): return FileResponse(STATIC / 'admin.html')


@app.get('/api/engine')
def engine_name(): return {'engine': os.getenv('TRYON_ENGINE', 'stub')}


@app.get('/api/catalog')
def catalog():
    with db() as c:
        rows = c.execute("SELECT * FROM catalog WHERE enabled=1 AND kind='garment' ORDER BY created_at,id").fetchall()
    return {'garments': [row_out(r) for r in rows]}


@app.get('/api/admin/catalog')
def admin_catalog(x_admin_password: Optional[str] = Header(None)):
    check_admin(x_admin_password)
    with db() as c:
        rows = c.execute("SELECT * FROM catalog WHERE kind='garment' ORDER BY created_at DESC").fetchall()
    return {'items': [row_out(r) for r in rows]}


@app.post('/api/admin/add')
async def admin_add(kind: str = Form('garment'), name: str = Form(...), color: str = Form('#FFFFFF'),
                    image: UploadFile = File(...), x_admin_password: Optional[str] = Header(None)):
    check_admin(x_admin_password)
    name = name.strip()[:70]
    if not name: raise HTTPException(400, 'Name required')
    im = await read_image(image); im.thumbnail((1600, 1600))
    key = uuid.uuid4().hex[:12]; im.save(ASSETS / f'{key}.jpg', quality=93)
    with db() as c:
        c.execute('INSERT INTO catalog VALUES (?,?,?,?,?,?,?)', (key, 'garment', name, f'{key}.jpg', color, 1, int(time.time())))
    return {'ok': True, 'id': key}


@app.post('/api/admin/toggle/{asset_id}')
def toggle(asset_id: str, x_admin_password: Optional[str] = Header(None)):
    check_admin(x_admin_password)
    with db() as c:
        r = c.execute('SELECT enabled FROM catalog WHERE id=?', (asset_id,)).fetchone()
        if not r: raise HTTPException(404, 'Item missing')
        c.execute('UPDATE catalog SET enabled=? WHERE id=?', (1 - int(r[0]), asset_id))
    return {'ok': True}


def run_job(job_id, person, garment_path):
    JOBS[job_id]['status'] = 'processing'
    try:
        out = ENGINE.run(person, Image.open(garment_path).convert('RGB'))
        out.save(RESULTS / f'{job_id}.png')
        JOBS[job_id]['status'] = 'done'
    except Exception as e:
        JOBS[job_id].update(status='error', error=str(e)[:200] or 'Try-on failed')


@app.post('/api/tryon')
async def tryon(bg: BackgroundTasks, photo: UploadFile = File(...), garment_id: str = Form(...)):
    im = await read_image(photo)
    try: check_photo(im)
    except ValueError as e: raise HTTPException(422, str(e))
    with db() as c:
        g = c.execute("SELECT * FROM catalog WHERE id=? AND kind='garment' AND enabled=1", (garment_id,)).fetchone()
    if not g: raise HTTPException(404, 'Garment not found')
    job_id = uuid.uuid4().hex[:12]
    JOBS[job_id] = {'status': 'queued'}
    bg.add_task(run_job, job_id, im, ASSETS / g['image'])
    return {'job_id': job_id}


@app.get('/api/job/{job_id}')
def job(job_id: str):
    valid_job(job_id)
    if job_id in JOBS: return JOBS[job_id]
    if (RESULTS / f'{job_id}.png').exists(): return {'status': 'done'}
    raise HTTPException(404, 'Unknown job')


@app.get('/api/result/{job_id}.png')
def result(job_id: str):
    valid_job(job_id); f = RESULTS / f'{job_id}.png'
    if not f.exists(): raise HTTPException(404, 'Not ready')
    return FileResponse(f, media_type='image/png')


@app.get('/api/qr/{job_id}.png')
def qr(job_id: str):
    valid_job(job_id); b = io.BytesIO()
    qrcode.make(f'{PUBLIC_URL}/r/{job_id}', box_size=10, border=2).save(b, 'PNG')
    return Response(b.getvalue(), media_type='image/png')


@app.get('/r/{job_id}', response_class=HTMLResponse)
def phone_page(job_id: str):
    valid_job(job_id)
    if not (RESULTS / f'{job_id}.png').exists(): raise HTTPException(404, 'Result not found')
    wa = (f'<a class="b w" href="https://wa.me/{WHATSAPP}?text=I%20want%20to%20order%20this%20kurta%20saya%20({PUBLIC_URL}/r/{job_id})">Order on WhatsApp</a>' if WHATSAPP else '')
    return f'''<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Your kurta saya look</title>
<style>body{{margin:0;background:#23312b;color:#f8f7f3;font:16px system-ui,sans-serif;text-align:center}}img{{width:100%;max-width:520px;display:block;margin:0 auto}}
.b{{display:block;margin:14px auto;max-width:340px;padding:15px;border-radius:10px;background:#f8f7f3;color:#23312b;font-weight:700;text-decoration:none}}.w{{background:#2f9e5b;color:#fff}}</style>
<img src="/api/result/{job_id}.png" alt="Your look"><a class="b" href="/api/result/{job_id}.png" download="my-kurta-saya.png">Download image</a>{wa}'''


from local_routes import router as local_router
from gemini_studio import router as gemini_router
app.include_router(local_router)
app.include_router(gemini_router)

if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host='0.0.0.0', port=int(os.getenv('PORT', '8000')))

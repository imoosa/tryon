import io,json,re,os,uuid
from pathlib import Path
from fastapi import APIRouter,File,Form,UploadFile,HTTPException,Header
from fastapi.responses import FileResponse,Response
from fastapi.concurrency import run_in_threadpool
from PIL import Image,ImageOps,ImageDraw
from local_renderer import auto_render
from fabric_extract import extract_fabric
router=APIRouter(); ROOT=Path(__file__).resolve().parent; CATALOG=ROOT/'data'/'auto_catalog'; CATALOG.mkdir(parents=True,exist_ok=True)
KINDS={'fabric','makhi','embroidery'}
async def read(up):
    raw=await up.read(12*1024*1024+1)
    if len(raw)>12*1024*1024:raise HTTPException(413,'Image too large')
    try:
        im=Image.open(io.BytesIO(raw))
        if im.width*im.height>25_000_000:raise ValueError()
        return ImageOps.exif_transpose(im).convert('RGBA')
    except Exception:raise HTTPException(400,'Invalid image')
def items():
    out=[]
    for p in sorted(CATALOG.glob('*.json')):
        try:
            d=json.loads(p.read_text()); out.append(d)
        except (ValueError,OSError):continue
    return out
@router.get('/local-tryon')
def page():return FileResponse(ROOT/'static'/'local_tryon.html')
@router.get('/local-catalog-admin')
def admin():return FileResponse(ROOT/'static'/'local_catalog_admin.html')
@router.get('/api/local/catalog')
def catalog():return items()
@router.get('/api/local/asset/{key}')
def asset(key:str):
    if not re.fullmatch('[a-f0-9]{32}',key):raise HTTPException(404)
    p=CATALOG/(key+'.png')
    if not p.exists():raise HTTPException(404)
    return FileResponse(p)
@router.post('/api/local/catalog')
async def add(kind:str=Form(...),name:str=Form(...),image:UploadFile=File(...),fabric_source:str=Form('product'),x_admin_password:str=Header('')):
    if not os.getenv('ADMIN_PASSWORD') or x_admin_password!=os.getenv('ADMIN_PASSWORD'):raise HTTPException(401,'Set ADMIN_PASSWORD before starting the server and enter it here.')
    if kind not in KINDS or not name.strip():raise HTTPException(422,'Invalid catalogue item')
    im=await read(image); im.thumbnail((1200,1200)); key=uuid.uuid4().hex
    if kind=='fabric':
        if fabric_source not in ('product','swatch'): raise HTTPException(422,'Invalid fabric source')
        if fabric_source=='product':
            try: im=await run_in_threadpool(extract_fabric,im)
            except ValueError as e: raise HTTPException(422,str(e))
    im.save(CATALOG/(key+'.png'))
    d={'id':key,'kind':kind,'name':name.strip()[:80],'url':'/api/local/asset/'+key,'fabric_source':fabric_source if kind=='fabric' else None}; (CATALOG/(key+'.json')).write_text(json.dumps(d)); return d
@router.post('/api/local/render')
async def preview(photo:UploadFile=File(...),spec:str=Form(...)):
    try:
        cfg=json.loads(spec); assets={}; lookup={x['id']:x for x in items()}
        for k in ('saya','kurta','makhi','embroidery'):
            color=cfg.get(k+'_color') if k in ('makhi','embroidery') else None
            if k in ('saya','kurta'): cfg.pop(k+'_color',None)
            if color and not re.fullmatch(r'#[0-9a-fA-F]{6}',color):raise ValueError('Invalid color')
            key=cfg.get(k)
            if key:
                if key not in lookup or lookup[key]['kind']!=('fabric' if k in ('saya','kurta') else k):raise ValueError('Invalid catalogue selection')
                with Image.open(CATALOG/(key+'.png')) as im:assets[k]=im.convert('RGBA')
                if k in ('saya','kurta') and not lookup[key].get('fabric_source'):
                    assets[k]=extract_fabric(assets[k])
        image=await read(photo); out,engine=await run_in_threadpool(auto_render,image,cfg,assets)
        b=io.BytesIO();out.save(b,'PNG');return Response(b.getvalue(),media_type='image/png',headers={'X-Vision-Engine':engine})
    except (ValueError,TypeError,KeyError,AttributeError,RuntimeError) as e:raise HTTPException(422,str(e))

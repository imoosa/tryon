"""Local-only prototype. Mount the router on the existing FastAPI app."""
import os, io, json, uuid, base64, re, sqlite3, hashlib
from pathlib import Path
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, Request
from fastapi.responses import FileResponse, Response
from PIL import Image, ImageOps
from dotenv import load_dotenv
from fastapi.concurrency import run_in_threadpool
ROOT=Path(__file__).resolve().parent
load_dotenv(ROOT/'.env')
router=APIRouter()
STORE=ROOT/'data'/'openai_studio'; STORE.mkdir(parents=True,exist_ok=True)
DB=STORE/'sessions.sqlite3'
with sqlite3.connect(DB) as c:
    c.execute('CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, status TEXT, usage TEXT)')
PROMPT='''Edit the FIRST photograph only. Dress this customer in a traditional Bohra Kurta Saya matching the construction of the SECOND reference photograph. Preserve face, beard, spectacles, cap, body proportions, hands, pose and background. Full length head to feet. Plain white inner kurta with standing collar and buttons, separate long open-front white saya with shaped collar, long sleeves, plain white trousers. Preserve natural fabric folds. The Saya collar must be plain white with a clearly visible seam for later decoration. No embroidery, no decorative trim anywhere, no logos, no text. Do not transfer the reference person's identity or background.'''

def local_only(request:Request):
    if request.client is None or request.client.host not in ('127.0.0.1','::1','testclient'):
        raise HTTPException(403,'Prototype is restricted to localhost.')

async def image_bytes(up):
    raw=await up.read(12*1024*1024+1)
    if len(raw)>12*1024*1024: raise HTTPException(413,'Image too large')
    try:
        im=Image.open(io.BytesIO(raw))
        if im.width*im.height>25_000_000: raise ValueError()
        im=ImageOps.exif_transpose(im).convert('RGB'); im.thumbnail((1536,1536)); b=io.BytesIO(); im.save(b,'PNG'); return b.getvalue()
    except Exception: raise HTTPException(422,'Invalid photograph')

def generate(a,b,model,quality):
    from openai import OpenAI
    client=OpenAI(api_key=os.environ['OPENAI_API_KEY'],max_retries=0,timeout=240)
    res=client.images.edit(model=model,image=[('customer.png',a,'image/png'),('style.png',b,'image/png')],prompt=PROMPT,size='1024x1536',quality=quality,n=1)
    usage=res.usage.model_dump() if getattr(res,'usage',None) else {}
    return base64.b64decode(res.data[0].b64_json),usage

@router.get('/openai-studio')
def page(request:Request):
    local_only(request); return FileResponse(ROOT/'static'/'openai_studio.html')

@router.post('/api/studio/generate')
async def base(request:Request,photo:UploadFile=File(...),style:UploadFile=File(...),session_id:str=Form(...),consent:str=Form(...)):
    local_only(request)
    if consent!='yes':raise HTTPException(422,'Customer consent is required.')
    if not re.fullmatch('[a-f0-9]{32}',session_id):raise HTTPException(422,'Invalid session')
    if not os.getenv('OPENAI_API_KEY'):raise HTTPException(503,'Set OPENAI_API_KEY in .env and restart.')
    a,b=await image_bytes(photo),await image_bytes(style)
    model=os.getenv('OPENAI_IMAGE_MODEL','gpt-image-2.6-sunburst'); quality=os.getenv('OPENAI_IMAGE_QUALITY','medium')
    key=hashlib.sha256(a+b+model.encode()+quality.encode()+PROMPT.encode()).hexdigest()
    with sqlite3.connect(DB) as c:
        c.execute('BEGIN IMMEDIATE')
        row=c.execute('SELECT status,usage FROM sessions WHERE id=?',(key,)).fetchone()
        if row:
            if row[0]=='done' and (STORE/(key+'.png')).exists():return {'id':key,'cached':True,'usage':json.loads(row[1] or '{}')}
            raise HTTPException(409,'A generation was already attempted for these inputs. Check API usage before clearing the session record; no automatic paid retry.')
        # Conservative total request cap for initial testing, including failed attempts.
        if c.execute('SELECT count(*) FROM sessions').fetchone()[0]>=int(os.getenv('STUDIO_MAX_REQUESTS','5')):raise HTTPException(429,'Local test generation limit reached.')
        c.execute('INSERT INTO sessions VALUES (?,?,?)',(key,'pending','{}'))
    try:
        data,usage=await run_in_threadpool(generate,a,b,model,quality)
        im=Image.open(io.BytesIO(data)).convert('RGB'); im.save(STORE/(key+'.png'))
        with sqlite3.connect(DB) as c:c.execute('UPDATE sessions SET status=?,usage=? WHERE id=?',('done',json.dumps(usage),key))
        return {'id':key,'cached':False,'usage':usage}
    except Exception as e:
        with sqlite3.connect(DB) as c:c.execute('UPDATE sessions SET status=? WHERE id=?',('failed',key))
        # Avoid leaking credentials or upstream request content.
        raise HTTPException(502,'Image generation failed: '+type(e).__name__+' (HTTP '+str(getattr(e,'status_code','unknown'))+'). Check billing, model access and usage before retrying.')

def get_base(key):
    if not re.fullmatch('[a-f0-9]{64}',key) or not (STORE/(key+'.png')).is_file():raise HTTPException(404,'Base image missing')
    return STORE/(key+'.png')

@router.get('/api/studio/base/{key}')
def get_image(key:str,request:Request):
    local_only(request);return FileResponse(get_base(key),headers={'Cache-Control':'no-store'})

@router.post('/api/studio/customize/{key}')
async def customize(key:str,request:Request,spec:str=Form(...)):
    local_only(request)
    from local_routes import items, CATALOG
    from local_renderer import fabric_layer, recolor_design, stamp_path
    from auto_vision import detect
    from fabric_extract import extract_fabric
    import numpy as np
    import cv2
    path=get_base(key)
    def work():
        cfg=json.loads(spec); lookup={x['id']:x for x in items()}; assets={}
        for k in ('saya','kurta','makhi','embroidery'):
            selected=cfg.get(k)
            if not selected:continue
            item=lookup.get(selected)
            if not item or item['kind']!=('fabric' if k in ('saya','kurta') else k):raise ValueError('Invalid catalogue selection')
            with Image.open(CATALOG/(selected+'.png')) as im:assets[k]=im.convert('RGBA')
            if k in ('saya','kurta') and not item.get('fabric_source'):assets[k]=extract_fabric(assets[k])
        for k in ('makhi','embroidery'):
            if cfg.get(k+'_color') and not re.fullmatch('#[0-9a-fA-F]{6}',cfg[k+'_color']):raise ValueError('Invalid thread colour')
        im=Image.open(path).convert('RGB'); im.thumbnail((1200,1200)); base=np.array(im); out=base.copy()
        if not assets:return im
        # Store the geometry once; subsequent edits never invoke paid API or repeat SAM inference.
        geo=STORE/(key+'.npz')
        if geo.exists():
            with np.load(geo,allow_pickle=False) as z: masks={k:z[k] for k in ('saya','kurta')}; paths=json.loads(str(z['paths']))
        else:
            found=detect(im); masks={k:found[k] for k in ('saya','kurta')}; paths=found['paths'][:2] # collar only, never cuffs or long edges
            tmp=STORE/(key+'.'+uuid.uuid4().hex+'.npz'); np.savez_compressed(tmp,**masks,paths=json.dumps(paths)); os.replace(tmp,geo)
        for k in ('saya','kurta'):
            if k in assets:out=fabric_layer(out,assets[k],masks[k])
        before=out.copy(); h,w=out.shape[:2]
        if 'embroidery' in assets:
            # Collar embroidery is a repeating strip, not a chest/back sticker.
            tex=recolor_design(assets['embroidery'],cfg.get('embroidery_color'))
            for p in paths:stamp_path(out,tex,p,max(4,round(w*.012)))
        if 'makhi' in assets:
            tex=recolor_design(assets['makhi'],cfg.get('makhi_color'))
            for p in paths:stamp_path(out,tex,p,max(2,round(w*.004)))
        out[masks['saya']==0]=before[masks['saya']==0]
        return Image.fromarray(out)
    try:
        out=await run_in_threadpool(work); buf=io.BytesIO();out.save(buf,'PNG');return Response(buf.getvalue(),media_type='image/png',headers={'Cache-Control':'no-store'})
    except (ValueError,RuntimeError,KeyError,TypeError) as e:raise HTTPException(422,str(e)[:300])

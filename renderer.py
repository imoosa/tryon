"""Photo-based 2D garment compositor: illustrative only, not physical garment simulation."""
import math
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter, ImageOps

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None

R = Image.Resampling.LANCZOS


def hex_rgb(color):
    return tuple(int(color[i:i+2],16) for i in (1,3,5))


def make_swatch(path, kind, name, color):
    size = 320
    im = Image.new('RGBA',(size,size),(*hex_rgb(color),255))
    d = ImageDraw.Draw(im)
    if kind == 'fabric':
        for y in range(0, size, 12):
            for x in range(0, size, 12):
                d.line([(x,y),(x+6,y+6)], fill=(255,255,255,45), width=1)
                if (x+y)//12 % 3 == 0: d.point((x+3,y+3),fill=(100,90,80,35))
    else:
        im = Image.new('RGBA',(size,size),(0,0,0,0)); d=ImageDraw.Draw(im)
        c = (*hex_rgb(color),255)
        if 'Placket' in name:
            for y in range(22,280,16):
                d.ellipse((147,y,173,y+14),outline=c,width=3)
            d.line([(160,20),(160,290)],fill=c,width=3)
        else:
            # embroidered heart outline and geometric stitches
            pathpoints=[]
            for i in range(181):
                t = (i/180)*2*math.pi
                x = 160 + 7.2*(16*math.sin(t)**3)
                y = 145 - 7.2*(13*math.cos(t)-5*math.cos(2*t)-2*math.cos(3*t)-math.cos(4*t))
                pathpoints.append((x,y))
            d.line(pathpoints+[pathpoints[0]], fill=c,width=7,joint='curve')
            for y in range(75,225,18):
                for x in range(80,245,18):
                    if im.getpixel((x,y))[3]==0:
                        # fine repeat dots inside approximate heart area
                        if abs(x-160) < (y-50)*.65 and y<212:
                            d.ellipse((x,y,x+3,y+3),fill=c)
    im.save(path)


def face_bbox(photo):
    if cv2 is None:
        return None
    try:
        import numpy as np
        rgb = np.asarray(photo.convert('RGB'))
        arr = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
        cascade = cv2.CascadeClassifier(cv2.data.haarcascades+'haarcascade_frontalface_default.xml')
        faces = cascade.detectMultiScale(arr,scaleFactor=1.1,minNeighbors=4,minSize=(32,32))
        if len(faces):
            x,y,w,h = max(faces,key=lambda v:v[2]*v[3]); return (int(x),int(y),int(w),int(h))
    except Exception:
        pass
    return None


def render_preview(photo, fabric_path, design_path, fabric_color, design_color, scale, dx, dy, emb_color, anchors=""):
    # Work in original image's portrait framing. User-controlled adjustments are intentional.
    max_side=1100
    ratio=min(1.0, max_side/max(photo.size))
    photo=photo.resize((int(photo.width*ratio),int(photo.height*ratio)),R).convert('RGBA')
    W,H=photo.size
    # An arbitrary customer image cannot safely be fitted from a face box alone.
    # Require three user-verified points: left shoulder, right shoulder and hem midpoint.
    try:
        user_points = json.loads(anchors)
        if len(user_points) != 3:
            raise ValueError()
        ((lx,ly),(rx,ry),(hx,hy)) = [(float(q[0])*W,float(q[1])*H) for q in user_points]
        if not all(0 <= x <= W and 0 <= y <= H for x,y in ((lx,ly),(rx,ry),(hx,hy))):
            raise ValueError()
    except (ValueError, TypeError, KeyError, IndexError, json.JSONDecodeError):
        raise ValueError('Mark the LEFT shoulder, RIGHT shoulder and kurta HEM on the uploaded photo before generating a preview.')
    if lx > rx:
        lx,rx=rx,lx; ly,ry=ry,ly
    sh_width=rx-lx
    shoulder_y=(ly+ry)/2
    if sh_width < W*.07 or sh_width > W*.85 or hy < shoulder_y + H*.19:
        raise ValueError('The three fit points are not valid. Mark both shoulders and then the lower kurta hem.')
    cx=(lx+rx)/2 + dx*W/900
    shoulder_y+=dy*H/1300
    sh_width*=scale
    garment_h=(hy - (ly+ry)/2)*scale
    # Neckline is below the face, with a central cutout for the natural neck.
    neck_y=shoulder_y - sh_width*.13
    neck_half=sh_width*.115
    shoulder_half=sh_width*.5
    garment_h=max(H*.18,garment_h)
    hem_y=shoulder_y+garment_h
    sleeve_length=min(garment_h*.56,sh_width*.95)
    cuff_y=shoulder_y+sleeve_length
    lower_half=sh_width*.51
    # Tapered tunic with sleeves. The collar and body connect along shoulders.
    pts=[(cx-neck_half,neck_y), (cx-shoulder_half,shoulder_y),
         (cx-shoulder_half*1.55,cuff_y), (cx-shoulder_half*.94,cuff_y+sh_width*.035),
         (cx-shoulder_half*.87,shoulder_y+garment_h*.36), (cx-lower_half,hem_y),
         (cx+lower_half,hem_y), (cx+shoulder_half*.87,shoulder_y+garment_h*.36),
         (cx+shoulder_half*.94,cuff_y+sh_width*.035), (cx+shoulder_half*1.55,cuff_y),
         (cx+shoulder_half,shoulder_y), (cx+neck_half,neck_y)]
    mask=Image.new('L',(W,H),0); d=ImageDraw.Draw(mask)
    d.polygon(pts,fill=255)
    # Do not paint over the head or upper neck. A calibration mistake may still
    # affect body alignment; this is an illustrative overlay, not an AI fit.
    d.ellipse((cx-neck_half*1.12,neck_y-sh_width*.13,cx+neck_half*1.12,neck_y+sh_width*.09),fill=0)
    face=face_bbox(photo)
    if face:
        fx,fy,fw,fh=face
        # Only preserve face-like detections near the shoulder line.
        if fy+fh < shoulder_y+sh_width*.3 and fx+fw > cx-sh_width*.62 and fx < cx+sh_width*.62:
            d.ellipse((fx-fw*.12,fy-fh*.1,fx+fw*1.12,fy+fh*1.2),fill=0)
    # Fabric texture sampled from admin uploaded asset; tint with its catalogue colour.
    textile=Image.open(fabric_path).convert('RGB')
    base=hex_rgb(fabric_color)
    # normalize source image to preserve texture even for pale fabric swatches
    tile=ImageOps.fit(textile,(220,220),method=R)
    full=Image.new('RGB',(W,H),base)
    for ty in range(0,H,220):
        for tx in range(0,W,220):
            full.paste(tile,(tx,ty))
    # Light cloth shading, not real physically based cloth rendering.
    import numpy as np
    pix=np.array(full).astype(np.float32)
    xs=np.linspace(0,1,W, dtype=np.float32)
    shade=(.97+0.045*np.cos(xs*12*math.pi))[None,:,None]
    pix=np.uint8(np.clip(pix*shade,0,255))
    full=Image.fromarray(pix,'RGB').convert('RGBA')
    # A delicate soft border shadow provides separation from the background.
    shadow=Image.new('RGBA',(W,H),(28,22,18,0))
    sh=mask.filter(ImageFilter.GaussianBlur(max(2,int(W*.009))))
    sh=sh.point(lambda x:int(x*.24))
    shadow.putalpha(sh)
    back=Image.alpha_composite(photo,shadow)
    back.paste(full,(0,0),mask)
    detail=Image.new('RGBA',(W,H),(0,0,0,0)); dd=ImageDraw.Draw(detail)
    stroke=(168,157,143,135)
    dd.line([(cx-neck_half,neck_y),(cx,neck_y+shoulder_half*.22),(cx+neck_half,neck_y)],fill=stroke,width=max(1,int(W*.003)))
    dd.line([(cx,neck_y+shoulder_half*.22),(cx,neck_y+garment_h*.43)],fill=(135,121,113,155),width=max(2,int(W*.003)))
    for k in range(3):
        by=neck_y+garment_h*(.12+.095*k)
        rr=max(2,int(W*.003))
        dd.ellipse((cx-rr,by-rr,cx+rr,by+rr),fill=(178,163,146,220))
    dd.line([(cx-lower_half,hem_y),(cx+lower_half,hem_y)],fill=stroke,width=2)
    dd.line([(cx-shoulder_half*1.55,cuff_y),(cx-shoulder_half*.94,cuff_y+sh_width*.035)],fill=stroke,width=max(2,int(W*.006)))
    dd.line([(cx+shoulder_half*1.55,cuff_y),(cx+shoulder_half*.94,cuff_y+sh_width*.035)],fill=stroke,width=max(2,int(W*.006)))
    # Place admin supplied design as an independent sticker near upper chest.
    motif=Image.open(design_path).convert('RGBA')
    if emb_color!='original':
        recolor=Image.new('RGBA',motif.size,(*hex_rgb(emb_color),0))
        recolor.putalpha(motif.getchannel('A'))
        motif=recolor
    elif motif.getchannel('A').getextrema()==(255,255):
        # White background in JPEG: fade near-white pixels; leave dark embroidery.
        a=motif.convert('RGB')
        import numpy as np
        rgb=np.array(a)
        lum=rgb.min(axis=2)
        alpha=np.uint8(np.clip((245-lum)*4,0,255))
        motif.putalpha(Image.fromarray(alpha,'L'))
    motif_dim=max(35,int(shoulder_half*.95))
    motif.thumbnail((motif_dim,motif_dim),R)
    px=int(cx-motif.width/2); py=int(neck_y+garment_h*.19)
    detail.alpha_composite(motif,(max(0,min(W-motif.width,px)),max(0,min(H-motif.height,py))))
    # Constrain detail pixels to the garment geometry.
    detail_alpha=detail.getchannel('A')
    from PIL import ImageChops
    detail.putalpha(ImageChops.multiply(detail_alpha,mask))
    return Image.alpha_composite(back,detail).convert('RGB')

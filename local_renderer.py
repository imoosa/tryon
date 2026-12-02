"""Local, deterministic 2D garment editing. No remote calls or model downloads."""
import cv2
import numpy as np
from PIL import Image


def _points(points, w, h, minimum=3):
    a=np.asarray(points,dtype=float)
    if a.ndim!=2 or a.shape[1]!=2 or not minimum<=len(a)<=150 or not np.isfinite(a).all() or (a<0).any() or (a>1).any():
        raise ValueError('Invalid normalized points')
    return np.rint(a*[w-1,h-1]).astype(np.int32)


def polygon(points,w,h):
    m=np.zeros((h,w),np.uint8)
    cv2.fillPoly(m,[_points(points,w,h)],255)
    return m


def suggest(image):
    """Face-anchored rough proposals, NOT semantic segmentation. User must correct."""
    a=np.asarray(image.convert('RGB')); h,w=a.shape[:2]
    cascade=cv2.CascadeClassifier(cv2.data.haarcascades+'haarcascade_frontalface_default.xml')
    faces=cascade.detectMultiScale(cv2.cvtColor(a,cv2.COLOR_RGB2GRAY),1.1,4,minSize=(35,35))
    if len(faces)==0: return None
    x,y,fw,fh=map(float,max(faces,key=lambda f:f[2]*f[3])); cx=x+fw/2
    # Loose robe proportions; deliberately require confirmation.
    def p(dx,dy): return [float(np.clip((cx+dx*fw)/w,0,1)),float(np.clip((y+dy*fh)/h,0,1))]
    return {'saya':[p(*q) for q in [(-.65,1.5),(-1.45,1.8),(-2.0,4.6),(-1.4,4.7),(-1.15,3.2),(-1.3,7.8),(1.3,7.8),(1.15,3.2),(1.4,4.7),(2,4.6),(1.45,1.8),(.65,1.5)]], 'kurta':[p(*q) for q in [(-.38,1.65),(.38,1.65),(.23,3.1),(.35,7.7),(-.35,7.7),(-.23,3.1)]]}


def fabric_layer(base, texture, mask, color=None):
    h,w=base.shape[:2]
    if texture is None: return base.copy()
    tile=texture.convert('RGB'); tw,th=tile.size
    scale=160/max(tw,th); tile=tile.resize((max(1,round(tw*scale)),max(1,round(th*scale))),Image.Resampling.LANCZOS)
    t=np.asarray(tile,dtype=np.float32)/255; th,tw=t.shape[:2]
    t=np.tile(t,(int(np.ceil(h/th)),int(np.ceil(w/tw)),1))[:h,:w]
    gray=cv2.cvtColor(base,cv2.COLOR_RGB2GRAY).astype(np.float32)/255
    ref=np.median(gray[mask>0]) if np.any(mask) else 1
    shading=np.clip(gray/max(ref,.08),.25,1.6)
    target=np.clip((t*shading[...,None] + .12*np.maximum(shading[...,None]-1,0))*255,0,255)
    alpha=cv2.GaussianBlur(mask,(5,5),0).astype(np.float32)[...,None]/255
    alpha*= (mask>0)[...,None]
    return np.uint8(np.clip(base*(1-alpha)+target*alpha,0,255))


def stamp_path(canvas, texture, pts, width):
    h,w=canvas.shape[:2]; p=_points(pts,w,h,2).astype(float)
    d=np.linalg.norm(np.diff(p,axis=0),axis=1); cum=np.r_[0,np.cumsum(d)]
    if cum[-1]<2:return
    # Warp a repeating RGBA strip onto each line segment; joins overlap slightly.
    tex=np.asarray(texture.convert('RGBA')); th,tw=tex.shape[:2]; repeat=max(2,round(width*tw/max(th,1)))
    for i,length in enumerate(d):
        if length<1:continue
        v=(p[i+1]-p[i])/length; n=np.array([-v[1],v[0]])*width/2
        ll=max(2,int(np.ceil(length))); hh=max(2,int(width))
        xs=((np.arange(ll)+cum[i])%repeat*tw/repeat).astype(int).clip(0,tw-1)
        ys=np.linspace(0,th-1,hh).astype(int)
        tile=tex[ys[:,None],xs[None,:]]
        src=np.float32([[0,0],[ll-1,0],[0,hh-1]])
        dst=np.float32([p[i]-n,p[i+1]-n,p[i]+n]); mat=cv2.getAffineTransform(src,dst)
        x0=max(0,int(np.floor(min(p[i,0],p[i+1,0])-width-2))); x1=min(w,int(np.ceil(max(p[i,0],p[i+1,0])+width+2)))
        y0=max(0,int(np.floor(min(p[i,1],p[i+1,1])-width-2))); y1=min(h,int(np.ceil(max(p[i,1],p[i+1,1])+width+2)))
        if x1<=x0 or y1<=y0:continue
        mat[:,2]-=[x0,y0]; patch=cv2.warpAffine(tile,mat,(x1-x0,y1-y0)); a=patch[:,:,3:4]/255.; roi=canvas[y0:y1,x0:x1]; roi[:]=np.uint8(roi*(1-a)+patch[:,:,:3]*a)


def render(photo, spec, assets):
    photo=photo.convert('RGB'); photo.thumbnail((1600,1600)); base=np.array(photo); h,w=base.shape[:2]; out=base.copy()
    masks={k:polygon(spec[k],w,h) for k in ('saya','kurta') if spec.get(k)}
    if 'saya' in masks and 'kurta' in masks: masks['saya'][masks['kurta']>0]=0
    for k,m in masks.items():
        if assets.get(k) is not None or spec.get(k+'_color'):
            out=fabric_layer(out,assets.get(k),m,spec.get(k+'_color'))
    if assets.get('makhi') is not None:
        for path in spec.get('paths',[])[:12]: stamp_path(out,assets['makhi'],path,max(2,min(40,float(spec.get('trim_width',8)))))
    if assets.get('embroidery') is not None and spec.get('embroidery_box'):
        p=_points(spec['embroidery_box'],w,h,2)
        if len(p)!=2:raise ValueError('Embroidery requires two corners')
        x0,y0=np.min(p,axis=0); x1,y1=np.max(p,axis=0)
        if x1>x0 and y1>y0:
            e=np.asarray(assets['embroidery'].convert('RGBA').resize((x1-x0,y1-y0),Image.Resampling.LANCZOS)); a=e[:,:,3:4]/255.; roi=out[y0:y1,x0:x1]; roi[:]=np.uint8(roi*(1-a)+e[:,:,:3]*a)
    return Image.fromarray(out)


def recolor_design(image, color):
    """Preserve transparent pattern and thread relief while changing thread hue."""
    rgba=np.array(image.convert('RGBA'))
    if not color: return Image.fromarray(rgba)
    rgb=np.array([int(color[i:i+2],16) for i in (1,3,5)],np.float32)
    light=cv2.cvtColor(rgba[:,:,:3],cv2.COLOR_RGB2GRAY).astype(np.float32)/255
    visible=rgba[:,:,3]>32
    ref=max(float(np.median(light[visible])) if visible.any() else 1,.08)
    shade=np.clip(light/ref,.45,1.5)
    rgba[:,:,:3]=np.clip(rgb*shade[:,:,None]+18*np.maximum(shade[:,:,None]-1,0),0,255).astype(np.uint8)
    return Image.fromarray(rgba)


def auto_render(photo, spec, assets):
    from auto_vision import detect
    photo=photo.convert('RGB'); photo.thumbnail((1200,1200)); base=np.array(photo); out=base.copy(); h,w=base.shape[:2]
    found=detect(photo); garment=cv2.bitwise_or(found['saya'],found['kurta'])
    for k in ('saya','kurta'):
        if assets.get(k) is not None:
            out=fabric_layer(out,assets[k],found[k])
    before=out.copy()
    if assets.get('makhi') is not None:
        design=recolor_design(assets['makhi'],spec.get('makhi_color'))
        for path in found['paths']: stamp_path(out,design,path,max(2,min(20,int(spec.get('trim_width',5)))))
    if assets.get('embroidery') is not None:
        (x0,y0),(x1,y1)=found['embroidery']; e=recolor_design(assets['embroidery'],spec.get('embroidery_color')); e.thumbnail((max(1,x1-x0),max(1,y1-y0)))
        a=np.asarray(e); roi=out[y0:y0+e.height,x0:x0+e.width]; alpha=a[:,:,3:4]/255.; roi[:]=np.uint8(roi*(1-alpha)+a[:,:,:3]*alpha)
    out[garment==0]=before[garment==0]
    return Image.fromarray(out),found['engine']

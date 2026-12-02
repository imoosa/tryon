"""Local automatic segmentation for frontal, pale Kurta Saya photographs.
Optional SAM inference uses locally cached/downloaded weights; no inference API.
"""
import os
from functools import lru_cache
import cv2
import numpy as np
from PIL import Image

@lru_cache(maxsize=1)
def sam():
    import torch
    from transformers import SamModel, SamProcessor
    name=os.getenv('KURTA_SAM_MODEL','facebook/sam-vit-base')
    device='cuda' if torch.cuda.is_available() else 'cpu'
    return SamModel.from_pretrained(name).to(device).eval(),SamProcessor.from_pretrained(name),device

def sam_mask(rgb,box,points,labels=None):
    import torch
    model,processor,device=sam()
    inputs=processor(Image.fromarray(rgb),input_boxes=[[box]],input_points=[[[list(p) for p in points]]],input_labels=[[labels or [1]*len(points)]],return_tensors='pt')
    with torch.inference_mode(): out=model(**{k:v.to(device) for k,v in inputs.items()},multimask_output=False)
    masks=processor.image_processor.post_process_masks(out.pred_masks.cpu(),inputs['original_sizes'],inputs['reshaped_input_sizes'])
    return masks[0][0,0].numpy().astype(bool)

def detect(photo):
    rgb=np.asarray(photo.convert('RGB')); h,w=rgb.shape[:2]
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    cascade=cv2.CascadeClassifier(cv2.data.haarcascades+'haarcascade_frontalface_default.xml')
    faces=cascade.detectMultiScale(gray,1.1,4,minSize=(35,35))
    faces=[f for f in faces if f[1]<h*.28]
    if not faces: raise ValueError('No frontal face found. Retake a full-length photo facing the camera.')
    x,y,fw,fh=map(float,max(faces,key=lambda f:f[2]*f[3])); cx=x+fw/2
    def point(dx,dy): return (int(np.clip(cx+dx*fw,0,w-1)),int(np.clip(y+dy*fh,0,h-1)))
    def poly(coords):
        m=np.zeros((h,w),np.uint8); cv2.fillPoly(m,[np.array([point(*p) for p in coords],np.int32)],255); return m>0
    # Geometry supplies prompts/search regions, not final silhouette.
    roi=poly([(-.85,1.15),(-1.65,1.4),(-2.3,4.65),(-1.4,4.9),(-1.45,7.5),(1.45,7.5),(1.4,4.9),(2.3,4.65),(1.65,1.4),(.85,1.15)])
    # White fabric prior; protect skin, dark beard, background and low garment hem.
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV); sat=hsv[:,:,1]; val=hsv[:,:,2]
    lab=cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB); neutral=lab[:,:,1]>=127
    pale=(sat<65)&(val>110)&neutral
    seeds=poly([(-.9,1.65),(-1.3,2.3),(-1.3,4.2),(-.9,4.3),(-.85,6.6),(.85,6.6),(.9,4.3),(1.3,4.2),(1.3,2.3),(.9,1.65)])
    if os.getenv('KURTA_VISION','opencv').lower()=='sam':
        box=[point(-2.8,1.0)[0],point(0,1.0)[1],point(2.8,1.0)[0],min(int(h*.91),point(0,10.5)[1])]
        try: garment=sam_mask(rgb,box,[point(-.75,2.5),point(.75,2.5),point(0,5.0),point(0,.5)],[1,1,1,0]); engine='SAM (local)'
        except Exception as e: raise ValueError('Local SAM could not run. Check model download and dependencies: '+str(e)[:250]) from e
    else:
        gc=np.zeros((h,w),np.uint8); gc[roi]=cv2.GC_PR_BGD; gc[roi&pale]=cv2.GC_PR_FGD; gc[seeds&pale]=cv2.GC_FGD; gc[roi & (lab[:,:,1]<126)]=cv2.GC_BGD
        if np.count_nonzero(gc==cv2.GC_FGD)<100: raise ValueError('Cannot detect pale garment. Use a clear full-length photograph wearing Kurta Saya.')
        cv2.grabCut(rgb,gc,None,np.zeros((1,65),np.float64),np.zeros((1,65),np.float64),3,cv2.GC_INIT_WITH_MASK)
        garment=((gc==1)|(gc==3))&roi; engine='OpenCV GrabCut (automatic)'
    # Keep main connected garment region and remove skin/dark objects conservatively.
    if engine.startswith('OpenCV'):
        garment &= (sat<100)&(val>75)
    else:
        # Do not punch holes in SAM masks just because folds are dark.
        garment[:max(0,point(0,1.0)[1]),:]=False
        garment[box[3]+1:,:]=False
        garment=cv2.morphologyEx(garment.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((5,5),np.uint8)).astype(bool)
    if engine.startswith('OpenCV'):
        garment &= lab[:,:,1]>=126
        garment=cv2.morphologyEx(garment.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8)).astype(bool)
    n,labels,stats,_=cv2.connectedComponentsWithStats(garment.astype(np.uint8),8)
    if n<2: raise ValueError('Garment detection failed. Retake photo with plain contrasting background.')
    idx=1+np.argmax(stats[1:,4]); garment=labels==idx
    if garment.sum()<h*w*.06: raise ValueError('Detected garment is too small. Retake full-length photo.')
    # Inner layer is estimated from collar and front opening; similar white layers remain ambiguous.
    inner=poly([(-.24,1.45),(.24,1.45),(.26,2.0),(.16,2.55),(.14,4.0),(.26,10.5),(-.35,10.5),(-.26,4.0),(-.16,2.55),(-.33,2.0)])&garment
    if engine.startswith('SAM'):
        ys,xs=np.where(inner)
        if len(xs):
            box=[max(0,int(xs.min()-fw*.12)),max(0,int(ys.min()-fh*.1)),min(w-1,int(xs.max()+fw*.12)),min(h-1,int(ys.max()+fh*.1))]
            candidate=sam_mask(rgb,box,[point(0,2.1),point(-.05,3.4),point(-.08,5.2),point(-.65,3.0),point(.65,3.0)],[1,1,1,0,0])&garment
            ratio=candidate.sum()/max(1,garment.sum())
            overlap=(candidate&inner).sum()/max(1,inner.sum())
            if .025<ratio<.36 and overlap>.30:
                inner=candidate & cv2.dilate(inner.astype(np.uint8),np.ones((9,9),np.uint8)).astype(bool)
            else:
                engine+=' + estimated inner layer'
    outer=garment&~inner
    # Automatic collar/cuff paths from reference-style proportions; clip edits to garment.
    paths=[[point(*p) for p in seq] for seq in [[(-.38,1.42),(-.54,1.8),(-.38,2.1),(-.30,2.65)],[(.33,1.42),(.48,1.8),(.32,2.1),(.25,2.65)]]]
    for side in [-1,1]:
        region=garment.copy(); xx=np.arange(w)[None,:]; yy=np.arange(h)[:,None]
        region &= (side*(xx-cx)>fw*1.33)&(yy>y+fh*2.5)&(yy<y+fh*4.8)
        ys,xs=np.where(region)
        if len(ys)>50:
            bottom=np.percentile(ys,96); sel=ys>bottom-fh*.12
            if sel.any(): paths.append([(int(np.percentile(xs[sel],10)),int(bottom)),(int(np.percentile(xs[sel],90)),int(bottom))])
    return {'saya':outer.astype(np.uint8)*255,'kurta':inner.astype(np.uint8)*255,'paths':[[[px/max(w-1,1),py/max(h-1,1)] for px,py in p] for p in paths], 'embroidery': [point(.43,2.0),point(.92,2.8)],'engine':engine}

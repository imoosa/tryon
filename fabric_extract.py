"""Conservative local extraction of plain, light cloth from product photos.
Not a semantic fabric recognizer; rejects photos without a clean patch.
"""
import cv2
import numpy as np
from PIL import Image

def extract_fabric(image):
    im=image.convert('RGB'); im.thumbnail((1000,1000)); a=np.asarray(im); h,w=a.shape[:2]
    if min(h,w)<48: raise ValueError('Fabric photo is too small')
    hsv=cv2.cvtColor(a,cv2.COLOR_RGB2HSV); gray=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY).astype(np.float32)
    edge=np.abs(cv2.Laplacian(gray,cv2.CV_32F))
    size=max(24,round(min(h,w)*.14)); step=max(4,size//5); candidates=[]
    for y in range(round(h*.36),h-size+1,step):
        for x in range(round(w*.08),round(w*.94)-size+1,step):
            sl=np.s_[y:y+size,x:x+size]; v=hsv[sl][:,:,2]; s=hsv[sl][:,:,1]; g=gray[sl]
            if np.mean((v>155)&(s<55))<.98 or np.std(g)>12 or np.percentile(edge[sl],95)>18: continue
            score=float(np.median(v))-.8*float(np.std(g))-float(np.mean(s))*.3-2*float(np.mean(edge[sl]))-12*abs((x+size/2)/w-.5)
            candidates.append((score,x,y))
    if not candidates: raise ValueError('No clean light fabric region found. Upload a flat cloth swatch or a clearer product photograph.')
    _,x,y=max(candidates); patch=a[y:y+size,x:x+size].copy()
    # Mirror edges so repeated samples do not create hard tile seams.
    top=np.concatenate([patch,patch[:,::-1]],axis=1); tile=np.concatenate([top,top[::-1]],axis=0)
    return Image.fromarray(tile)

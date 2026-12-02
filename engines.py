"""Try-on engines. Pick with TRYON_ENGINE=stub|fashn. Add your own by subclassing Engine."""
import base64, io, os, time
import httpx
from PIL import Image, ImageDraw

try:
    import cv2, numpy as np
except ImportError:
    cv2 = None


def check_photo(im: Image.Image):
    """Reject frames the try-on model will mishandle. Raises ValueError with a customer-facing message."""
    w, h = im.size
    if min(w, h) < 480:
        raise ValueError('Photo is too small. Stand closer to the screen and retake.')
    if h < w * 1.2:
        raise ValueError('Use a portrait photo showing you from head to toe. Rotate the camera or step back.')
    if cv2 is not None:
        try:
            g = cv2.cvtColor(np.asarray(im.convert('RGB')), cv2.COLOR_RGB2GRAY)
            c = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            faces = c.detectMultiScale(g, 1.1, 4, minSize=(40, 40))
        except Exception as ex:  # a broken OpenCV install must not crash the request
            print('face check skipped:', repr(ex))
            return
        if not len(faces):
            raise ValueError('Face not visible. Face the camera and retake.')
        if max(f[3] for f in faces) / h > 0.28:
            raise ValueError('Too close. Step back so your whole body fits.')


def data_uri(im: Image.Image, side=1536):
    im = im.convert('RGB'); im.thumbnail((side, side))
    b = io.BytesIO(); im.save(b, 'JPEG', quality=92)
    return 'data:image/jpeg;base64,' + base64.b64encode(b.getvalue()).decode()


class Engine:
    def run(self, person: Image.Image, garment: Image.Image) -> Image.Image:
        raise NotImplementedError


class StubEngine(Engine):
    """Flow testing only. Returns the photo with the garment thumbnail pasted. NOT a try-on."""
    def run(self, person, garment):
        time.sleep(2)
        out = person.convert('RGB'); g = garment.convert('RGB'); g.thumbnail((out.width // 3, out.height // 4))
        out.paste(g, (16, 16))
        ImageDraw.Draw(out).text((16, out.height - 24), 'STUB ENGINE - no try-on applied', fill=(255, 255, 255))
        return out


class FashnEngine(Engine):
    """FASHN try-on via the official SDK (pip install fashn). Needs FASHN_API_KEY."""
    def run(self, person, garment):
        from fashn import Fashn
        client = Fashn(api_key=os.environ['FASHN_API_KEY'], timeout=120.0)
        res = client.predictions.subscribe(
            model_name=os.getenv('FASHN_MODEL', 'tryon-v1.6'),
            inputs={'model_image': data_uri(person), 'garment_image': data_uri(garment)})
        if res.status != 'completed' or not res.output:
            raise RuntimeError(f'Try-on failed: {getattr(res, "error", None) or res.status}')
        out = res.output[0]
        if out.startswith('http'):
            out = httpx.get(out, timeout=60).content
        else:
            out = base64.b64decode(out.split(',')[-1])
        return Image.open(io.BytesIO(out)).convert('RGB')


class HFSpaceEngine(Engine):
    """Free try-on through the public Hugging Face Space Nymbo/Virtual-Try-On (IDM-VTON). Testing only:
    shared queue, may be slow or offline, non-commercial model. Optional HF_TOKEN (free account) raises your quota."""
    def run(self, person, garment):
        import tempfile
        from gradio_client import Client
        try:
            from gradio_client import handle_file as F
        except ImportError:
            from gradio_client import file as F
        tok = os.getenv('HF_TOKEN')
        import inspect
        kw = {}
        if tok:  # newer gradio_client uses `token`, older uses `hf_token`
            kw = {'token': tok} if 'token' in inspect.signature(Client.__init__).parameters else {'hf_token': tok}
        client = Client(os.getenv('HF_SPACE', 'Nymbo/Virtual-Try-On'), **kw)
        with tempfile.TemporaryDirectory() as d:
            pp, gp = os.path.join(d, 'p.jpg'), os.path.join(d, 'g.jpg')
            p = person.convert('RGB'); p.thumbnail((1024, 1024)); p.save(pp, quality=93)
            g = garment.convert('RGB'); g.thumbnail((1024, 1024)); g.save(gp, quality=93)
            res = client.predict(
                dict={'background': F(pp), 'layers': [], 'composite': None},
                garm_img=F(gp), garment_des=os.getenv('GARMENT_DESC', 'kurta'),
                is_checked=True, is_checked_crop=False, denoise_steps=30, seed=42, api_name='/tryon')
            out = res[0] if isinstance(res, (list, tuple)) else res
            if isinstance(out, dict):
                out = out.get('path') or out.get('url')
            return Image.open(out).convert('RGB')


class GeminiEngine(Engine):
    """Google Gemini Nano Banana image model (default gemini-nano-banana-2.1 via Interactions API). Needs GEMINI_API_KEY."""
    PROMPT = (
        "Image 1 is a photo of a customer. Image 2 shows a complete traditional outfit: a topi (cap), a kurta with a "
        "band collar and button placket, a long open-front saya worn over the kurta, and izar trousers. "
        "Edit Image 1 so the customer is wearing exactly this outfit. Keep the customer's face, skin tone, beard, "
        "glasses, pose and background unchanged. Fit the outfit naturally to the customer's own body shape and height: "
        "the saya hangs open at the front, the kurta shows underneath, the izar reaches the ankles. Reproduce the fabric, "
        "buttons, collar and the thin edging trim (makhi) along the collar, placket, saya edges and cuffs exactly as in "
        "Image 2. Do not add text, logos or extra people. Output one full-length photo.")

    def run(self, person, garment, refs=None):
        from google import genai

        def to_part(im, side=1536):
            copy = im.convert('RGB'); copy.thumbnail((side, side))
            buf = io.BytesIO(); copy.save(buf, 'JPEG', quality=92)
            return {'type': 'image', 'data': base64.b64encode(buf.getvalue()).decode('ascii'), 'mime_type': 'image/jpeg'}

        client = genai.Client(api_key=os.environ['GEMINI_API_KEY'])
        model = os.getenv('GEMINI_MODEL', 'gemini-nano-banana-2.1')
        if model.startswith(('gemini-2.', 'gemini-1.', 'gemini-3.1-flash-image')):
            model = 'gemini-nano-banana-2.1'
        inputs = [{'type': 'text', 'text': self.PROMPT}, to_part(person), to_part(garment), *[to_part(r) for r in (refs or [])]]
        interaction = client.interactions.create(
            model=model,
            input=inputs,
            response_format={'type': 'image'},
            store=False,
        )
        out_img = getattr(interaction, 'output_image', None)
        if out_img and getattr(out_img, 'data', None):
            return Image.open(io.BytesIO(base64.b64decode(out_img.data))).convert('RGB')
        raise RuntimeError('Gemini returned no image. It may have refused the photo; try another one.')


def get_engine() -> Engine:
    return {'stub': StubEngine, 'fashn': FashnEngine, 'hf': HFSpaceEngine, 'gemini': GeminiEngine}[os.getenv('TRYON_ENGINE', 'stub')]()

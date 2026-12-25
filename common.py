"""Shared inference code used by test.py and app.py (no training here)."""
import inspect, json
from pathlib import Path
import cv2
import numpy as np
import torch
import model as model_file

ROOT = Path(__file__).parent
RUN = ROOT / "runs" / "semihard_final"

# Matches training: fetch_lfw_people(color=True) gives 62x47 RGB images in 0..1
IMG_H, IMG_W = 62, 47
# Crop around a detected face, relative to the detector box (tune if needed)
CROP_W, CROP_H = 0.85, 1.15

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

def load_model():
    ck = torch.load(RUN / "model.pth", map_location=DEVICE, weights_only=False)
    for key in ("model_state_dict", "state_dict", "model"):
        if isinstance(ck, dict) and key in ck:
            ck = ck[key]
            break
    if hasattr(ck, "state_dict"):
        ck = ck.state_dict()
    errors = []
    for name, cls in inspect.getmembers(model_file, inspect.isclass):
        if issubclass(cls, torch.nn.Module) and cls.__module__ == model_file.__name__:
            try:
                net = cls()
                net.load_state_dict(ck)
                return net.to(DEVICE).eval()
            except Exception as e:
                errors.append(f"{name}: {e}")
    raise RuntimeError("Could not load model.pth:\n" + "\n".join(errors))

@torch.no_grad()
def embed(net, faces):
    """faces: list of BGR images -> (N, D) L2-normalised numpy array."""
    out = []
    for i in range(0, len(faces), 64):
        x = np.stack([cv2.cvtColor(cv2.resize(f, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                      for f in faces[i:i + 64]]).astype(np.float32) / 255
        y = net(torch.from_numpy(x).permute(0, 3, 1, 2).to(DEVICE))
        out.append(torch.nn.functional.normalize(y, dim=1).cpu().numpy())
    return np.concatenate(out)

def detect(img):
    """Return (boxes [x,y,w,h], face crops)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    found = detector.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
    boxes, crops = [], []
    pad = int(max(img.shape[:2]) * 0.5)
    big = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    for x, y, w, h in found:
        side = max(w, h)
        cw, ch = int(side * CROP_W), int(side * CROP_H)
        x0, y0 = x + w // 2 - cw // 2 + pad, y + h // 2 - ch // 2 + pad
        crop = big[max(y0, 0):y0 + ch, max(x0, 0):x0 + cw]
        if crop.size:
            boxes.append([int(x), int(y), int(w), int(h)])
            crops.append(crop)
    return boxes, crops

def match(emb, gallery, method, threshold):
    """gallery: {name: array (k, D)} -> (name or 'Unknown', distance or None)."""
    best, dist = "Unknown", None
    for name, refs in gallery.items():
        refs = np.asarray(refs)
        if method == "centroid":
            c = refs.mean(0)
            refs = (c / np.linalg.norm(c))[None]
        d = float(np.linalg.norm(refs - emb, axis=1).min())
        if dist is None or d < dist:
            best, dist = name, d
    return (best if dist is not None and dist <= threshold else "Unknown"), dist

"""Parts D + F. Run: uvicorn app:app --reload  then open http://127.0.0.1:8000"""
import json, os, tempfile, time
import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from common import ROOT, RUN, load_model, detect, embed, match

net = load_model()   # loaded once at server start
cfg_file = RUN / "inference.json"
if not cfg_file.exists():
    raise RuntimeError("Run test.py first: it saves the threshold")
CFG = json.loads(cfg_file.read_text())
GALLERY_FILE = ROOT / "gallery.json"
gallery = json.loads(GALLERY_FILE.read_text()) if GALLERY_FILE.exists() else {}
app = FastAPI()
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")

def decode(data):
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if img is None:
        raise HTTPException(400, "That file is not a readable image.")
    return img

def recognise(img):
    boxes, crops = detect(img)
    if not boxes:
        return []
    faces = []
    for box, e in zip(boxes, embed(net, crops)):
        name, dist = match(e, gallery, CFG["method"], CFG["threshold"])
        faces.append({"box": box, "name": name,
                      "distance": None if dist is None else round(dist, 3)})
    return faces

@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")

@app.post("/api/image")
def image(file: UploadFile = File(...)):
    img = decode(file.file.read())
    start = time.perf_counter()
    faces = recognise(img)
    return {"faces": faces, "latency_ms": round((time.perf_counter() - start) * 1000, 1)}

@app.post("/api/video")
def video(file: UploadFile = File(...), every: int = Form(3)):
    every = min(max(every, 2), 4)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        tmp.write(file.file.read())
    cap = cv2.VideoCapture(tmp.name)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    frames, n, start = [], 0, time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if n % every == 0:
            frames.append({"t": n / fps, "faces": recognise(frame)})
        n += 1
    cap.release()
    os.unlink(tmp.name)
    if n == 0:
        raise HTTPException(400, "Could not read that video. Try an MP4 file.")
    return {"frames": frames, "processing_fps": round(n / (time.perf_counter() - start), 1)}

@app.websocket("/ws")
async def live(ws: WebSocket, every: int = 3):
    every = min(max(every, 2), 4)
    await ws.accept()
    faces, n, latency = [], 0, 0.0
    try:
        while True:
            data = await ws.receive_bytes()
            if n % every == 0:
                start = time.perf_counter()
                faces = await run_in_threadpool(lambda: recognise(decode(data)))
                latency = (time.perf_counter() - start) * 1000
            n += 1
            await ws.send_json({"faces": faces, "latency_ms": round(latency, 1)})
    except WebSocketDisconnect:
        pass

@app.get("/api/gallery")
def list_gallery():
    return {name: len(v) for name, v in gallery.items()}

@app.post("/api/enroll")
def enroll(name: str = Form(...), files: list[UploadFile] = File(...)):
    name = name.strip()
    if not name or name.lower() == "unknown":
        raise HTTPException(400, "Enter a valid name.")
    crops = []
    for f in files:
        boxes, found = detect(decode(f.file.read()))
        if len(boxes) == 1:     # skip photos with no face or several faces
            crops.append(found[0])
    if not crops:
        raise HTTPException(400, "No photo had exactly one clear face.")
    gallery.setdefault(name, []).extend(embed(net, crops).tolist())
    GALLERY_FILE.write_text(json.dumps(gallery))
    return {"added": len(crops)}

@app.delete("/api/gallery/{name}")
def remove(name: str):
    gallery.pop(name, None)
    GALLERY_FILE.write_text(json.dumps(gallery))
    return {"ok": True}

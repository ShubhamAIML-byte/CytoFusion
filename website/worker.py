"""Edge worker: the program that runs on the medical machine.
Subscribes to cytoscreen/<session>/image on the MQTT broker, classifies the image with the INT8-quantized CytoFusionNet-v2 (CPU only),
and publishes the answer on cytoscreen/<session>/result.   Run it on the device with:  MQTT_HOST=<broker> python worker.py"""
import os, io, json, time, base64, signal, numpy as np, torch, torch.nn as nn
import paho.mqtt.client as mqtt
from PIL import Image, ImageOps

HOST, PORT = os.environ.get("MQTT_HOST", "127.0.0.1"), int(os.environ.get("MQTT_PORT", "1883"))
HERE = os.path.dirname(os.path.abspath(__file__))
INFO = json.load(open(os.path.join(HERE, "model_info.json")))
CLASSES, SIZE = INFO["classes"], int(INFO["img_size"])
from cytofusion_model import build_cytofusionnet_v2
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))
MEAN = torch.tensor(INFO["mean"]).view(1, 3, 1, 1); STD = torch.tensor(INFO["std"]).view(1, 3, 1, 1); TEMP = float(INFO["temperature"])
net = torch.ao.quantization.quantize_dynamic(build_cytofusionnet_v2().eval(), {nn.Linear}, dtype=torch.qint8)   # INT8 model
net.load_state_dict(torch.load(os.path.join(HERE, "model.pt"), map_location="cpu", weights_only=False)["state_dict"], strict=True)
net.eval()
@torch.inference_mode()
def predict(x: np.ndarray) -> np.ndarray:
    return torch.softmax(net((torch.from_numpy(x) - MEAN) / STD) / TEMP, dim=1)[0].numpy()
predict(np.zeros((1, 3, SIZE, SIZE), np.float32))                        # warm-up

@torch.inference_mode()
def focus_map(x: np.ndarray, cls: int, base_p: float, patch: int = 64, stride: int = 40) -> list:
    """Occlusion sensitivity: hide one square at a time and see how much the predicted class loses. Returns a small grid in 0..1."""
    t = torch.from_numpy(x); fill = t.mean((2, 3), keepdim=True); pos = list(range(0, SIZE - patch + 1, stride))
    if pos[-1] != SIZE - patch: pos.append(SIZE - patch)
    batch = []
    for i in pos:
        for j in pos:
            y = t.clone(); y[:, :, i:i + patch, j:j + patch] = fill; batch.append(y)
    p = torch.softmax(net((torch.cat(batch) - MEAN) / STD) / TEMP, dim=1)[:, cls]
    drop = (base_p - p).clamp(min=0).view(len(pos), len(pos))
    m = float(drop.max())
    return (drop / m if m > 1e-6 else drop).tolist()

def cell_box(x: np.ndarray):
    """Region of interest: pixels that differ from the background colour (Otsu threshold). Returns fractions x0,y0,x1,y1 or None."""
    a = x[0]; border = np.concatenate([a[:, 0, :], a[:, -1, :], a[:, :, 0], a[:, :, -1]], 1)
    bg = np.median(border, 1).reshape(3, 1, 1); d = np.abs(a - bg).sum(0)
    h, edges = np.histogram(d, bins=64); c = (edges[:-1] + edges[1:]) / 2; w0 = np.cumsum(h); w1 = w0[-1] - w0
    m0 = np.cumsum(h * c) / np.maximum(w0, 1); m1 = (np.sum(h * c) - np.cumsum(h * c)) / np.maximum(w1, 1)
    thr = c[np.argmax(w0 * w1 * (m0 - m1) ** 2)]; mask = d > thr
    if mask.mean() < 0.03 or mask.mean() > 0.85: return None
    ys, xs = np.where(mask); y0, y1 = np.percentile(ys, [1, 99]); x0, x1 = np.percentile(xs, [1, 99])
    return [float(x0 / SIZE), float(y0 / SIZE), float((x1 + 1) / SIZE), float((y1 + 1) / SIZE)]

def preprocess(im: Image.Image) -> np.ndarray:
    """Same steps as training: letterbox to 256 with the border's median colour, resize to 224, scale to 0..1."""
    im = im.convert("RGB"); a = np.asarray(im)
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    im = ImageOps.pad(im, (256, 256), method=Image.BICUBIC, color=tuple(int(v) for v in np.median(border, 0)))
    im = im.resize((SIZE, SIZE), Image.BILINEAR)
    return (np.asarray(im, np.float32) / 255.0).transpose(2, 0, 1)[None]

def on_connect(c, userdata, flags, rc, props=None):
    c.subscribe("cytoscreen/+/image", qos=1)
    c.publish("cytoscreen/edge/online", json.dumps(dict(state="online", model=INFO["model"] + " INT8", runtime="PyTorch INT8 (CPU)",
              placeholder=INFO.get("placeholder", False))), qos=1, retain=True)
    print("worker connected to broker", HOST, PORT, flush=True)

def on_message(c, userdata, msg):
    sid = msg.topic.split("/")[1]
    try:
        req = json.loads(msg.payload)
        c.publish(f"cytoscreen/{sid}/status", json.dumps(dict(id=req["id"], stage="received", t=time.time())), qos=1)
        t0 = time.perf_counter()
        im = Image.open(io.BytesIO(base64.b64decode(req["jpeg_b64"])))
        x = preprocess(im); t1 = time.perf_counter()
        p = predict(x); t2 = time.perf_counter()
        order = np.argsort(-p)
        fm = focus_map(x, int(order[0]), float(p[order[0]])) if os.environ.get("FOCUS", "1") == "1" else None; t3 = time.perf_counter()
        out = dict(focus=fm, box=cell_box(x), focus_ms=round((t3 - t2) * 1e3, 1), id=req["id"], model=INFO["model"] + " (INT8)", label=CLASSES[order[0]], confidence=float(p[order[0]]),
                   probs={CLASSES[i]: float(p[i]) for i in range(len(CLASSES))},
                   preprocess_ms=round((t1 - t0) * 1e3, 1), inference_ms=round((t2 - t1) * 1e3, 1),
                   placeholder=INFO.get("placeholder", False), t=time.time())
    except Exception as e:                                     # never crash the device on a bad message
        out = dict(id=(locals().get("req") or {}).get("id"), error=f"{type(e).__name__}: {e}", t=time.time())
    c.publish(f"cytoscreen/{sid}/result", json.dumps(out), qos=1)

c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="edge-worker", clean_session=True)
c.will_set("cytoscreen/edge/online", json.dumps(dict(state="offline")), qos=1, retain=True)
c.on_connect, c.on_message = on_connect, on_message
c.reconnect_delay_set(1, 10)
while True:                                                    # wait for the broker to be up
    try: c.connect(HOST, PORT, 30); break
    except OSError: time.sleep(1)
signal.signal(signal.SIGTERM, lambda *a: (c.publish("cytoscreen/edge/online", json.dumps(dict(state="offline")), qos=1, retain=True).wait_for_publish(2), c.disconnect()))
c.loop_forever()

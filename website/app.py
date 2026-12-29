"""CytoFusion web page (Gradio). Image -> MQTT broker (Mosquitto) -> edge worker (INT8 CytoFusionNet-v2) -> result back over MQTT."""
import os, io, sys, json, time, uuid, base64, shutil, threading, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
import numpy as np
import gradio as gr
import paho.mqtt.client as mqtt
from PIL import Image, ImageOps, ImageDraw
try: import spaces                                     # Hugging Face ZeroGPU Spaces need one @spaces.GPU function to start
except ImportError: spaces = None
if spaces:
    @spaces.GPU
    def _gpu_probe(): return 0

# ---- start the private broker and the edge worker (once) -------------------------------------------------------------
HOST, PORT = os.environ.get("MQTT_HOST", "127.0.0.1"), int(os.environ.get("MQTT_PORT", "1883"))
if HOST == "127.0.0.1" and not os.environ.get("CYTO_EXTERNAL_BROKER"):
    subprocess.Popen([shutil.which("mosquitto") or "/usr/sbin/mosquitto", "-c", "mosquitto.conf"])
    time.sleep(1.5)
    subprocess.Popen([sys.executable, "worker.py"])

CLASSES = ["Superficial-Intermediate", "Parabasal", "Metaplastic", "Koilocytotic", "Dyskeratotic"]
INFO = {"Superficial-Intermediate": ("Normal", "#1F9D6B", "Mature squamous cell from the upper epithelial layers."),
        "Parabasal": ("Normal", "#1F9D6B", "Small immature squamous cell from the deeper layers."),
        "Metaplastic": ("Benign", "#C98A00", "Cell from the transformation zone, usually harmless."),
        "Koilocytotic": ("Abnormal", "#D6455D", "Enlarged nucleus with a clear halo, often linked to HPV."),
        "Dyskeratotic": ("Abnormal", "#D6455D", "Abnormal keratinisation, may point to dysplasia.")}


class Hub:
    def __init__(self):
        self.lock = threading.Lock(); self.results, self.worker, self.connected = {}, {"state": "unknown"}, False
        self.c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"web-{uuid.uuid4().hex[:8]}")
        self.c.on_connect, self.c.on_disconnect, self.c.on_message = self._conn, self._disc, self._msg
        self.c.reconnect_delay_set(1, 5); self.c.connect_async(HOST, PORT, 30); self.c.loop_start()

    def _conn(self, c, u, flags, rc, props=None):
        self.connected = True
        c.subscribe([("cytoscreen/+/result", 1), ("cytoscreen/edge/online", 1)])

    def _disc(self, c, u, flags, rc, props=None): self.connected = False

    def _msg(self, c, u, msg):
        try:
            if msg.topic == "cytoscreen/edge/online":
                with self.lock: self.worker = json.loads(msg.payload)
            else:
                parts = msg.topic.split("/"); d = json.loads(msg.payload)
                with self.lock: self.results.setdefault(parts[1], {})[d.get("id")] = d
        except Exception: pass

    def publish_image(self, sid, rid, jpeg: bytes):
        payload = json.dumps(dict(id=rid, jpeg_b64=base64.b64encode(jpeg).decode()))
        for _ in range(100):
            if self.connected: break
            time.sleep(0.1)
        self.c.publish(f"cytoscreen/{sid}/image", payload, qos=1).wait_for_publish(5)

    def wait_result(self, sid, rid, timeout=90):
        t0 = time.time()
        while time.time() - t0 < timeout:
            with self.lock: r = self.results.get(sid, {}).get(rid)
            if r: return r
            time.sleep(0.05)
        return None


hub = Hub()

# ---- drawing helpers --------------------------------------------------------------------------------------------------
def letterbox_view(im: Image.Image, size=448) -> Image.Image:
    a = np.asarray(im); border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    return ImageOps.pad(im, (size, size), method=Image.BICUBIC, color=tuple(int(v) for v in np.median(border, 0)))

def b64(im: Image.Image, fmt="JPEG") -> str:
    buf = io.BytesIO(); im.save(buf, fmt, **({"quality": 90} if fmt == "JPEG" else {})); return base64.b64encode(buf.getvalue()).decode()

def focus_overlay(base: Image.Image, focus, box, color) -> Image.Image:
    size = base.size[0]; out = base.convert("RGBA")
    if focus:
        f = np.asarray(focus, np.float32); g = Image.fromarray(f, mode="F").resize((size, size), Image.BICUBIC)
        v = np.clip(np.asarray(g), 0, 1) ** 0.9
        c0, c1 = np.array([255, 214, 10], np.float32), np.array([255, 40, 90], np.float32)
        rgb = c0[None, None] * (1 - v[..., None]) + c1[None, None] * v[..., None]
        ov = np.dstack([rgb, (v * 150)[..., None]]).astype(np.uint8)
        out = Image.alpha_composite(out, Image.fromarray(ov, "RGBA"))
    if box:
        d = ImageDraw.Draw(out); x0, y0, x1, y1 = [int(round(b * size)) for b in box]; col = tuple(int(color[i:i + 2], 16) for i in (1, 3, 5))
        for k in range(3): d.rectangle([x0 - k, y0 - k, x1 + k, y1 + k], outline=col + (255,))
        L = 14
        for (px, py, sx, sy) in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
            d.line([px, py, px + sx * L, py], fill=(255, 255, 255, 255), width=3); d.line([px, py, px, py + sy * L], fill=(255, 255, 255, 255), width=3)
    return out.convert("RGB")

# ---- result cards -------------------------------------------------------------------------------------------------------
def idle_card():
    return ('<div class="cf-card cf-idle"><div class="cf-idle-ic">'
            '<svg viewBox="0 0 64 64" width="72" height="72" fill="none" stroke="#0F9D8A" stroke-width="2.4" stroke-linecap="round">'
            '<circle cx="32" cy="32" r="22" stroke-dasharray="3 6"/><circle cx="32" cy="32" r="9"/><circle cx="32" cy="32" r="3" fill="#0F9D8A"/>'
            '<path d="M32 4v8M32 52v8M4 32h8M52 32h8"/></svg></div>'
            '<div class="cf-idle-t">Your result will appear here</div>'
            '<div class="cf-idle-s">Add a cell image on the left. The answer takes a moment.</div></div>')

def busy_card():
    return ('<div class="cf-card cf-idle"><div class="cf-spin"></div><div class="cf-idle-t">Analysing the cell</div>'
            '<div class="cf-idle-s">Please wait a moment.</div></div>')

def error_card(msg):
    return f'<div class="cf-card cf-idle"><div class="cf-idle-t" style="color:#D6455D">Something went wrong</div><div class="cf-idle-s">{msg}</div></div>'

def result_card(r, orig: Image.Image, total_s: float):
    label = r["label"]; group, color, blurb = INFO[label]; conf = r["confidence"]
    view = letterbox_view(orig.convert("RGB"), 448)
    over = focus_overlay(view, r.get("focus"), r.get("box"), color)
    pct = conf * 100
    bars = "".join(
        f'<div class="cf-row"><span class="cf-name">{c}</span><div class="cf-track"><div class="cf-fill" style="width:{r["probs"][c]*100:.1f}%;'
        f'background:{INFO[c][1] if c == label else "#CBD5E1"}"></div></div><span class="cf-pct">{r["probs"][c]*100:.1f}%</span></div>'
        for c in sorted(r["probs"], key=lambda k: -r["probs"][k]))
    warn = ('<div class="cf-warn">Low confidence. Please let a specialist review this image.</div>' if conf < 0.80 else "")
    return f'''<div class="cf-card">
  <div class="cf-top">
    <div class="cf-ring" style="background:conic-gradient({color} {pct*3.6:.1f}deg,#E6ECF3 0)"><div class="cf-ring-in"><b>{pct:.0f}%</b><span>confidence</span></div></div>
    <div class="cf-head"><div class="cf-chip" style="background:{color}1A;color:{color};border:1px solid {color}55">{group}</div>
      <div class="cf-label">{label}</div><div class="cf-blurb">{blurb}</div></div>
  </div>
  {warn}
  <div class="cf-imgs">
    <figure><img src="data:image/jpeg;base64,{b64(view)}"/><figcaption>Your image</figcaption></figure>
    <figure><img src="data:image/jpeg;base64,{b64(over)}"/><figcaption>Where the model looked</figcaption></figure>
  </div>
  <div class="cf-bars">{bars}</div>
  <div class="cf-foot">Analysed in {total_s:.1f} s</div>
</div>'''

def pill():
    ok = hub.connected and hub.worker.get("state") == "online"
    return (f'<div class="cf-pill {"on" if ok else "off"}"><i></i>{"Edge model online" if ok else "Starting the edge model"}</div>')

# ---- page ------------------------------------------------------------------------------------------------------------------
LOGO = ('<svg viewBox="0 0 48 48" width="46" height="46" fill="none"><rect width="48" height="48" rx="13" fill="url(#g)"/>'
        '<defs><linearGradient id="g" x1="0" y1="0" x2="48" y2="48"><stop stop-color="#0F9D8A"/><stop offset="1" stop-color="#2F5BEA"/></linearGradient></defs>'
        '<circle cx="24" cy="24" r="11" stroke="#fff" stroke-width="2.6"/><circle cx="24" cy="24" r="4" fill="#fff"/>'
        '<path d="M24 6v6M24 36v6M6 24h6M36 24h6" stroke="#fff" stroke-width="2.6" stroke-linecap="round"/></svg>')

CSS = """
:root{--cf-ink:#0F1B2D;--cf-mut:#5B6B80}
.gradio-container{max-width:1180px!important;margin:auto;background:transparent!important;font-family:Inter,'Segoe UI',system-ui,-apple-system,sans-serif}
body,.gradio-container,.main{background:linear-gradient(180deg,#EAF2FB 0%,#F6F9FD 40%,#FFFFFF 100%)!important}
footer{display:none!important}
.cf-hero{display:flex;align-items:center;justify-content:space-between;gap:16px;padding:26px 30px;border-radius:24px;color:#fff;
  background:radial-gradient(900px 300px at 85% -20%,#3A6BFF55,transparent),linear-gradient(120deg,#0B2545 0%,#13477D 55%,#0F9D8A 120%);
  box-shadow:0 18px 40px -18px #0B254599}
.cf-brand{display:flex;align-items:center;gap:16px}
.cf-hero h1,.cf-hero .cf-brand h1{margin:0!important;font-size:34px!important;letter-spacing:-.02em;font-weight:800!important;color:#fff!important}
.cf-hero p,.cf-hero .cf-brand p{margin:2px 0 0!important;color:#CFE3F5!important;font-size:15px!important}
.cf-pill{display:inline-flex;align-items:center;gap:8px;padding:8px 14px;border-radius:999px;font-size:13px;font-weight:600;background:#fff;color:#13477D;border:1px solid #D5E2F2;box-shadow:0 6px 16px -10px #13477D88;white-space:nowrap;margin:12px 4px 0}
.cf-pill i{width:9px;height:9px;border-radius:50%;background:#1F9D6B;box-shadow:0 0 0 4px #1F9D6B33}
.cf-pill.off i{background:#FFC857;box-shadow:0 0 0 4px #FFC85744}
.cf-steps{display:flex;gap:12px;margin:18px 4px 6px;flex-wrap:wrap}
.cf-step{flex:1;min-width:200px;display:flex;gap:10px;align-items:center;color:var(--cf-mut);font-size:14px}
.cf-step b{width:28px;height:28px;border-radius:50%;display:grid;place-items:center;background:#fff;color:#13477D;box-shadow:0 2px 8px #13477D26;font-size:13px}
#cf-drop{border-radius:22px!important;overflow:hidden;border:2px dashed #7FA3D6!important;background:#fff!important;box-shadow:0 14px 34px -20px #13477D88;min-height:430px}
#cf-drop:hover{border-color:#2F5BEA!important}
#cf-drop *{color:var(--cf-mut)!important}
.cf-card{background:#fff;border-radius:22px;padding:22px;box-shadow:0 14px 34px -20px #13477D88;border:1px solid #E3EBF5;color:var(--cf-ink)}
.cf-idle{min-height:430px;display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;gap:6px}
.cf-idle-t{font-size:19px;font-weight:700}.cf-idle-s{color:var(--cf-mut);font-size:14px;max-width:300px}
.cf-spin{width:54px;height:54px;border-radius:50%;border:5px solid #DDE8F6;border-top-color:#2F5BEA;animation:cfspin 0.9s linear infinite;margin-bottom:10px}
@keyframes cfspin{to{transform:rotate(360deg)}}
.cf-top{display:flex;gap:20px;align-items:center}
.cf-ring{width:116px;height:116px;border-radius:50%;display:grid;place-items:center;flex:none}
.cf-ring-in{width:92px;height:92px;border-radius:50%;background:#fff;display:flex;flex-direction:column;align-items:center;justify-content:center}
.cf-ring-in b{font-size:26px;line-height:1}.cf-ring-in span{font-size:11px;color:var(--cf-mut);margin-top:3px}
.cf-chip{display:inline-block;padding:4px 12px;border-radius:999px;font-weight:700;font-size:12px;letter-spacing:.06em;text-transform:uppercase}
.cf-label{font-size:27px;font-weight:800;letter-spacing:-.02em;margin:6px 0 2px}.cf-blurb{color:var(--cf-mut);font-size:14px}
.cf-warn{margin-top:14px;padding:10px 14px;border-radius:12px;background:#FFF4DB;color:#8A5A00;font-size:14px;font-weight:600}
.cf-imgs{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:18px 0}
.cf-imgs figure{margin:0}.cf-imgs img{width:100%;aspect-ratio:1/1;object-fit:cover;border-radius:14px;border:1px solid #E3EBF5;display:block}
.cf-imgs figcaption{text-align:center;font-size:12.5px;color:var(--cf-mut);margin-top:6px}
.cf-row{display:grid;grid-template-columns:170px 1fr 54px;align-items:center;gap:10px;margin:7px 0;font-size:13.5px}
.cf-track{height:9px;background:#EEF3F9;border-radius:99px;overflow:hidden}.cf-fill{height:100%;border-radius:99px}
.cf-pct{text-align:right;font-variant-numeric:tabular-nums;color:var(--cf-mut)}
.cf-foot{margin-top:12px;text-align:right;font-size:12px;color:var(--cf-mut)}
.cf-note{margin:22px 6px 4px;text-align:center;font-size:12.5px;color:#7A8AA0}
@media(max-width:640px){.cf-top{flex-direction:column;align-items:flex-start}.cf-row{grid-template-columns:110px 1fr 48px}.cf-hero{flex-direction:column;align-items:flex-start}}
"""

HERO = f'''<div class="cf-hero"><div class="cf-brand">{LOGO}<div><h1>CytoFusion</h1><p>AI-assisted screening of cervical cells</p></div></div></div>'''
STEPS = ('<div class="cf-steps"><div class="cf-step"><b>1</b>Drop or choose a cell image</div>'
         '<div class="cf-step"><b>2</b>The model reads it on the edge device</div><div class="cf-step"><b>3</b>See the result at once</div></div>')

def classify(img, sid):
    if img is None:
        yield idle_card(); return
    sid = sid or uuid.uuid4().hex[:10]
    yield busy_card()
    try:
        im = img.convert("RGB"); small = im.copy(); small.thumbnail((512, 512))
        buf = io.BytesIO(); small.save(buf, "JPEG", quality=92)
        rid = uuid.uuid4().hex[:10]; t0 = time.time()
        hub.publish_image(sid, rid, buf.getvalue())
        r = hub.wait_result(sid, rid)
    except Exception as e:
        yield error_card(f"{type(e).__name__}"); return
    if r is None: yield error_card("The edge model did not answer in time. Please try again."); return
    if r.get("error"): yield error_card("The image could not be read. Please try another file."); return
    yield result_card(r, im, time.time() - t0)

with gr.Blocks(title="CytoFusion") as demo:
    sid = gr.State("")
    gr.HTML(HERO)
    gr.HTML(STEPS)
    with gr.Row(equal_height=False):
        with gr.Column(scale=1):
            img = gr.Image(type="pil", sources=["upload", "clipboard"], show_label=False, elem_id="cf-drop", height=430,
                           placeholder="Drag and drop a cell image here\nor click to browse")
            status = gr.HTML(pill())
        with gr.Column(scale=1):
            out = gr.HTML(idle_card())
    gr.HTML('<div class="cf-note">Research prototype for cervical cytology (five SIPaKMeD cell classes). Not a medical device. '
            'Results must be reviewed by a qualified professional.</div>')
    img.change(classify, [img, sid], out, show_progress="hidden")
    demo.load(lambda: uuid.uuid4().hex[:10], None, sid)
    gr.Timer(5).tick(pill, None, status)

if __name__ == "__main__":
    demo.queue().launch(server_name="0.0.0.0", server_port=7860, css=CSS, theme=gr.themes.Base(primary_hue="blue"),
                        js="() => { document.body.classList.remove('dark'); }")

"""Put the saved INT8 (dynamic-quantized) CytoFusionNet-v2 checkpoint into model/ and check that it loads strictly.
Usage: python prepare_model.py path/to/CytoFusionNet_v2__ours__int8dyn.pt      (or --random: placeholder for testing)"""
import sys, json, shutil, torch, torch.nn as nn
from cytofusion_model import build_cytofusionnet_v2, CLASSES

def empty_int8():
    return torch.ao.quantization.quantize_dynamic(build_cytofusionnet_v2().eval(), {nn.Linear}, dtype=torch.qint8)

if "--random" in sys.argv:
    meta = dict(model="CytoFusionNet-v2 (ours)", variant="INT8-dyn", fold=-1, classes=CLASSES, img_size=224,
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225], temperature=1.0, val_macro_f1=None)
    q = empty_int8(); torch.save({"state_dict": q.state_dict(), "meta": meta}, "model.pt"); placeholder = True
else:
    shutil.copy(sys.argv[1], "model.pt"); placeholder = False
ck = torch.load("model.pt", map_location="cpu", weights_only=False)
meta = ck["meta"]; assert str(meta.get("variant")).lower() in ("int8-dyn", "int8dyn"), meta.get("variant")
q = empty_int8(); print(q.load_state_dict(ck["state_dict"], strict=True))
json.dump(dict(model=meta["model"], variant="INT8-dyn", classes=meta["classes"], img_size=meta["img_size"],
               mean=meta["mean"], std=meta["std"], temperature=meta.get("temperature") or 1.0, fold=meta.get("fold"),
               val_macro_f1=meta.get("val_macro_f1"), placeholder=placeholder), open("model_info.json", "w"), indent=1)
print("ready:", meta["model"], "fold", meta.get("fold"), "placeholder" if placeholder else "REAL WEIGHTS")

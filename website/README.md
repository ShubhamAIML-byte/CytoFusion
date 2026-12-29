# CytoFusion user interface

Drop a cervical cell picture on the page. The picture goes to a message broker, the 8-bit CytoFusionNet-v2 reads it on the edge side, and the class, the confidence and a focus map come back.

## Files

- `app.py` the user interface (Gradio). On a Hugging Face Space it also starts the broker and the edge program.
- `worker.py` the edge program. It loads `model.pt` and answers over MQTT.
- `cytofusion_model.py` the model definition.
- `prepare_model.py` checks a saved 8-bit file and writes `model.pt` and `model_info.json`.
- `mosquitto.conf` settings of the private broker.

`model.pt` (95.8 MB) is not stored here because of its size. The quantization notebook creates it as `CytoFusionNet_v2__ours__int8dyn.pt`.

## Run it on your computer

1. Install Python 3.12, then run `pip install -r requirements.txt` in this folder. Install the Mosquitto broker (`mosquitto`) from your package manager.
2. Put the 8-bit file here and run `python prepare_model.py CytoFusionNet_v2__ours__int8dyn.pt`.
3. Run `python app.py` and open the address that it prints.

Research prototype. Not a medical device.

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0a1f44,50:12468f,100:1f7ab8&height=180&section=header&text=CytoFusion&fontColor=ffffff&fontSize=42&fontAlignY=35&desc=Edge-ready%20cervical%20cell%20screening%20with%20CytoFusionNet-v2&descAlignY=58" alt="CytoFusion" />

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white) ![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white) ![Gradio](https://img.shields.io/badge/Gradio-F97316?style=for-the-badge&logo=gradio&logoColor=white) ![MQTT](https://img.shields.io/badge/MQTT-660066?style=for-the-badge&logo=mqtt&logoColor=white) ![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black) ![Kaggle](https://img.shields.io/badge/Kaggle-FFCB2F?style=for-the-badge&logo=kaggle&logoColor=white)

**[🚀 Live website](https://shubhamaiml-byte.github.io/CytoFusion/)** &nbsp;|&nbsp; **[🔬 Try the interface](https://shubhoinweb-cytoscreen-edge-mqtt.hf.space)**

</div>

A screening tool that sorts a Pap smear cell into one of five classes. A convolutional network and a transformer read the cell together, and the result is squeezed to 8 bits so that it can run on the machine that already holds the microscope pictures.

<div align="center">

<img src="figures/concept.svg" alt="Animation of how CytoFusion reads a cell: two networks read the picture, swap notes, a gate blends them, and a class and focus map come out" width="780" />

</div>

## ✨ Features

| | |
|---|---|
| 🔬 **Five cell classes** | Superficial-Intermediate, Parabasal, Metaplastic, Koilocytotic and Dyskeratotic cells from SIPaKMeD |
| 🔀 **Hybrid network** | ConvNeXt-T and Swin-T joined by scaled cross-attention and a learned gate |
| ⚖️ **Fair comparison** | Against 9 known models, five cluster-disjoint folds, paired tests |
| 📦 **8-bit model** | 60% smaller file with the same accuracy (97.28%) |
| 🖥️ **Drop a picture** | The user interface returns the class, the confidence and a focus map in about 3 seconds |
| 📡 **Edge messaging** | The picture travels to the model over MQTT, like on a real medical machine |

## 🔄 How it works

```mermaid
flowchart LR
    L[("SIPaKMeD<br/>training cells")]:::store -.-> B
    A(["Cell<br/>picture"]):::input --> B["Two readers<br/>ConvNeXt-T + Swin-T"]:::process
    B --> C["Cross-attention<br/>notes exchanged"]:::process
    C --> D["Gate<br/>learned blend"]:::process
    D --> E[/"Class scores<br/>3 heads"/]:::data
    E --> F["8-bit model<br/>for edge devices"]:::process
    F --> G{"Confidence<br/>high enough?"}:::decision
    G -- "Yes" --> H(["Class and<br/>focus map"]):::output
    G -- "No" --> I(["Manual<br/>review"]):::safe
    classDef input fill:#0a1f44,stroke:#040d1f,color:#FFFFFF,stroke-width:2px,font-weight:bold
    classDef process fill:#12468f,stroke:#0a1f44,color:#FFFFFF,stroke-width:2px,font-weight:bold
    classDef data fill:#1f7ab8,stroke:#12468f,color:#FFFFFF,stroke-width:2px,font-weight:bold
    classDef decision fill:#d9730d,stroke:#7c3f04,color:#FFFFFF,stroke-width:2px,font-weight:bold
    classDef safe fill:#4a5568,stroke:#1a202c,color:#FFFFFF,stroke-width:2px,font-weight:bold
    classDef store fill:#6b4c9a,stroke:#3a2760,color:#FFFFFF,stroke-width:2px,font-weight:bold
    classDef output fill:#2f9e6e,stroke:#14583c,color:#FFFFFF,stroke-width:2px,font-weight:bold
```

## 🧰 Tech stack

Python, PyTorch and timm for the network, scikit-learn and SciPy for the statistics, Matplotlib for the graphs, Gradio for the user interface, an MQTT broker (Mosquitto) with paho-mqtt for the messages, PyTorch dynamic INT8 quantization for the edge model, Kaggle GPUs for training and a Hugging Face Space for hosting.

## ▶️ Run it

You need a web browser and a free [Kaggle](https://www.kaggle.com) account, which gives you a GPU.

**[⬇ Download the code as ZIP](https://github.com/ShubhamAIML-byte/CytoFusion/archive/refs/heads/main.zip)**

### Training notebook

<img src="figures/run-training.svg" alt="1. Get the code: press Code and then Download ZIP, unzip it. 2. Log in to kaggle.com, press Create then New Notebook. 3. File, Import Notebook, code/01_CytoFusionNet_v2_training.ipynb. 4. Add Input and add the dataset prahladmehandiratta/cervical-cancer-largest-dataset-sipakmed. 5. Session options: GPU T4 x2 and Internet on. 6. Save Version, Save and Run All (Commit), Save, about 7 hours. 7. From the Output tab, download saved_models and the result tables." width="640">

### Quantization notebook

<img src="figures/run-quantization.svg" alt="1. Upload the downloaded saved_models folder as a new Kaggle dataset. 2. New Notebook, Import Notebook, code/02_CytoFusionNet_v2_quantization.ipynb. 3. Add Input: the same dataset and your saved_models dataset. 4. GPU T4 x2 then Save and Run All (Commit). 5. The 8-bit files appear in the Output tab." width="640">

### User interface

<img src="figures/run-interface.svg" alt="1. Open the live interface at shubhoinweb-cytoscreen-edge-mqtt.hf.space. 2. Drag a cell picture onto the page or press Browse. 3. Wait about three seconds for the class, the confidence and the focus map." width="640">

To run the interface on your own computer, follow the steps in [`website/README.md`](website/README.md). The model file is not stored here because of its size, and your own run of the quantization notebook creates it. Results of a new run can differ slightly. This is research code and not a medical device.

## 🗂️ Directory structure

```text
CytoFusion/
├── code/
│   ├── 01_CytoFusionNet_v2_training.ipynb
│   ├── 02_CytoFusionNet_v2_quantization.ipynb
│   └── results/
│       ├── results_training.json
│       └── results_quantization.json
├── diagrams/
│   ├── CytoFusion_architecture.drawio
│   └── (architecture, graphs and sample pictures)
├── figures/
├── website/
│   ├── app.py
│   ├── worker.py
│   ├── cytofusion_model.py
│   └── README.md
├── index.html
└── README.md
```

Each notebook comes with its results file. The architecture diagram can be edited in [draw.io](https://app.diagrams.net) by opening the `.drawio` file.

<div align="center">

Made by **Shubham Banerjee** and **[Nirban Roy](http://www.nirbanroy.com)**

</div>

# Automated Construction Site Safety Monitoring System
**YOLOv8-based PPE Detection**

**MWANIKI CLEIN MWANGI** | SCT213-C002-0034/2022 | JKUAT — Final Year Project 2025/2026

---

## Project Overview

A real-time desktop application that detects Personal Protective Equipment (PPE) violations on construction sites using a fine-tuned YOLOv8 object detector. The system identifies workers missing hard hats or high-visibility vests and raises immediate visual and audio alerts.

---

## Project Structure

```
safety_monitor/
├── app.py                  ← Main GUI application (run this)
├── train.py                ← YOLOv8 training script
├── evaluate.py             ← Evaluation / metrics on test split
├── run_inference.py        ← Batch inference on a video file
├── augment_dataset.py      ← Offline Albumentations augmentation
├── download_dataset.py     ← Roboflow dataset downloader
├── requirements.txt        ← All Python dependencies
├── dataset/
│   ├── data.yaml           ← Class definitions and split paths
│   ├── train/images/       ← 70% training images
│   ├── train/labels/       ← YOLO .txt annotations
│   ├── valid/images/       ← 15% validation images
│   ├── valid/labels/
│   ├── test/images/        ← 15% held-out test images (never touch during training)
│   └── test/labels/
├── runs/                   ← Training outputs (weights, curves, confusion matrix)
├── logs/                   ← Violation CSVs and eval results
├── screenshots/            ← App screenshots
└── .vscode/
    ├── launch.json         ← Run configurations for every script
    └── settings.json
```

---

## Quick Start

### 1. Clone / open the project in VS Code

```bash
cd safety_monitor
code .
```

### 2. Create and activate the Conda environment

```bash
conda create -n safety_monitor python=3.10 -y
conda activate safety_monitor
pip install -r requirements.txt
```

> **GPU check:** `python -c "import torch; print(torch.cuda.is_available())"`
> If `False` and you have an NVIDIA card, install the CUDA-compatible torch first from https://pytorch.org/get-started/locally/

### 3. Download a dataset

**Option A — Roboflow (recommended)**
```bash
python download_dataset.py \
  --api_key   YOUR_KEY \
  --workspace your-workspace \
  --project   ppe-detection \
  --version   1
```
Get a free API key at https://roboflow.com and search for "hard hat safety vest".

**Option B — Kaggle**
Download *Safety Helmet Detection* from kaggle.com/datasets and place it in `dataset/` following the structure above.

### 4. (Optional) Augment the training split

```bash
python augment_dataset.py --multiplier 2
```
Then update `data.yaml` to point `train:` at `train_aug/images`.

### 5. Train the model

```bash
python train.py --epochs 100 --batch 16
```
Or use **VS Code → Run & Debug → Train Model**.

Monitor with TensorBoard:
```bash
tensorboard --logdir runs/train
```

### 6. Evaluate on the test split

```bash
python evaluate.py
```
Target thresholds: **mAP@50 ≥ 0.75**, mAP@50-95 ≥ 0.50.

### 7. Run the desktop application

```bash
python app.py
```
Or press **F5** in VS Code with the *Run App (GUI)* configuration selected.

**In the app:**
1. Click **Load Model** → select `runs/train/ppe_detector_v1/weights/best.pt`
2. Click **Load Video** or **Start Camera**
3. Click **▶ Start Detection**
4. Click **Save Log** after a session to export the violation CSV

---

## Class Schema

| ID | Class | Meaning |
|----|-------|---------|
| 0 | Person_With_Hardhat | ✔ Compliant |
| 1 | Person_No_Hardhat | ✘ **VIOLATION** |
| 2 | Person_With_Vest | ✔ Compliant |
| 3 | Person_No_Vest | ✘ **VIOLATION** |
| 4 | Hardhat | Equipment alone |
| 5 | Safety_Vest | Equipment alone |

---

## Evaluation Targets

| Metric | Target |
|--------|--------|
| mAP@50 | ≥ 0.75 |
| mAP@50-95 | ≥ 0.50 |
| FPS (YOLOv8s, GPU) | ≥ 15 |

---

## Recommended Dataset Sources

| Source | URL |
|--------|-----|
| Roboflow Universe | roboflow.com/universe |
| Safety Helmet Detection | kaggle.com/datasets |
| PICTOR-PPE | github.com/ciber-lab/pictor-ppe |
| Open Images v7 | storage.googleapis.com/openimages |

---

## Key References

- Redmon, J. et al. (2016). *You Only Look Once*. CVPR.
- Jocher, G. et al. (2023). *Ultralytics YOLOv8*. github.com/ultralytics/ultralytics
- Fang, W. et al. (2018). Computer Vision for PPE Compliance Detection. *Automation in Construction*, 91.
- ILO. (2022). *Safety and Health in Construction*.

---

## Ethical Considerations

- Obtain written site permission before recording.
- Blur worker faces in thesis/presentation images.
- Comply with Kenya's Data Protection Act 2019.
- Acknowledge all open-source datasets in references.

---

*JKUAT School of Computing and Information Technology — BSc Data Science and Analytics*

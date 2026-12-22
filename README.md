<div align="center">

# KnowledgeGuided-ASD\_PyTorch

**Clinical Knowledge-Guided Attention Framework for Gait-Based Adult Spinal Deformity Diagnosis**

</div>

PyTorch implementation of the following papers:

> **Clinical knowledge-guided attention for gait-based adult spinal deformity assessment from monocular video**  
> Kaixu Chen, Tomoyuki Asada, Kousei Miura, Hideki Kadone, Naoya Kikuchi, Yasuhiro Homma, Masashi Yamazaki, Itaru Kitahara, Yoshihiro Kuroda  
> *Journal of Medical Imaging*, 13(5), 054002 (2026). [doi:10.1117/1.JMI.13.5.054002](https://doi.org/10.1117/1.JMI.13.5.054002)

> **A clinical knowledge-guided attention framework for gait-based adult spinal deformity diagnosis**  
> Kaixu Chen, Tomoyuki Asada, Kousei Miura, Hideki Kadone, Kotaro Sakashita, Takahiro Sunami, Masashi Yamazaki, Yoshihiro Kuroda, Itaru Kitahara  
> *Proceedings of SPIE* 13925, Medical Imaging 2026: Image Processing, 256–261 (2026). [doi:10.1117/12.3083822](https://doi.org/10.1117/12.3083822)

---

## 🧠 Overview

This repository presents a **knowledge-guided gait analysis framework** for the diagnosis of Adult Spinal Deformity (ASD) from monocular walking videos. It introduces **clinician-informed attention maps** that highlight anatomically and diagnostically important regions (e.g., lumbar, pelvis, shoulder), guiding the deep model to focus on **clinically relevant features**.

---

## ✨ Key Contributions

* 🪻 **Medical Prior Integration**: Expert annotations are encoded as attention maps targeting key joints linked to spinal disorders.
* 🎯 **Clinically Explainable Attention**: Gaussian-based spatial priors emphasize pathological body regions.
* 🤀 **Fusion Strategies**: Systematic evaluation of how different attention map fusion mechanisms affect performance.
* 📈 **Superior Performance**: Outperforms baselines like CNN, ST-GCN, and 3D CNN across accuracy, F1-score, and interpretability.

---

## 🗂️ Project Structure

```
KnowledgeGuided-ASD_PyTorch/
👉 configs/                # Configuration YAMLs
👉 data/                   # Dataset interfaces
👉 models/                 # Attention, CNN, 3D CNN, Fusion modules
👉 trainers/               # Training and evaluation logic
👉 utils/                  # Utility scripts
👉 attention_maps/         # Priors and Gaussian heatmaps
👉 scripts/                # Bash automation scripts
👉 requirements.txt        # Python requirements
👉 README.md
```

---

## 🚀 Quick Start

### 1. Installation

```bash
git clone https://github.com/ChenKaiXuSan/KnowledgeGuided-ASD_PyTorch.git
cd KnowledgeGuided-ASD_PyTorch
pip install -r requirements.txt
```

### 2. Prepare Attention Maps

```bash
python scripts/generate_attention_maps.py --config configs/roi.yaml
```

This uses pose keypoints and clinical priors to generate Gaussian-weighted attention heatmaps.

### 3. Train Model

```bash
python trainers/train.py --config configs/train_fusion.yaml
```

### 4. Evaluate Model

```bash
python trainers/eval.py --config configs/train_fusion.yaml
```

---

## 🧪tase

* 🎥 **Video**: 1920×1080, 30 FPS, walking videos (10m indoor path)
* 👨‍⚕️ **Subjects**: 81 participants (ASD, DHS, LCS, HipOA)
* 🔎 **Annotation**: Radiographic-based diagnosis + ROI annotation from orthopedic surgeons
* ❗ *Dataset is not publicly released due to ethical constraints. Contact authors for collaboration.*

---

## 📊 Performance (from paper)

| Method              | Accuracy (%) | Precision (%) | F1 Score (%) |
| ------------------- | ------------ | ------------- | ------------ |
| CNN (Baseline)      | 52.56        | 81.11         | 54.01        |
| ST-GCN              | 60.42        | 60.22         | 59.80        |
| 3D CNN (RGB only)   | 62.09        | 64.55         | 60.13        |
| + Add Fusion (Ours) | **71.35**    | **75.51**     | **71.12**    |
| + Concat Fusion     | 59.26        | 62.46         | 54.70        |
| + Avg Fusion        | 65.83        | 66.18         | 64.88        |

---

## 📄 Citation

If you find this repository helpful, please cite the published papers:

```bibtex
@article{chen2026clinicalknowledge,
  title   = {Clinical knowledge-guided attention for gait-based adult spinal deformity assessment from monocular video},
  author  = {Chen, Kaixu and Asada, Tomoyuki and Miura, Kousei and Kadone, Hideki and Kikuchi, Naoya and Homma, Yasuhiro and Yamazaki, Masashi and Kitahara, Itaru and Kuroda, Yoshihiro},
  journal = {Journal of Medical Imaging},
  year    = {2026},
  volume  = {13},
  number  = {5},
  pages   = {054002},
  doi     = {10.1117/1.JMI.13.5.054002},
  url     = {https://doi.org/10.1117/1.JMI.13.5.054002}
}

@inproceedings{chen2026clinicalgait,
  title     = {A clinical knowledge-guided attention framework for gait-based adult spinal deformity diagnosis},
  author    = {Chen, Kaixu and Asada, Tomoyuki and Miura, Kousei and Kadone, Hideki and Sakashita, Kotaro and Sunami, Takahiro and Yamazaki, Masashi and Kuroda, Yoshihiro and Kitahara, Itaru},
  booktitle = {Medical Imaging 2026: Image Processing},
  series    = {Proceedings of SPIE},
  volume    = {13925},
  pages     = {256--261},
  year      = {2026},
  publisher = {SPIE},
  doi       = {10.1117/12.3083822},
  url       = {https://doi.org/10.1117/12.3083822}
}
```

---

## 🔗 Related Projects

* [PhaseMix (IEEE Access 2024)](https://ieeexplore.ieee.org/document/10714330)
* [Two-Stage ASD Gait Classifier (Frontiers in Neuroscience 2023)](https://www.frontiersin.org/articles/10.3389/fnins.2023.1278584)

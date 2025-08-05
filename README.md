<!-- PROJECT LOGO -->

<p align="center">
  <h1 align="center">Intrinsic Semantic Consistency Enhancement for Robust Hierarchical Understanding in VLMs</h1>
  <p align="center">
    <strong>Intrinsic Semantic Consistency Enhancement for Robust Hierarchical Understanding in Vision-Language Models</strong>
  </p>
  <h3 align="center">
    <a href="#">Paper</a> |
    <a href="#">ArXiv</a> |
    <a href="#">Supplementary</a> |
    <a href="#">Demo</a>
  </h3>
</p>

<div align="center"></div>

## Abstract

Vision-Language Models (VLMs) have demonstrated powerful generalization in open-vocabulary object detection. However, existing VLMs struggle with robustly recognizing concepts at varying granularities (*e.g.*, "animal" *vs.* "dog"), stemming from their flat, non-hierarchical pre-training objectives. A prevailing paradigm attempts to mitigate this by injecting hierarchical information to expand cross-granularity semantic matching. While effective, our work reveals that this approach often disrupts generalization on coarse-grained concepts and fails to correct the models' inherent pre-training biases.

To address this, we introduce **InCoe** (**In**trinsic Semantic **Co**nsistency **E**nhancement), a training-free framework that enhances granularity robustness without additional training. By distilling universal core semantics to mitigate granularity conflicts and performing cross-modal debiasing with pre-computed priors, InCoe achieves robust and consistent representation alignment across all granularity levels. 

Extensive experiments on four benchmarks show InCoe not only resolves the performance degradation on general concepts but also consistently outperforms state-of-the-art methods, achieving up to **15.5%** relative improvements in mAP50 over SHiNe.

---

## 🌟 Key Features

- **🎯 Training-Free Framework**: No additional training required, directly applicable to existing VLMs
- **🧠 Conceptual Core Distillation (CCD)**: Extracts universal semantic features using sparse optimization to filter noise and conflicts
- **🔄 Cross-Modal Debiasing (CMD)**: Calibrates both text and visual representations to mitigate pre-training biases
- **📝 Intrinsic Text Debiasing (ITD)**: Eliminates granularity-specific biases in text representations
- **👁️ Prior-Guided Vision Debiasing (PVD)**: Calibrates visual features using pre-computed priors from large-scale images
- **🚀 Broad Compatibility**: Works with CLIP and multiple OvOD detectors (Detic, CoDet, VLDet, LLM-Det)
- **🌍 Multi-Dataset Support**: Validated on iNatLoc, FSOD, COCO, LVIS, and ImageNet-1k
- **⚡ High Efficiency**: Maintains competitive speed while improving accuracy

---

## 🏗️ Installation

### Requirements
- Linux or macOS with Python ≥ 3.8
- PyTorch ≥ 1.8.2
- CUDA-compatible GPU (recommended)
- OpenAI API (optional, for LLM-generated hierarchies)

### Setup Environment

```shell script
# Clone this repository
git clone https://github.com/anonymous/InCoe.git --recurse-submodules
cd InCoe

# Create conda environment from yml file
conda env create -f InCoe.yml
conda activate InCoe

# Install Detectron2 (follow official instructions)
cd ..
git clone git@github.com:facebookresearch/detectron2.git
cd detectron2
pip install -e .
```

Our project uses two submodules: [CenterNet2](https://github.com/xingyizhou/CenterNet2.git) and [Deformable-DETR](https://github.com/fundamentalvision/Deformable-DETR.git). If you forget to add `--recurse-submodules`, run:
```shell script
git submodule init && git submodule update
```

### Set OpenAI API Key (Optional)
```shell script
export OPENAI_API_KEY=YOUR_OpenAI_Key
```

---

## 📂 Data and Model Preparation

### Pre-trained Models
InCoe is training-free and works with off-the-shelf OvOD models. Download the models from:
- **Detic**: [Official Repository](https://github.com/facebookresearch/Detic)
- **VLDet**: [Official Repository](https://github.com/clin1223/VLDet)  
- **CoDet**: [Official Repository](https://github.com/CVMI-Lab/CoDet)
- **LLM-Det**: [Official Repository](https://github.com/iSEE-Laboratory/LLMDet) (CVPR 2025 Highlight ✨)

Organize the models under `models/` directory (or use soft links via `ln -s`):

```shell script
InCoe/
└── models/
    ├── codet/
    │   ├── CoDet_OVLVIS_R5021k_4x_ft4x.pth
    │   └── CoDet_OVLVIS_SwinB_4x_ft4x.pth
    ├── detic/
    │   ├── coco_ovod/
    │   │   ├── BoxSup_OVCOCO_CLIP_R50_1x.pth
    │   │   ├── Detic_OVCOCO_CLIP_R50_1x_caption.pth
    │   │   ├── Detic_OVCOCO_CLIP_R50_1x_max-size.pth
    │   │   └── Detic_OVCOCO_CLIP_R50_1x_max-size_caption.pth
    │   ├── cross_eval/
    │   │   ├── BoxSup-C2_L_CLIP_SwinB_896b32_4x.pth
    │   │   ├── BoxSup-C2_LCOCO_CLIP_SwinB_896b32_4x.pth
    │   │   ├── Detic_LCOCOI21k_CLIP_SwinB_896b32_4x_ft4x_max-size.pth
    │   │   ├── Detic_LI21k_CLIP_SwinB_896b32_4x_ft4x_max-size.pth
    │   │   └── Detic_LI_CLIP_SwinB_896b32_4x_ft4x_max-size.pth
    │   ├── lvis_ovod/
    │   │   ├── BoxSup-C2_Lbase_CLIP_R5021k_640b64_4x.pth
    │   │   ├── BoxSup-C2_Lbase_CLIP_SwinB_896b32_4x.pth
    │   │   ├── Detic_LbaseCCcapimg_CLIP_R5021k_640b64_4x_ft4x_max-size.pth
    │   │   ├── Detic_LbaseCCimg_CLIP_R5021k_640b64_4x_ft4x_max-size.pth
    │   │   ├── Detic_LbaseI_CLIP_R5021k_640b64_4x_ft4x_max-size.pth
    │   │   └── Detic_LbaseI_CLIP_SwinB_896b32_4x_ft4x_max-size.pth
    │   └── lvis_std/
    │       ├── BoxSup-C2_L_CLIP_R5021k_640b64_4x.pth
    │       ├── BoxSup-DeformDETR_L_R50_4x.pth
    │       ├── Detic_DeformDETR_LI_R50_4x_ft4x.pth
    │       └── Detic_LI_CLIP_R5021k_640b64_4x_ft4x_max-size.pth
    ├── vldet/
    │   ├── lvis_base.pth
    │   ├── lvis_base_swinB.pth
    │   ├── lvis_vldet.pth
    │   └── lvis_vldet_swinB.pth
    └── llmdet/
        ├── tiny.pth          # LLMDet Swin-T
        ├── base.pth          # LLMDet Swin-B  
        └── large.pth         # LLMDet Swin-L
```

### Datasets
Download and organize datasets under `datasets/` directory:

- **iNatLoc**: [Download Link](https://drive.google.com/file/d/1Wav83umtIcITx9LqiWxh2LHXkZh3N40H/view) (17.8 GB)
- **FSOD**: [Download Link](https://drive.google.com/file/d/1XkdivbNsMSdOKk-zOMKjbudPo5VEvRjC/view) (14.7 GB)  
- **ImageNet-1k Val**: [Download Link](https://drive.google.com/file/d/11cqx0wXjijnHyOXx7Coo2w1KfPVRuyL2/view) (6.2 GB)

```shell script
InCoe/
└── datasets/
    ├── inat/
    ├── fsod/
    └── imagenet2012/
```

---

## 🚀 Quick Start

### Example: InCoe Feature Generation

Here's how to use our core **build_inat_fsod_aggr_w_llm_detail_InCoe_inat.py** script for iNatLoc dataset:

```shell script
# Navigate to InCoe core directory
cd InCoe/

# Basic usage - Generate InCoe features with traditional bias correction
python build_inat_fsod_aggr_w_llm_detail_InCoe_inat.py \
    --dataset inat \
    --model_type clip \
    --save_dir ./results/inat_InCoe \
    --device cuda \
    --bias_correction traditional \
    --k 5

# Using Prior-Guided Vision Debiasing (PVD)
python build_inat_fsod_aggr_w_llm_detail_InCoe_inat.py \
    --dataset inat \
    --model_type clip \
    --save_dir ./results/inat_pvd \
    --device cuda \
    --bias_correction pvd \
    --k 5

# Enhanced PVD with additional calibration
python build_inat_fsod_aggr_w_llm_detail_InCoe_inat.py \
    --dataset inat \
    --model_type clip \
    --save_dir ./results/inat_pvd_enhanced \
    --device cuda \
    --bias_correction pvd_enhanced \
    --k 5

# Zero-shot classification on BREEDS/ImageNet with calibration
cd InCoe_cls/
python zeroshot_breeds_InCoe.py \
    --calibration_method pvd \
    --save_calibrated_features \
    --device cuda
```

**Key Parameters:**
- `--dataset`: Dataset name (`inat`, `fsod`, `coco`, `lvis`)
- `--model_type`: VLM type (`clip`)
- `--bias_correction`: Calibration method (`traditional`, `pvd`, `pvd_enhanced`)
- `--calibration_method`: For classification (`traditional`, `pvd`, `pvd_enhanced`, `none`)
- `--k`: Number of knowledge sentences to inject
- `--device`: Computing device (`cuda`, `cpu`)

---

## 🎯 Running Experiments

### 1. OvOD on iNatLoc Dataset

#### Baseline (Vanilla Detic)
```shell script
bash scripts_local/Detic/inat/swin/baseline/inat_detic_SwinB_LVIS_baseline.sh
```

#### GeCoin with LLM-generated Knowledge
```shell script
bash scripts_local/Detic/inat/swin/GeCoin_llm/inat_detic_SwinB_LVIS-IN-L_shine_llm_by_level_TFC_0116_GeCoin.sh
```

### 2. Zero-shot Classification on ImageNet-1k

#### Baseline CLIP
```shell script
bash scripts_local/Classification/imagenet1k/baseline/imagenet1k_vitL14_baseline.sh
```

#### GeCoin with WordNet Hierarchy
```shell script
bash scripts_local/Classification/imagenet1k/GeCoin_wordnet/imagenet1k_vitL14_GeCoin_wordnet.sh
```

### 3. Cross-Detector Evaluation

#### CoDet + GeCoin
```shell script
bash scripts_local/CoDet/inat/GeCoin_llm/inat_codet_RN50_GeCoin_llm.sh
```

#### VLDet + GeCoin
```shell script
bash scripts_local/VLDet/inat/GeCoin_llm/inat_vldet_SwinB_GeCoin_llm.sh
```


---

## 🏗️ Project Structure

```
InCoe/
├── InCoe/                          # Core InCoe algorithms
│   ├── build_inat_fsod_aggr_w_llm_detail_InCoe_inat.py  # Main detection script
│   ├── plant_*_hrchy_tree.py        # Hierarchy construction
│   └── tools/                       # Utility functions
├── InCoe_cls/                       # Zero-shot classification
│   └── zeroshot_breeds_InCoe.py     # BREEDS/ImageNet classification
├── utils/                           # Core InCoe modules
│   ├── prior_guided_vision_debiasing.py  # PVD implementation
│   └── conceptual_core_distiller.py      # CCD implementation (if separate)
├── scripts_local/                   # Experiment scripts
│   ├── Detic/                       # Detic detector scripts
│   ├── CoDet/                       # CoDet detector scripts
│   ├── VLDet/                       # VLDet detector scripts
│   ├── LLMDet/                      # LLM-Det detector scripts
│   └── Classification/              # Zero-shot classification
├── configs_*/                       # Configuration files
├── datasets/                        # Dataset directory
├── models/                          # Pre-trained models
├── nexus/                           # Generated features cache
├── cache/                           # PVD prior statistics cache
│   └── pvd_priors/                  # Cached visual priors
└── visualize*/                      # Visualization tools
```

---

## 🔧 Advanced Usage

### Custom Knowledge Sources

```python
# Using your own LLM-generated knowledge
python GeCoin/build_inat_fsod_aggr_w_llm_detail_GeCoin_inat.py \
    --mode gecoin \
    --custom_knowledge_path ./my_knowledge.json \
    --injection_strength 1.0 \
    --svd_threshold 1e-5
```

### Batch Processing

```python
# Process multiple datasets
for dataset in inat fsod coco lvis; do
    python GeCoin/build_inat_fsod_aggr_w_llm_detail_GeCoin_inat.py \
        --mode gecoin \
        --dataset $dataset \
        --save_dir ./results/$dataset
done
```

### Performance Profiling

```python
# Analyze computational efficiency
python GeCoin/build_inat_fsod_aggr_w_llm_detail_GeCoin_inat.py \
    --mode efficiency \
    --feature_dims 512,768,1024 \
    --concept_counts 100,500,1000 \
    --save_profiling_report
```

---

## 📈 Visualization

GeCoin includes comprehensive visualization tools:

```shell script
# Generate t-SNE plots of feature spaces
python visualize/feature_space_analysis.py --input ./results --output ./plots

# Create performance comparison charts
python visualize/performance_plots.py --results_dir ./results --save_path ./figures
```

---

## 🤝 Citation

If you find our work useful for your research, please cite our paper:

```bibtex
@inproceedings{anonymous2026InCoe,
  title={Intrinsic Semantic Consistency Enhancement for Robust Hierarchical Understanding in VLMs},
  author={Anonymous AAAI-26 Submission},
  booktitle={Proceedings of the 40th AAAI Conference on Artificial Intelligence},
  year={2026}
}
```

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

GeCoin is built upon the awesome works:
- [Detic](https://github.com/facebookresearch/Detic) - Open-vocabulary detection
- [VLDet](https://github.com/clin1223/VLDet) - Vision-language detection  
- [CoDet](https://github.com/CVMI-Lab/CoDet) - Compositional detection
- [LLM-Det](https://github.com/iSEE-Laboratory/LLMDet) - LLM-supervised open-vocabulary detection
- [SHiNe](https://github.com/mvp18/SHiNe) - Semantic hierarchy methods
- [CLIP](https://github.com/openai/CLIP) - Vision-language foundation models

We sincerely thank them for their contributions to the research community.

--

<p align="center">
  <strong>🌟 Star this repo if you find it helpful! 🌟</strong>
</p>


<!-- PROJECT LOGO -->

<p align="center">
  <h1 align="center">GeCoin: Geometrically Constrained Knowledge Injection for Vision-Language Models</h1>
  <p align="center">
    <strong>Injection without Distortion: Geometrically Constrained Knowledge Enhancement for Vision-Language Models</strong>
  </p>
  <!-- <h2 align="center">AAAI 2026</h2> -->
  <h3 align="center">
    <a href="#">Paper</a> |
    <a href="#">ArXiv</a> |
    <a href="#">Supplementary</a> |
    <a href="#">Demo</a>
  </h3>
</p>

<div align="center"></div>

## Abstract

Vision-Language Models (VLMs) are widely used in tasks like Open-Vocabulary Object Detection and zero-shot Classification, owing to their powerful generalization. However, recent research reveals that VLMs exhibit significant performance instability when tasked with recognizing concepts at varying granularities (*e.g.*, "animal" *vs.* "dog"). Prevailing methods inject external knowledge from Large Language Models, but this unconstrained approach distorts the VLM's inherent hierarchical orthogonal geometry, leading to performance collapse on general concepts. 

To address this, we introduce **GeCoin**, an innovative **Ge**ometrically **Co**nstra**in**ed framework that safely enhances existing VLMs with external knowledge for improved hierarchical understanding, without additional training. By projecting knowledge into the null-space of a query concept's feature space, *GeCoin* mathematically guarantees the preservation of general knowledge while integrating specialized information. 

Extensive experiments across large-scale benchmarks, diverse VLMs (*e.g.*, CLIP, SigLip 2), and knowledge from various LLMs (*e.g.*, GPT-3.5, Claude-3, Gemini-Pro) show that *GeCoin* boosts performance by an average of **3.9%** over the strongest baseline—crucially eradicating performance collapse on general concepts.

---

## 🌟 Key Features

- **🎯 Training-Free Framework**: No additional training required, directly applicable to existing VLMs
- **🔒 Geometric Preservation**: Mathematically guaranteed preservation of original semantic structure
- **🚀 Broad Compatibility**: Works with multiple VLMs (CLIP, SigLip) and OvOD detectors (Detic, CoDet, VLDet, LLM-Det)
- **🌍 Multi-Dataset Support**: Validated on iNatLoc, FSOD, COCO, LVIS, and ImageNet-1k
- **⚡ High Efficiency**: Maintains competitive speed while improving accuracy
- **🔧 Flexible Knowledge Sources**: Supports both hierarchical and fine-grained knowledge from multiple LLMs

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
git clone https://github.com/anonymous/GeCoin.git --recurse-submodules
cd GeCoin

# Create conda environment from yml file
conda env create -f GeCoin.yml
conda activate GeCoin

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
GeCoin is training-free and works with off-the-shelf OvOD models. Download the models from:
- **Detic**: [Official Repository](https://github.com/facebookresearch/Detic)
- **VLDet**: [Official Repository](https://github.com/clin1223/VLDet)  
- **CoDet**: [Official Repository](https://github.com/CVMI-Lab/CoDet)
- **LLM-Det**: [Official Repository](https://github.com/iSEE-Laboratory/LLMDet) (CVPR 2025 Highlight ✨)

Organize the models under `models/` directory (or use soft links via `ln -s`):

```shell script
GeCoin/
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
GeCoin/
└── datasets/
    ├── inat/
    ├── fsod/
    └── imagenet2012/
```

---

## 🚀 Quick Start

### Example: GeCoin Feature Generation

Here's how to use our core **build_inat_fsod_aggr_w_llm_detail_GeCoin_inat.py** script for iNatLoc dataset:

```shell script
# Navigate to GeCoin core directory
cd GeCoin/

# Basic usage - Generate GeCoin features for iNat dataset
python build_inat_fsod_aggr_w_llm_detail_GeCoin_inat.py \
    --mode gecoin \
    --dataset inat \
    --model_type clip \
    --save_dir ./results/inat_gecoin \
    --device cuda \
    --k 5

# Advanced usage with efficiency analysis
python build_inat_fsod_aggr_w_llm_detail_GeCoin_inat.py \
    --mode efficiency \
    --dataset inat \
    --model_type clip \
    --num_runs 5 \
    --save_dir ./efficiency_results

# Real benchmark analysis
python build_inat_fsod_aggr_w_llm_detail_GeCoin_inat.py \
    --mode benchmark \
    --dataset inat \
    --model_type siglip \
    --num_runs 3 \
    --save_dir ./benchmark_results
```

**Key Parameters:**
- `--mode`: Operation mode (`gecoin`, `efficiency`, `benchmark`)
- `--dataset`: Dataset name (`inat`, `fsod`, `coco`, `lvis`)
- `--model_type`: VLM type (`clip`, `siglip`)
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

## 📊 Key Results

### Performance Comparison on iNatLoc

| Method | L1 (General) | L6 (Specific) | Average | ΔL1 |
|--------|--------------|---------------|---------|-----|
| Detic (Baseline) | 64.4 | 60.2 | 65.2 | - |
| SHiNe | 62.1 | 82.7 | 76.8 | **-2.3** ⚠️ |
| **GeCoin (Ours)** | **67.5** | **85.0** | **79.9** | **+3.1** ✅ |

### Cross-Dataset Generalization

| Dataset | Baseline | SHiNe | GeCoin | Improvement |
|---------|----------|-------|--------|-------------|
| iNatLoc | 65.2 | 76.8 | **79.9** | **+3.1** |
| FSOD | 43.3 | 45.8 | **47.6** | **+1.8** |
| ImageNet-1k | 57.8 | 64.1 | **68.6** | **+4.5** |

### Cross-Detector Performance (iNatLoc + FSOD)

| Detector | Baseline | SHiNe | GeCoin | Improvement |
|----------|----------|-------|--------|-------------|
| Detic | 54.3 | 56.7 | **59.1** | **+2.4** |
| CoDet | 32.1 | 35.6 | **39.6** | **+4.0** |
| LLM-Det | 54.8 | 58.3 | **61.2** | **+2.9** |

### Robustness to LLM Noise

| LLM Source | Clean Data | +20% Noise | Performance Drop |
|------------|------------|------------|------------------|
| GPT-3.5 | SHiNe: 46.5 / **GeCoin: 51.4** | SHiNe: 43.0 / **GeCoin: 49.5** | SHiNe: -3.5 / **GeCoin: -1.9** |
| Claude-3 | SHiNe: 47.8 / **GeCoin: 52.0** | SHiNe: 43.9 / **GeCoin: 50.4** | SHiNe: -3.9 / **GeCoin: -1.6** |

---

## 🔬 Technical Details

### Core Algorithm: Null-Space Projection

GeCoin implements geometrically constrained knowledge injection through:

1. **Protected Knowledge Construction**: Form matrix **K₀** from query concept and sub-concepts
2. **Null-Space Computation**: Apply SVD to get projection matrix **P_q**
3. **Knowledge Purification**: Project external knowledge **ΔK** to null-space: **ΔK^⊥**
4. **Safe Injection**: Update feature as **ℓ″_q = ℓ_q + ΔK^⊥**

### Mathematical Guarantee

The null-space projection ensures:
```
⟨ℓ″_q, ℓ_q⟩ = ⟨ℓ_q + ΔK^⊥, ℓ_q⟩ = ‖ℓ_q‖²
```

This preserves the core semantic direction while integrating new knowledge.

---

## 🏗️ Project Structure

```
GeCoin/
├── GeCoin/                          # Core GeCoin algorithms
│   ├── build_inat_fsod_aggr_w_llm_detail_GeCoin_inat.py  # Main example script
│   ├── plant_*_hrchy_tree.py        # Hierarchy construction
│   └── tools/                       # Utility functions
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
@inproceedings{anonymous2026gecoin,
  title={Injection without Distortion: Geometrically Constrained Knowledge Enhancement for Vision-Language Models},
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

---

## ❓ FAQ

**Q: Can GeCoin work with custom VLMs?**
A: Yes! GeCoin is designed to be model-agnostic. You can adapt it to any VLM that produces feature embeddings.

**Q: How much computational overhead does GeCoin add?**
A: GeCoin adds minimal overhead (~2-5% inference time) since null-space projections are computed offline and cached.

**Q: Can I use GeCoin without LLM-generated knowledge?**
A: Absolutely! GeCoin also works with manual hierarchies, WordNet, or any structured knowledge source.

**Q: Is GeCoin suitable for real-time applications?**
A: Yes, once features are pre-computed, GeCoin operates at the same speed as baseline detectors.

---

<p align="center">
  <strong>🌟 Star this repo if you find it helpful! 🌟</strong>
</p>


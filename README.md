# MetaUAS

Unofficial PyTorch implementation of [MetaUAS: Universal Anomaly Segmentation with One-Prompt Meta-Learning](https://arxiv.org/abs/2505.09265) (NeurIPS 2024), strictly preserving the original network architecture (`EfficientNet-B4` frozen encoder + `UNet` decoder + 3-layer Soft Alignment, `22.1M` total / `4.58M` learnable parameters) and pure binary cross-entropy objective (Eq. 7), comprehensively evaluated across all four official benchmarks (**MVTec-AD**, **VisA**, **GoodsAD**, and **Real-IAD**).

## 🖼️ Framework

![MetaUAS Framework](https://raw.githubusercontent.com/gaobb/MetaUAS/main/images/MetaUAS_Framework.jpg)

## 🚀 Usage

### 1. 🔧 COCO Data Preprocessing

Install [LaMa](https://github.com/advimman/lama) and download the pretrained `big-lama` weights:

```bash
git clone https://github.com/advimman/lama.git
pip install -r lama/requirements.txt

curl -LJO https://huggingface.co/smartywu/big-lama/resolve/main/big-lama.zip
unzip big-lama.zip -d lama/big-lama/
```

Prepare MS-COCO `train2017` images/annotations and DTD textures, then generate the high-fidelity `refine=True` multi-instance `coco-inpainted` dataset (~62K images, ~103K variants):

```bash
# Expected structure:
# /path/to/coco/train2017/   # COCO train images
# /path/to/coco/annotations/ # instances_train2017.json
# /path/to/dtd/images/       # DTD texture images (*/*.jpg)

DATA_DIR=/path/to/coco \
OUT_CYWS=/path/to/coco-inpainted/train \
LAMA_REPO_DIR=/path/to/lama \
TARGET_IMAGES=62000 \
REFINE=1 \
PRIORITIZE_MULTI_INSTANCE=1 \
bash scripts/run_generate_cyws_dataset.sh

# Optional: audit quality of the generated CYWS dataset
python dataset/inpaint_quality.py --cyws-root /path/to/coco-inpainted/train --min-quality-score 85.0
```

> Alternatively, you can download the pre-generated dataset from [CYWS](https://thor.robots.ox.ac.uk/~vgg/data/cyws/coco-inpainted.tar).

### 2. 🔥 Training

Single-stage 30-epoch One-Prompt Episodic Meta-Learning from scratch (`Global BS = 128`, `AdamW lr = 1e-4, wd = 0.0005`, pure Eq. 7 `BCELoss`):

```bash
pip install -r requirements.txt

# Train 256x256 model (4x GPU, BS=32/GPU -> Global BS=128, 30 epochs)
CI_ROOT=/path/to/coco-inpainted/train \
COCO_IMG=/path/to/coco/train2017 \
DTD=/path/to/dtd/images \
MVTEC_ROOT=/path/to/mvtec_ad \
bash scripts/train_on_4gpu.sh

# Train native 512x512 model (4x GPU, BS=32/GPU -> Global BS=128, 30 epochs)
TARGET_SIZE=512 \
CI_ROOT=/path/to/coco-inpainted/train \
COCO_IMG=/path/to/coco/train2017 \
DTD=/path/to/dtd/images \
MVTEC_ROOT=/path/to/mvtec_ad \
bash scripts/train_on_4gpu.sh
```

> Supported meta-learning strategies via `META_STRATEGY`: `reptile` (default, best overall), `fomaml`, `episodic`, and `pair`.

### 3. 📈 Evaluation

Two official evaluation modes are supported:
- **MetaUAS (`--mode oneprompt`)**: one random normal sample per class as prompt, averaged over 5 seeds (`1, 3, 5, 7, 9`)
- **MetaUAS\* (`--mode topk --top-k 1`)**: per-image top-1 most similar normal sample as prompt

```bash
# Download pretrained checkpoints
mkdir -p checkpoints
wget -P checkpoints https://github.com/DeLunnLi/MetaUAS/releases/download/v2.0/metauas-256.pth
wget -P checkpoints https://github.com/DeLunnLi/MetaUAS/releases/download/v2.0/metauas-512.pth

CKPT_256=checkpoints/metauas-256.pth \
CKPT_512=checkpoints/metauas-512.pth \
MVTEC_ROOT=/path/to/mvtec_ad \
VISA_ROOT=/path/to/visa \
GOODSAD_ROOT=/path/to/GoodsAD \
bash scripts/run_eval_mvtec.sh
```

## 📊 Performance & Checkpoints

> Single-stage 30-epoch training on 4× NVIDIA A100-80GB (`Global BS = 128`, `AdamW lr = 1e-4`, `weight_decay = 5e-4`, pure `BCELoss`). Exact original model complexity: **`22.13M` total (`4.58M` learnable) parameters**, **`2.12 ms/img` @ `256×256`** and **`7.96 ms/img` @ `512×512`** (`BS = 32`, A100).

### Summary Comparison vs. NeurIPS'24 Paper & Prior Baseline

| Dataset (Size) | Method / Version | Mode | I-ROC | I-PR | I-F1<sub>max</sub> | P-ROC | P-PR | P-F1<sub>max</sub> | P-PRO |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MVTec-AD** (`256×256`) | Prior Unofficial Baseline (`50ep`) | MetaUAS (5-seed) | 89.1±1.1 | 94.5±1.0 | 92.1±0.6 | 95.1±0.2 | 54.8±0.9 | 53.4±0.6 | 83.8±0.6 |
| **MVTec-AD** (`256×256`) | NeurIPS'24 Paper (`30ep`) | MetaUAS (5-seed) | 90.7±0.7 | 95.7±0.6 | 92.5±0.3 | 94.6±0.2 | 59.3±1.4 | 57.5±1.1 | 82.6±0.6 |
| **MVTec-AD** (`256×256`) | **Ours (`metauas-256`, `30ep`)** | **MetaUAS (5-seed)** | **90.9±1.2** | **95.9±0.6** | **92.7±0.6** | **95.5±0.3** | **60.7±1.6** | **59.4±1.1** | **87.8±0.6** |
| **MVTec-AD** (`256×256`) | NeurIPS'24 Paper (`30ep`) | MetaUAS\* (top-1) | 94.2 | 97.6 | 93.9 | 95.3 | 63.7 | 61.6 | 83.1 |
| **MVTec-AD** (`256×256`) | **Ours (`metauas-256`, `30ep`)** | **MetaUAS\* (top-1)** | 93.2 | 97.0 | 93.7 | **96.4** | **64.8** | **62.6** | **90.0** |
| **MVTec-AD** (`512×512`) | NeurIPS'24 Paper Table 2 (`30ep`) | MetaUAS (5-seed) | 90.4±1.8 | - | - | 92.9±0.4 | 57.2±1.9 | - | - |
| **MVTec-AD** (`512×512`) | **Ours (`metauas-512`, `30ep`)** | **MetaUAS (5-seed)** | 89.7±1.4 | 95.1±0.7 | 91.9±0.4 | **95.5±0.2** | **60.5±1.3** | 59.5±0.9 | 88.0±0.5 |
| **MVTec-AD** (`512×512`) | NeurIPS'24 Paper Table 2 (`30ep`) | MetaUAS\* (top-1) | 93.2 | - | - | 93.3 | 59.8 | - | - |
| **MVTec-AD** (`512×512`) | **Ours (`metauas-512`, `30ep`)** | **MetaUAS\* (top-1)** | **93.5** | 96.9 | 92.9 | **96.0** | **65.5** | 63.3 | 89.9 |
| **VisA** (`256×256`) | Prior Unofficial Baseline (`50ep`) | MetaUAS (5-seed) | 78.2±2.0 | 81.5±1.5 | 80.2±1.0 | 95.3±0.5 | 37.0±0.9 | 40.5±0.6 | 70.3±1.5 |
| **VisA** (`256×256`) | **Ours (`metauas-256`, `30ep`)** | **MetaUAS (5-seed)** | 77.4±1.3 | 81.0±1.1 | 79.1±0.9 | **95.7±0.9** | **43.0±0.6** | **45.3±0.7** | **80.1±1.3** |
| **VisA** (`512×512`) | NeurIPS'24 Paper (`30ep`) | MetaUAS (5-seed) | 81.2±1.7 | 84.5±1.4 | 80.2±0.7 | 92.2±0.7 | 42.7±0.8 | 44.7±0.6 | 60.4±1.5 |
| **VisA** (`512×512`) | **Ours (`metauas-512`, `30ep`)** | **MetaUAS (5-seed)** | **82.3±0.8** | **84.5±0.9** | **81.5±0.5** | **96.5±0.4** | **45.2±0.6** | **47.1±0.7** | **82.8±1.2** |
| **VisA** (`512×512`) | NeurIPS'24 Paper (`30ep`) | MetaUAS\* (top-1) | 83.4 | 85.7 | 81.3 | 92.0 | 43.9 | 45.6 | 57.3 |
| **VisA** (`512×512`) | **Ours (`metauas-512`, `30ep`)** | **MetaUAS\* (top-1)** | **84.1** | 85.4 | **82.3** | **96.7** | **45.9** | **47.6** | **84.5** |
| **GoodsAD** (`256×256`) | **Ours (`metauas-256`, `30ep`)** | **MetaUAS (5-seed)** | 51.8±1.2 | 57.1±0.6 | 71.3±0.0 | 87.0±0.6 | 6.3±0.3 | 12.1±0.4 | 51.1±1.6 |
| **GoodsAD** (`256×256`) | **Ours (`metauas-256`, `30ep`)** | **MetaUAS\* (top-1)** | 86.3 | 88.2 | 83.1 | **97.4** | 49.8 | 53.4 | **86.4** |
| **GoodsAD** (`512×512`) | NeurIPS'24 Paper (`30ep`) | MetaUAS (5-seed) | 54.5±1.0 | 58.5±0.4 | 71.5±0.1 | 88.5±0.6 | 8.6±0.7 | 14.0±0.7 | 59.0±1.3 |
| **GoodsAD** (`512×512`) | **Ours (`metauas-512`, `30ep`)** | **MetaUAS (5-seed)** | 48.5±1.4 | 54.7±1.2 | 71.3±0.0 | 86.9±0.6 | 6.5±0.3 | 12.2±0.3 | 50.4±0.8 |
| **GoodsAD** (`512×512`) | NeurIPS'24 Paper (`30ep`) | MetaUAS\* (top-1) | 90.1 | 91.7 | 85.7 | 97.4 | 53.7 | 55.5 | 70.8 |
| **GoodsAD** (`512×512`) | **Ours (`metauas-512`, `30ep`)** | **MetaUAS\* (top-1)** | 88.8 | 89.8 | 85.6 | **97.6** | 48.8 | 51.9 | **87.1** |
| **Real-IAD** (`30 cats`) | Official `gaobb/MetaUAS` (1-shot) | MetaUAS (5-seed) | 80.0±0.4 | 77.9±0.4 | 72.4±0.4 | 95.6±0.2 | 36.6±1.1 | 39.7±1.0 | 83.5±0.7 |
| **Real-IAD** (`256×256`) | **Ours (`metauas-256`, `30ep`)** | **MetaUAS (5-seed)** | **81.5±0.3** | **79.9±0.4** | **75.8±0.2** | **97.5±0.1** | **47.1±0.6** | **48.9±0.6** | **85.4±0.4** |
| **Real-IAD** (`512×512`) | **Ours (`metauas-512`, `30ep`)** | **MetaUAS (5-seed)** | **83.2±0.3** | **82.0±0.2** | **77.0±0.1** | **97.9±0.1** | **49.6±0.9** | **50.4±0.8** | **90.0±0.4** |

### Per-Class Results — MVTec-AD (`256×256`)

<div align="center">

<table style="border-collapse: collapse; border-top: 1px solid #fff; border-bottom: 1px solid #fff;">
<thead>
<tr>
<th rowspan="2">Methods</th>
<th rowspan="2">Categories</th>
<th colspan="3" style="text-align: center;">Anomaly Classification</th>
<th colspan="4" style="text-align: center;">Anomaly Segmentation</th>
</tr>
<tr>
<th>I-ROC</th>
<th>I-PR</th>
<th>I-F1<sub>max</sub></th>
<th>P-ROC</th>
<th>P-PR</th>
<th>P-F1<sub>max</sub></th>
<th>P-PRO</th>
</tr>
</thead>
<tbody>
<tr>
<td rowspan="15">MetaUAS<br/>(5-seed)</td>
<td>bottle</td>
<td>99.8±0.2</td><td>99.9±0.1</td><td>98.9±0.8</td><td>99.1±0.1</td><td>91.4±0.7</td><td>83.7±1.2</td><td>95.5±0.7</td>
</tr>
<tr><td>cable</td><td>86.5±5.0</td><td>92.6±3.5</td><td>84.8±3.8</td><td>94.2±0.7</td><td>65.5±5.8</td><td>64.4±4.2</td><td>86.0±1.8</td></tr>
<tr><td>capsule</td><td>69.7±6.3</td><td>90.9±2.9</td><td>91.1±0.4</td><td>95.8±0.5</td><td>26.7±3.7</td><td>37.8±1.8</td><td>79.9±1.8</td></tr>
<tr><td>carpet</td><td>99.6±0.2</td><td>99.9±0.1</td><td>98.6±0.4</td><td>98.6±0.1</td><td>79.8±0.5</td><td>72.6±0.3</td><td>96.4±0.2</td></tr>
<tr><td>grid</td><td>96.2±2.8</td><td>98.7±1.0</td><td>95.2±2.5</td><td>94.8±0.8</td><td>34.6±2.9</td><td>41.9±2.2</td><td>86.0±1.8</td></tr>
<tr><td>hazelnut</td><td>90.8±8.2</td><td>94.2±5.1</td><td>91.2±5.3</td><td>98.4±0.8</td><td>66.4±18.0</td><td>64.0±12.1</td><td>83.6±3.3</td></tr>
<tr><td>leather</td><td>100.0±0.0</td><td>100.0±0.0</td><td>100.0±0.0</td><td>99.0±0.6</td><td>66.7±2.2</td><td>61.8±1.6</td><td>98.1±0.2</td></tr>
<tr><td>metal_nut</td><td>98.9±0.9</td><td>99.7±0.2</td><td>98.6±0.5</td><td>96.6±0.8</td><td>75.7±4.0</td><td>72.3±2.8</td><td>93.9±0.2</td></tr>
<tr><td>pill</td><td>92.0±2.1</td><td>98.5±0.4</td><td>93.8±0.9</td><td>96.0±0.8</td><td>71.8±2.3</td><td>66.9±1.0</td><td>92.6±0.6</td></tr>
<tr><td>screw</td><td>67.4±6.4</td><td>87.1±3.4</td><td>85.5±0.3</td><td>94.0±1.2</td><td>22.0±7.5</td><td>27.5±6.7</td><td>75.3±4.0</td></tr>
<tr><td>tile</td><td>96.1±1.0</td><td>98.6±0.3</td><td>94.3±0.9</td><td>94.8±0.9</td><td>83.9±1.5</td><td>80.3±0.4</td><td>90.3±1.1</td></tr>
<tr><td>toothbrush</td><td>94.6±0.8</td><td>98.2±0.3</td><td>94.1±0.9</td><td>99.0±0.1</td><td>69.4±1.9</td><td>66.5±1.5</td><td>89.0±0.5</td></tr>
<tr><td>transistor</td><td>83.4±4.5</td><td>83.3±4.2</td><td>74.1±3.8</td><td>84.9±1.7</td><td>33.7±3.5</td><td>33.0±3.2</td><td>71.1±3.7</td></tr>
<tr><td>wood</td><td>96.5±2.1</td><td>98.5±1.1</td><td>96.0±1.4</td><td>92.9±0.7</td><td>70.9±2.5</td><td>67.7±2.6</td><td>93.6±0.7</td></tr>
<tr><td>zipper</td><td>92.5±5.4</td><td>97.9±1.7</td><td>94.3±2.1</td><td>95.1±1.7</td><td>51.4±5.8</td><td>51.1±5.3</td><td>85.7±3.4</td></tr>
<tr>
<td style="border-bottom: 1px solid #fff;"></td>
<td style="text-align: left; border-bottom: 1px solid #fff;"><b>mean</b></td>
<td style="border-bottom: 1px solid #fff;"><b>90.9±1.2</b></td><td style="border-bottom: 1px solid #fff;"><b>95.9±0.6</b></td><td style="border-bottom: 1px solid #fff;"><b>92.7±0.6</b></td><td style="border-bottom: 1px solid #fff;"><b>95.5±0.3</b></td><td style="border-bottom: 1px solid #fff;"><b>60.7±1.6</b></td><td style="border-bottom: 1px solid #fff;"><b>59.4±1.1</b></td><td style="border-bottom: 1px solid #fff;"><b>87.8±0.6</b></td>
</tr>
</tbody>
</table>

</div>

<br/>

<div align="center">

<table style="border-collapse: collapse; border-top: 1px solid #fff; border-bottom: 1px solid #fff;">
<thead>
<tr>
<th rowspan="2">Methods</th>
<th rowspan="2">Categories</th>
<th colspan="3" style="text-align: center;">Anomaly Classification</th>
<th colspan="4" style="text-align: center;">Anomaly Segmentation</th>
</tr>
<tr>
<th>I-ROC</th>
<th>I-PR</th>
<th>I-F1<sub>max</sub></th>
<th>P-ROC</th>
<th>P-PR</th>
<th>P-F1<sub>max</sub></th>
<th>P-PRO</th>
</tr>
</thead>
<tbody>
<tr>
<td rowspan="15">MetaUAS*<br/>(top-1)</td>
<td>bottle</td>
<td>99.9</td><td>100.0</td><td>99.2</td><td>99.1</td><td>91.4</td><td>83.6</td><td>96.0</td>
</tr>
<tr><td>cable</td><td>90.6</td><td>95.5</td><td>88.6</td><td>95.7</td><td>67.4</td><td>65.4</td><td>88.7</td></tr>
<tr><td>capsule</td><td>84.7</td><td>96.4</td><td>91.5</td><td>97.6</td><td>46.0</td><td>52.3</td><td>86.2</td></tr>
<tr><td>carpet</td><td>98.4</td><td>99.5</td><td>97.8</td><td>98.4</td><td>79.1</td><td>72.2</td><td>95.7</td></tr>
<tr><td>grid</td><td>98.2</td><td>99.4</td><td>96.4</td><td>96.3</td><td>39.8</td><td>44.2</td><td>91.0</td></tr>
<tr><td>hazelnut</td><td>98.1</td><td>98.7</td><td>97.2</td><td>99.2</td><td>80.7</td><td>76.3</td><td>85.1</td></tr>
<tr><td>leather</td><td>100.0</td><td>100.0</td><td>100.0</td><td>99.1</td><td>68.3</td><td>62.9</td><td>98.2</td></tr>
<tr><td>metal_nut</td><td>99.2</td><td>99.8</td><td>98.9</td><td>97.8</td><td>83.3</td><td>78.3</td><td>94.1</td></tr>
<tr><td>pill</td><td>94.2</td><td>98.9</td><td>95.2</td><td>95.1</td><td>67.4</td><td>62.9</td><td>91.1</td></tr>
<tr><td>screw</td><td>69.0</td><td>87.4</td><td>85.4</td><td>95.9</td><td>28.3</td><td>31.8</td><td>79.8</td></tr>
<tr><td>tile</td><td>96.5</td><td>98.8</td><td>94.0</td><td>96.0</td><td>86.5</td><td>81.2</td><td>92.5</td></tr>
<tr><td>toothbrush</td><td>95.0</td><td>98.2</td><td>93.5</td><td>99.4</td><td>74.9</td><td>73.0</td><td>91.4</td></tr>
<tr><td>transistor</td><td>88.7</td><td>85.9</td><td>80.0</td><td>89.1</td><td>38.6</td><td>37.9</td><td>81.4</td></tr>
<tr><td>wood</td><td>97.2</td><td>99.2</td><td>95.0</td><td>92.5</td><td>70.8</td><td>67.5</td><td>93.7</td></tr>
<tr><td>zipper</td><td>88.6</td><td>96.7</td><td>91.9</td><td>94.6</td><td>49.5</td><td>49.0</td><td>85.1</td></tr>
<tr>
<td style="border-bottom: 1px solid #fff;"></td>
<td style="text-align: left; border-bottom: 1px solid #fff;"><b>mean</b></td>
<td style="border-bottom: 1px solid #fff;"><b>93.2</b></td><td style="border-bottom: 1px solid #fff;"><b>97.0</b></td><td style="border-bottom: 1px solid #fff;"><b>93.7</b></td><td style="border-bottom: 1px solid #fff;"><b>96.4</b></td><td style="border-bottom: 1px solid #fff;"><b>64.8</b></td><td style="border-bottom: 1px solid #fff;"><b>62.6</b></td><td style="border-bottom: 1px solid #fff;"><b>90.0</b></td>
</tr>
</tbody>
</table>

</div>

### Per-Class Results — VisA (`512×512`)

<div align="center">

<table style="border-collapse: collapse; border-top: 1px solid #fff; border-bottom: 1px solid #fff;">
<thead>
<tr>
<th rowspan="2">Methods</th>
<th rowspan="2">Categories</th>
<th colspan="3" style="text-align: center;">Anomaly Classification</th>
<th colspan="4" style="text-align: center;">Anomaly Segmentation</th>
</tr>
<tr>
<th>I-ROC</th>
<th>I-PR</th>
<th>I-F1<sub>max</sub></th>
<th>P-ROC</th>
<th>P-PR</th>
<th>P-F1<sub>max</sub></th>
<th>P-PRO</th>
</tr>
</thead>
<tbody>
<tr>
<td rowspan="12">MetaUAS<br/>(5-seed)</td>
<td>candle</td>
<td>89.4±1.9</td><td>91.4±1.5</td><td>82.2±1.4</td><td>99.2±0.2</td><td>56.4±2.6</td><td>60.4±1.6</td><td>96.2±0.3</td>
</tr>
<tr><td>capsules</td><td>82.1±1.9</td><td>89.1±1.2</td><td>82.1±0.7</td><td>98.2±0.3</td><td>46.8±2.0</td><td>49.0±1.1</td><td>76.7±2.7</td></tr>
<tr><td>cashew</td><td>82.6±4.2</td><td>91.3±2.1</td><td>84.3±2.3</td><td>96.2±1.0</td><td>64.4±5.8</td><td>60.4±4.7</td><td>83.7±2.8</td></tr>
<tr><td>chewinggum</td><td>96.7±1.0</td><td>98.5±0.5</td><td>94.1±1.3</td><td>99.6±0.1</td><td>89.9±0.6</td><td>83.4±0.6</td><td>87.2±0.8</td></tr>
<tr><td>fryum</td><td>89.6±1.5</td><td>94.6±0.7</td><td>88.4±1.7</td><td>92.0±0.8</td><td>37.9±2.5</td><td>40.9±2.3</td><td>76.0±1.6</td></tr>
<tr><td>macaroni1</td><td>77.7±2.4</td><td>76.3±3.1</td><td>75.8±0.9</td><td>91.0±2.5</td><td>6.1±1.7</td><td>14.3±2.3</td><td>74.4±5.3</td></tr>
<tr><td>macaroni2</td><td>62.5±7.0</td><td>63.4±7.1</td><td>68.7±2.1</td><td>94.6±2.1</td><td>7.4±3.7</td><td>14.9±6.1</td><td>79.6±8.0</td></tr>
<tr><td>pcb1</td><td>81.5±6.6</td><td>82.7±4.0</td><td>76.7±5.8</td><td>98.7±0.2</td><td>74.7±7.7</td><td>71.0±7.1</td><td>83.1±4.1</td></tr>
<tr><td>pcb2</td><td>62.3±7.4</td><td>60.4±9.6</td><td>70.1±1.2</td><td>94.7±0.4</td><td>14.3±4.9</td><td>24.3±4.8</td><td>76.5±2.6</td></tr>
<tr><td>pcb3</td><td>71.1±3.2</td><td>73.3±3.4</td><td>70.8±2.1</td><td>96.5±0.5</td><td>34.8±4.5</td><td>38.5±4.2</td><td>77.1±1.7</td></tr>
<tr><td>pcb4</td><td>95.3±1.3</td><td>95.1±1.1</td><td>90.5±1.6</td><td>98.0±0.2</td><td>37.4±1.8</td><td>41.8±1.8</td><td>87.2±1.9</td></tr>
<tr><td>pipe_fryum</td><td>96.4±2.6</td><td>98.0±1.3</td><td>94.7±2.1</td><td>99.1±0.1</td><td>72.0±1.8</td><td>66.3±1.3</td><td>95.9±0.8</td></tr>
<tr>
<td style="border-bottom: 1px solid #fff;"></td>
<td style="text-align: left; border-bottom: 1px solid #fff;"><b>mean</b></td>
<td style="border-bottom: 1px solid #fff;"><b>82.3±0.8</b></td><td style="border-bottom: 1px solid #fff;"><b>84.5±0.9</b></td><td style="border-bottom: 1px solid #fff;"><b>81.5±0.5</b></td><td style="border-bottom: 1px solid #fff;"><b>96.5±0.4</b></td><td style="border-bottom: 1px solid #fff;"><b>45.2±0.6</b></td><td style="border-bottom: 1px solid #fff;"><b>47.1±0.7</b></td><td style="border-bottom: 1px solid #fff;"><b>82.8±1.2</b></td>
</tr>
</tbody>
</table>

</div>

<br/>

<div align="center">

<table style="border-collapse: collapse; border-top: 1px solid #fff; border-bottom: 1px solid #fff;">
<thead>
<tr>
<th rowspan="2">Methods</th>
<th rowspan="2">Categories</th>
<th colspan="3" style="text-align: center;">Anomaly Classification</th>
<th colspan="4" style="text-align: center;">Anomaly Segmentation</th>
</tr>
<tr>
<th>I-ROC</th>
<th>I-PR</th>
<th>I-F1<sub>max</sub></th>
<th>P-ROC</th>
<th>P-PR</th>
<th>P-F1<sub>max</sub></th>
<th>P-PRO</th>
</tr>
</thead>
<tbody>
<tr>
<td rowspan="12">MetaUAS*<br/>(top-1)</td>
<td>candle</td>
<td>88.5</td><td>90.4</td><td>80.8</td><td>99.0</td><td>56.3</td><td>62.0</td><td>94.4</td>
</tr>
<tr><td>capsules</td><td>85.3</td><td>91.0</td><td>84.4</td><td>98.7</td><td>55.0</td><td>53.9</td><td>83.7</td></tr>
<tr><td>cashew</td><td>89.4</td><td>94.8</td><td>88.9</td><td>95.3</td><td>62.1</td><td>58.4</td><td>84.7</td></tr>
<tr><td>chewinggum</td><td>96.9</td><td>98.7</td><td>94.3</td><td>99.4</td><td>89.9</td><td>83.8</td><td>85.0</td></tr>
<tr><td>fryum</td><td>89.0</td><td>94.2</td><td>88.3</td><td>91.3</td><td>35.1</td><td>37.7</td><td>70.7</td></tr>
<tr><td>macaroni1</td><td>80.6</td><td>80.4</td><td>76.0</td><td>94.0</td><td>3.7</td><td>11.3</td><td>83.4</td></tr>
<tr><td>macaroni2</td><td>61.6</td><td>60.3</td><td>67.6</td><td>94.7</td><td>5.7</td><td>15.6</td><td>82.5</td></tr>
<tr><td>pcb1</td><td>83.3</td><td>83.9</td><td>79.0</td><td>99.1</td><td>83.6</td><td>78.1</td><td>89.5</td></tr>
<tr><td>pcb2</td><td>65.5</td><td>60.5</td><td>70.4</td><td>95.8</td><td>16.3</td><td>28.2</td><td>77.7</td></tr>
<tr><td>pcb3</td><td>77.8</td><td>78.8</td><td>73.8</td><td>97.0</td><td>38.2</td><td>41.0</td><td>80.5</td></tr>
<tr><td>pcb4</td><td>94.1</td><td>94.1</td><td>86.8</td><td>97.6</td><td>36.5</td><td>40.1</td><td>86.2</td></tr>
<tr><td>pipe_fryum</td><td>97.3</td><td>98.2</td><td>97.0</td><td>98.9</td><td>67.6</td><td>61.4</td><td>96.2</td></tr>
<tr>
<td style="border-bottom: 1px solid #fff;"></td>
<td style="text-align: left; border-bottom: 1px solid #fff;"><b>mean</b></td>
<td style="border-bottom: 1px solid #fff;"><b>84.1</b></td><td style="border-bottom: 1px solid #fff;"><b>85.4</b></td><td style="border-bottom: 1px solid #fff;"><b>82.3</b></td><td style="border-bottom: 1px solid #fff;"><b>96.7</b></td><td style="border-bottom: 1px solid #fff;"><b>45.9</b></td><td style="border-bottom: 1px solid #fff;"><b>47.6</b></td><td style="border-bottom: 1px solid #fff;"><b>84.5</b></td>
</tr>
</tbody>
</table>

</div>

### Per-Class Results — GoodsAD (`512×512`)

<div align="center">

<table style="border-collapse: collapse; border-top: 1px solid #fff; border-bottom: 1px solid #fff;">
<thead>
<tr>
<th rowspan="2">Methods</th>
<th rowspan="2">Categories</th>
<th colspan="3" style="text-align: center;">Anomaly Classification</th>
<th colspan="4" style="text-align: center;">Anomaly Segmentation</th>
</tr>
<tr>
<th>I-ROC</th>
<th>I-PR</th>
<th>I-F1<sub>max</sub></th>
<th>P-ROC</th>
<th>P-PR</th>
<th>P-F1<sub>max</sub></th>
<th>P-PRO</th>
</tr>
</thead>
<tbody>
<tr>
<td rowspan="6">MetaUAS<br/>(5-seed)</td>
<td>cigarette_box</td>
<td>41.6±3.3</td><td>51.4±2.2</td><td>73.2±0.2</td><td>81.8±2.0</td><td>9.6±1.3</td><td>19.8±1.2</td><td>37.7±6.2</td>
</tr>
<tr><td>drink_bottle</td><td>55.1±1.9</td><td>58.6±2.5</td><td>70.6±0.1</td><td>92.3±0.5</td><td>7.6±0.8</td><td>13.5±1.1</td><td>64.0±0.8</td></tr>
<tr><td>drink_can</td><td>48.2±2.3</td><td>49.8±2.2</td><td>66.8±0.1</td><td>87.2±1.1</td><td>8.0±0.9</td><td>14.7±1.1</td><td>55.2±2.8</td></tr>
<tr><td>food_bottle</td><td>48.6±1.6</td><td>59.2±0.8</td><td>74.9±0.0</td><td>89.8±0.7</td><td>8.0±0.9</td><td>13.9±1.6</td><td>54.2±2.1</td></tr>
<tr><td>food_box</td><td>51.0±2.2</td><td>63.5±1.6</td><td>77.6±0.1</td><td>85.0±0.9</td><td>3.9±0.4</td><td>7.8±0.3</td><td>49.4±1.8</td></tr>
<tr><td>food_package</td><td>46.6±2.8</td><td>45.5±2.7</td><td>64.7±0.2</td><td>85.4±1.3</td><td>1.9±0.4</td><td>3.8±0.6</td><td>41.7±2.5</td></tr>
<tr>
<td style="border-bottom: 1px solid #fff;"></td>
<td style="text-align: left; border-bottom: 1px solid #fff;"><b>mean</b></td>
<td style="border-bottom: 1px solid #fff;"><b>48.5±1.4</b></td><td style="border-bottom: 1px solid #fff;"><b>54.7±1.2</b></td><td style="border-bottom: 1px solid #fff;"><b>71.3±0.0</b></td><td style="border-bottom: 1px solid #fff;"><b>86.9±0.6</b></td><td style="border-bottom: 1px solid #fff;"><b>6.5±0.3</b></td><td style="border-bottom: 1px solid #fff;"><b>12.2±0.3</b></td><td style="border-bottom: 1px solid #fff;"><b>50.4±0.8</b></td>
</tr>
</tbody>
</table>

</div>

<br/>

<div align="center">

<table style="border-collapse: collapse; border-top: 1px solid #fff; border-bottom: 1px solid #fff;">
<thead>
<tr>
<th rowspan="2">Methods</th>
<th rowspan="2">Categories</th>
<th colspan="3" style="text-align: center;">Anomaly Classification</th>
<th colspan="4" style="text-align: center;">Anomaly Segmentation</th>
</tr>
<tr>
<th>I-ROC</th>
<th>I-PR</th>
<th>I-F1<sub>max</sub></th>
<th>P-ROC</th>
<th>P-PR</th>
<th>P-F1<sub>max</sub></th>
<th>P-PRO</th>
</tr>
</thead>
<tbody>
<tr>
<td rowspan="6">MetaUAS*<br/>(top-1)</td>
<td>cigarette_box</td>
<td>93.2</td><td>94.1</td><td>90.2</td><td>98.0</td><td>66.1</td><td>68.3</td><td>93.4</td>
</tr>
<tr><td>drink_bottle</td><td>83.2</td><td>85.5</td><td>80.2</td><td>98.8</td><td>63.4</td><td>60.0</td><td>86.2</td></tr>
<tr><td>drink_can</td><td>98.4</td><td>98.2</td><td>95.1</td><td>95.3</td><td>43.9</td><td>52.1</td><td>85.5</td></tr>
<tr><td>food_bottle</td><td>89.9</td><td>93.0</td><td>86.5</td><td>97.9</td><td>47.4</td><td>50.8</td><td>90.2</td></tr>
<tr><td>food_box</td><td>86.4</td><td>89.4</td><td>86.0</td><td>97.9</td><td>47.5</td><td>49.9</td><td>86.1</td></tr>
<tr><td>food_package</td><td>81.6</td><td>78.8</td><td>75.7</td><td>97.4</td><td>24.6</td><td>30.5</td><td>81.0</td></tr>
<tr>
<td style="border-bottom: 1px solid #fff;"></td>
<td style="text-align: left; border-bottom: 1px solid #fff;"><b>mean</b></td>
<td style="border-bottom: 1px solid #fff;"><b>88.8</b></td><td style="border-bottom: 1px solid #fff;"><b>89.8</b></td><td style="border-bottom: 1px solid #fff;"><b>85.6</b></td><td style="border-bottom: 1px solid #fff;"><b>97.6</b></td><td style="border-bottom: 1px solid #fff;"><b>48.8</b></td><td style="border-bottom: 1px solid #fff;"><b>51.9</b></td><td style="border-bottom: 1px solid #fff;"><b>87.1</b></td>
</tr>
</tbody>
</table>

</div>

### Pretrained Checkpoints

- **MetaUAS-256 (`metauas-256.pth`)**: [GitHub Release v2.0](https://github.com/DeLunnLi/MetaUAS/releases/download/v2.0/metauas-256.pth) — MVTec-AD `90.9 / 95.9 / 92.7 / 95.5 / 60.7 / 59.4 / 87.8`, Real-IAD `81.5 / 47.1 / 85.4`
- **MetaUAS-512 (`metauas-512.pth`)**: [GitHub Release v2.0](https://github.com/DeLunnLi/MetaUAS/releases/download/v2.0/metauas-512.pth) — VisA `82.3 / 84.5 / 81.5 / 96.5 / 45.2 / 47.1 / 82.8`, GoodsAD\* `88.8 / 97.6 / 87.1`, Real-IAD `83.2 / 49.6 / 90.0`

---

## ✨ Updates & Key Improvements

Compared to the initial unofficial baseline (`89.1 I-ROC / 54.8 P-PR` on MVTec-AD @ `50 epochs`), this release introduces the following minimal, paper-faithful upgrades while keeping the **original `gaobb/MetaUAS` network architecture (`4,582,722` learnable params) and inference graph 100% unchanged**:

1. **True One-Prompt Episodic Meta-Learning (`train/train_meta_episodic.py`, `dataset/meta_episode_dataset.py`)**
   - Replaced flat i.i.d. pair training with shared-prompt dual-task episodes `(p_sup, q_obj, q_loc[, q_norm])` that encode the normal prompt once (`encode_image`) and optimize via symmetric **Reptile** (default) or **FOMAML** inner-loop adaptation under **pure Eq. (7) `nn.BCELoss()`** and Appendix A optimization (`30 epochs`, `Global BS = 128`, `AdamW lr = 1e-4, wd = 0.0005`).
   - Consolidated all training into a single minimal trainer and single launch script (`scripts/train_meta_4gpu.sh` / `scripts/train_on_4gpu.sh`) supporting both `256×256` and native `512×512`.

2. **Frozen Encoder `.eval()` Lock & Decoder BN Protection (`module/Metauas.py`, `train/train_meta_episodic.py`)**
   - Fixed a critical PyTorch `.train()` bug where the frozen ImageNet `EfficientNet-B4` encoder was accidentally switched into training mode each epoch—eliminating stochastic `DropConnect (p=0.2)` noise between prompt/query views and preventing `BatchNorm2d` running-stat drift across all 96 encoder BN layers (`lock_encoder_bn=True`).
   - Added decoder `BatchNorm2d` buffer snapshot/restore around inner-loop $\theta_1$ steps so running statistics strictly track outer parameters $\theta_0$.
   - Added a single training-only scalar regularizer (`--feat-drop-p 0.10`) applied solely to coarse semantic alignment stages (`8×8`, `16×16`) while leaving the fine `32×32` stage untouched—matching real inter-instance normal variation (`cos ≈ 0.86–0.90`) with zero inference overhead.

3. **High-Resolution Anti-Aliased Pre-Affine Data Pipeline (`dataset/coco_inpainted_dataset.py`)**
   - Applies geometric `RandomAffine` warping at `pre_affine_size=448` (`576` for `512×512`) before anti-aliased (`antialias=True`) downsampling to the target resolution, eliminating zoom-in bilinear blur and substantially lifting pixel `P-PR` (`+5.9%` over prior baseline) and `P-PRO`.
   - Unified clean augmentation defaults (`±30° / 20% ±180°`, `translate=0.15`, `scale=0.85~1.30`, `hflip=0.5`, `jitter=0.10`, `normal_query_weight=0.05`).

4. **High-Fidelity `refine=True` Multi-Instance CYWS Synthesis & Quality Audit (`dataset/pre_process_coco.py`, `dataset/inpaint_quality.py`)**
   - Generates ~62K multi-instance scenes (~103K variants) with cached 2-scale Big-LaMa refinement, tight `9px` dilation + `2px` protected feathering (bit-exact original background outside the mask), and automated Lab ΔE / seam / sharpness quality gating (`mean quality ≈ 98.0 / 100`).

5. **Fast Evaluation & Full Official Benchmark Support (`eval/eval_mvtec.py`, `scripts/run_eval_mvtec.sh`, `eval/GoodsAD/`)**
   - Vectorized `compute_pro_multi_image` via `np.searchsorted` (~50× faster AUPRO evaluation with identical numerical output), added native `--dataset goodsad` support with official JSON metadata, and aligned evaluation defaults with the paper's 5-seed protocol (`1,3,5,7,9`) across MVTec-AD (`256`), VisA (`512`), GoodsAD (`512`), and Real-IAD (`256 / 512`).

---

## 🙏 Acknowledgements

We reference code from [MetaUAS](https://github.com/gaobb/MetaUAS), [LaMa](https://github.com/advimman/lama), and [CYWS](https://github.com/ragavsachdeva/The-Change-You-Want-to-See).

## 🤝 Contributing

- ⭐ If you find this project useful, a star would be greatly appreciated
- 🐛 Report bugs or ask questions via [Issues](https://github.com/DeLunnLi/MetaUAS/issues)
- 🔀 Fork and submit a PR with your improvements — we'll review and add you to the contributors

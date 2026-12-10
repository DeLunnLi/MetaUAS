# MetaUAS

Unofficial PyTorch implementation of [MetaUAS: Universal Anomaly Segmentation with One-Prompt Meta-Learning](https://arxiv.org/abs/2505.09265).

## 🖼️ Framework

![MetaUAS Framework](https://raw.githubusercontent.com/gaobb/MetaUAS/main/images/MetaUAS_Framework.jpg)

## 🚀 Usage

### 1. 🔧 COCO Data Preprocessing

Install [LaMa](https://github.com/advimman/lama) and download the pretrained model:

```bash
git clone https://github.com/advimman/lama.git
pip install -r lama/requirements.txt

curl -LJO https://huggingface.co/smartywu/big-lama/resolve/main/big-lama.zip
unzip big-lama.zip -d lama/big-lama/
```

Then prepare COCO train2017 images and annotations:

```bash
# Expected structure:
# /path/to/coco/train2017/   # COCO train images
# /path/to/coco/annotations/ # instances_train2017.json

# Generate CYWS coco-inpainted dataset
bash scripts/run_generate_cyws_dataset.sh
```

> Adjust paths in `scripts/run_generate_cyws_dataset.sh` before running.
>
> Alternatively, you can directly download the pre-generated COCO inpainted dataset from [CYWS](https://thor.robots.ox.ac.uk/~vgg/data/cyws/coco-inpainted.tar).

### 2. 🔥 Training

```bash
pip install -r requirements.txt

# 256x256 (default)
bash scripts/train_on_4gpu.sh

# 512x512
TARGET_SIZE=512 bash scripts/train_on_4gpu.sh
```

> Adjust `CI_ROOT`, `COCO_IMG`, `DTD`, `MVTEC_ROOT` in `scripts/train_meta_4gpu.sh` before running.

### 3. 📈 Evaluation

Two evaluation modes are supported:
- **Oneprompt**: one random normal sample per class as prompt, 5-seed averaging (`1, 3, 5, 7, 9`)
- **TopK**: per-image top-k most similar normal samples as prompts

```bash
# Download pretrained checkpoints
mkdir -p checkpoints
wget -P checkpoints https://github.com/DeLunnLi/MetaUAS/releases/download/v2.0/metauas-256.pth
wget -P checkpoints https://github.com/DeLunnLi/MetaUAS/releases/download/v2.0/metauas-512.pth

# Run evaluation strictly at 256x256 with metauas-256.pth
TARGET_SIZE=256 bash scripts/run_eval_mvtec.sh

# Run evaluation strictly at 512x512 with metauas-512.pth
TARGET_SIZE=512 bash scripts/run_eval_mvtec.sh
```

> Adjust `CKPT`, `MVTEC_ROOT`, `VISA_ROOT`, `GOODSAD_ROOT` in `scripts/run_eval_mvtec.sh` before running.

## 📊 Performance & Checkpoints

> Experiments run on 4× NVIDIA A100-80GB, global batch size 128, 30 epochs, AdamW `lr=1e-4`, `weight_decay=0.0005`.

### Summary

> Following the official `gaobb/MetaUAS` evaluation protocol, `metauas-256.pth` is evaluated strictly at `256×256` and `metauas-512.pth` is evaluated strictly at `512×512` across all datasets (the NeurIPS'24 paper reports MVTec at `256×256` and VisA/GoodsAD at `512×512`).

#### `metauas-256.pth` (256×256)

<div align="center">

<table style="border-collapse: collapse; border-top: 1px solid #fff; border-bottom: 1px solid #fff;">
<thead>
<tr>
<th rowspan="2">Datasets</th>
<th rowspan="2">Methods</th>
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
<td rowspan="4"><b>MVTec-AD</b></td>
<td>MetaUAS (Paper, 256)</td>
<td>90.7±0.7</td><td>95.7±0.6</td><td>92.5±0.3</td><td>94.6±0.2</td><td>59.3±1.4</td><td>57.5±1.1</td><td>82.6±0.6</td>
</tr>
<tr>
<td><b>MetaUAS (Ours)</b></td>
<td><b>90.9±1.2</b></td><td><b>95.9±0.6</b></td><td><b>92.7±0.6</b></td><td><b>95.5±0.3</b></td><td><b>60.7±1.6</b></td><td><b>59.4±1.1</b></td><td><b>87.8±0.6</b></td>
</tr>
<tr>
<td>MetaUAS* (Paper, 256)</td>
<td>94.2</td><td>97.6</td><td>93.9</td><td>95.3</td><td>63.7</td><td>61.6</td><td>83.1</td>
</tr>
<tr>
<td><b>MetaUAS* (Ours)</b></td>
<td>93.2</td><td>97.0</td><td>93.7</td><td><b>96.4</b></td><td><b>64.8</b></td><td><b>62.6</b></td><td><b>90.0</b></td>
</tr>
<tr>
<td rowspan="2"><b>VisA</b></td>
<td><b>MetaUAS (Ours)</b></td>
<td>77.4±1.3</td><td>81.0±1.1</td><td>79.1±0.9</td><td>95.7±0.9</td><td>43.0±0.6</td><td>45.3±0.7</td><td>80.1±1.3</td>
</tr>
<tr>
<td><b>MetaUAS* (Ours)</b></td>
<td>78.3</td><td>81.4</td><td>78.6</td><td>97.0</td><td>43.9</td><td>46.0</td><td>82.7</td>
</tr>
<tr>
<td rowspan="2"><b>GoodsAD</b></td>
<td><b>MetaUAS (Ours)</b></td>
<td>51.8±1.2</td><td>57.1±0.6</td><td>71.3±0.0</td><td>87.0±0.6</td><td>6.3±0.3</td><td>12.1±0.4</td><td>51.1±1.6</td>
</tr>
<tr>
<td><b>MetaUAS* (Ours)</b></td>
<td>86.3</td><td>88.2</td><td>83.1</td><td>97.4</td><td>49.8</td><td>53.4</td><td>86.4</td>
</tr>
<tr>
<td rowspan="2" style="border-bottom: 1px solid #fff;"><b>Real-IAD</b><br/>(30 cls)</td>
<td>MetaUAS (Official)</td>
<td>80.0±0.4</td><td>77.9±0.4</td><td>72.4±0.4</td><td>95.6±0.2</td><td>36.6±1.1</td><td>39.7±1.0</td><td>83.5±0.7</td>
</tr>
<tr>
<td style="border-bottom: 1px solid #fff;"><b>MetaUAS (Ours)</b></td>
<td style="border-bottom: 1px solid #fff;"><b>81.5±0.3</b></td><td style="border-bottom: 1px solid #fff;"><b>79.9±0.4</b></td><td style="border-bottom: 1px solid #fff;"><b>75.8±0.2</b></td><td style="border-bottom: 1px solid #fff;"><b>97.5±0.1</b></td><td style="border-bottom: 1px solid #fff;"><b>47.1±0.6</b></td><td style="border-bottom: 1px solid #fff;"><b>48.9±0.6</b></td><td style="border-bottom: 1px solid #fff;"><b>85.4±0.4</b></td>
</tr>
</tbody>
</table>

</div>

#### `metauas-512.pth` (512×512)

<div align="center">

<table style="border-collapse: collapse; border-top: 1px solid #fff; border-bottom: 1px solid #fff;">
<thead>
<tr>
<th rowspan="2">Datasets</th>
<th rowspan="2">Methods</th>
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
<td rowspan="4"><b>MVTec-AD</b></td>
<td>MetaUAS (Paper Table 2, 512)</td>
<td>90.4±1.8</td><td>-</td><td>-</td><td>92.9±0.4</td><td>57.2±1.9</td><td>-</td><td>-</td>
</tr>
<tr>
<td><b>MetaUAS (Ours)</b></td>
<td>89.7±1.4</td><td>95.1±0.7</td><td>91.9±0.4</td><td><b>95.5±0.2</b></td><td><b>60.5±1.3</b></td><td>59.5±0.9</td><td>88.0±0.5</td>
</tr>
<tr>
<td>MetaUAS* (Paper Table 2, 512)</td>
<td>93.2</td><td>-</td><td>-</td><td>93.3</td><td>59.8</td><td>-</td><td>-</td>
</tr>
<tr>
<td><b>MetaUAS* (Ours)</b></td>
<td><b>93.5</b></td><td>96.9</td><td>92.9</td><td><b>96.0</b></td><td><b>65.5</b></td><td>63.3</td><td>89.9</td>
</tr>
<tr>
<td rowspan="4"><b>VisA</b></td>
<td>MetaUAS (Paper, 512)</td>
<td>81.2±1.7</td><td>84.5±1.4</td><td>80.2±0.7</td><td>92.2±0.7</td><td>42.7±0.8</td><td>44.7±0.6</td><td>60.4±1.5</td>
</tr>
<tr>
<td><b>MetaUAS (Ours)</b></td>
<td><b>82.3±0.8</b></td><td><b>84.5±0.9</b></td><td><b>81.5±0.5</b></td><td><b>96.5±0.4</b></td><td><b>45.2±0.6</b></td><td><b>47.1±0.7</b></td><td><b>82.8±1.2</b></td>
</tr>
<tr>
<td>MetaUAS* (Paper, 512)</td>
<td>83.4</td><td>85.7</td><td>81.3</td><td>92.0</td><td>43.9</td><td>45.6</td><td>57.3</td>
</tr>
<tr>
<td><b>MetaUAS* (Ours)</b></td>
<td><b>84.1</b></td><td>85.4</td><td><b>82.3</b></td><td><b>96.7</b></td><td><b>45.9</b></td><td><b>47.6</b></td><td><b>84.5</b></td>
</tr>
<tr>
<td rowspan="4"><b>GoodsAD</b></td>
<td>MetaUAS (Paper, 512)</td>
<td>54.5±1.0</td><td>58.5±0.4</td><td>71.5±0.1</td><td>88.5±0.6</td><td>8.6±0.7</td><td>14.0±0.7</td><td>59.0±1.3</td>
</tr>
<tr>
<td><b>MetaUAS (Ours)</b></td>
<td>48.5±1.4</td><td>54.7±1.2</td><td>71.3±0.0</td><td>86.9±0.6</td><td>6.5±0.3</td><td>12.2±0.3</td><td>50.4±0.8</td>
</tr>
<tr>
<td>MetaUAS* (Paper, 512)</td>
<td>90.1</td><td>91.7</td><td>85.7</td><td>97.4</td><td>53.7</td><td>55.5</td><td>70.8</td>
</tr>
<tr>
<td><b>MetaUAS* (Ours)</b></td>
<td>88.8</td><td>89.8</td><td>85.6</td><td><b>97.6</b></td><td>48.8</td><td>51.9</td><td><b>87.1</b></td>
</tr>
<tr>
<td rowspan="2" style="border-bottom: 1px solid #fff;"><b>Real-IAD</b><br/>(30 cls)</td>
<td>MetaUAS (Official)</td>
<td>80.0±0.4</td><td>77.9±0.4</td><td>72.4±0.4</td><td>95.6±0.2</td><td>36.6±1.1</td><td>39.7±1.0</td><td>83.5±0.7</td>
</tr>
<tr>
<td style="border-bottom: 1px solid #fff;"><b>MetaUAS (Ours)</b></td>
<td style="border-bottom: 1px solid #fff;"><b>83.2±0.3</b></td><td style="border-bottom: 1px solid #fff;"><b>82.0±0.2</b></td><td style="border-bottom: 1px solid #fff;"><b>77.0±0.1</b></td><td style="border-bottom: 1px solid #fff;"><b>97.9±0.1</b></td><td style="border-bottom: 1px solid #fff;"><b>49.6±0.9</b></td><td style="border-bottom: 1px solid #fff;"><b>50.4±0.8</b></td><td style="border-bottom: 1px solid #fff;"><b>90.0±0.4</b></td>
</tr>
</tbody>
</table>

</div>

### Results

#### MVTec-AD (`metauas-256.pth`, 256×256)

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
<td rowspan="15">MetaUAS</td>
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
<td style="text-align: left; border-bottom: 1px solid #fff;">mean</td>
<td style="border-bottom: 1px solid #fff;">90.9±1.2</td><td style="border-bottom: 1px solid #fff;">95.9±0.6</td><td style="border-bottom: 1px solid #fff;">92.7±0.6</td><td style="border-bottom: 1px solid #fff;">95.5±0.3</td><td style="border-bottom: 1px solid #fff;">60.7±1.6</td><td style="border-bottom: 1px solid #fff;">59.4±1.1</td><td style="border-bottom: 1px solid #fff;">87.8±0.6</td>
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
<td rowspan="15">MetaUAS*</td>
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
<td style="text-align: left; border-bottom: 1px solid #fff;">mean</td>
<td style="border-bottom: 1px solid #fff;">93.2</td><td style="border-bottom: 1px solid #fff;">97.0</td><td style="border-bottom: 1px solid #fff;">93.7</td><td style="border-bottom: 1px solid #fff;">96.4</td><td style="border-bottom: 1px solid #fff;">64.8</td><td style="border-bottom: 1px solid #fff;">62.6</td><td style="border-bottom: 1px solid #fff;">90.0</td>
</tr>
</tbody>
</table>

</div>

#### VisA (`metauas-512.pth`, 512×512)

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
<td rowspan="12">MetaUAS</td>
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
<td style="text-align: left; border-bottom: 1px solid #fff;">mean</td>
<td style="border-bottom: 1px solid #fff;">82.3±0.8</td><td style="border-bottom: 1px solid #fff;">84.5±0.9</td><td style="border-bottom: 1px solid #fff;">81.5±0.5</td><td style="border-bottom: 1px solid #fff;">96.5±0.4</td><td style="border-bottom: 1px solid #fff;">45.2±0.6</td><td style="border-bottom: 1px solid #fff;">47.1±0.7</td><td style="border-bottom: 1px solid #fff;">82.8±1.2</td>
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
<td rowspan="12">MetaUAS*</td>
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
<td style="text-align: left; border-bottom: 1px solid #fff;">mean</td>
<td style="border-bottom: 1px solid #fff;">84.1</td><td style="border-bottom: 1px solid #fff;">85.4</td><td style="border-bottom: 1px solid #fff;">82.3</td><td style="border-bottom: 1px solid #fff;">96.7</td><td style="border-bottom: 1px solid #fff;">45.9</td><td style="border-bottom: 1px solid #fff;">47.6</td><td style="border-bottom: 1px solid #fff;">84.5</td>
</tr>
</tbody>
</table>

</div>

#### GoodsAD (`metauas-512.pth`, 512×512)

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
<td rowspan="6">MetaUAS</td>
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
<td style="text-align: left; border-bottom: 1px solid #fff;">mean</td>
<td style="border-bottom: 1px solid #fff;">48.5±1.4</td><td style="border-bottom: 1px solid #fff;">54.7±1.2</td><td style="border-bottom: 1px solid #fff;">71.3±0.0</td><td style="border-bottom: 1px solid #fff;">86.9±0.6</td><td style="border-bottom: 1px solid #fff;">6.5±0.3</td><td style="border-bottom: 1px solid #fff;">12.2±0.3</td><td style="border-bottom: 1px solid #fff;">50.4±0.8</td>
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
<td rowspan="6">MetaUAS*</td>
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
<td style="text-align: left; border-bottom: 1px solid #fff;">mean</td>
<td style="border-bottom: 1px solid #fff;">88.8</td><td style="border-bottom: 1px solid #fff;">89.8</td><td style="border-bottom: 1px solid #fff;">85.6</td><td style="border-bottom: 1px solid #fff;">97.6</td><td style="border-bottom: 1px solid #fff;">48.8</td><td style="border-bottom: 1px solid #fff;">51.9</td><td style="border-bottom: 1px solid #fff;">87.1</td>
</tr>
</tbody>
</table>

</div>

### Pretrained Models

- MetaUAS-256: [metauas-256.pth](https://github.com/DeLunnLi/MetaUAS/releases/download/v2.0/metauas-256.pth)
- MetaUAS-512: [metauas-512.pth](https://github.com/DeLunnLi/MetaUAS/releases/download/v2.0/metauas-512.pth)

## 📝 Updates

- **Training (`train/train_meta_episodic.py`, `dataset/meta_episode_dataset.py`, `scripts/train_meta_4gpu.sh`)**: Unified training into a single 30-epoch (`global batch size = 128`, `AdamW lr=1e-4, wd=5e-4`, `BCELoss`) One-Prompt episodic meta-learning pipeline supporting `reptile` (default), `fomaml`, `episodic`, and `pair`, for both `256×256` and `512×512`.
- **Model & Regularization (`module/Metauas.py`)**: Preserved the original MetaUAS architecture; locked the frozen ImageNet encoder in `.eval()` mode (`lock_encoder_bn=True`) to prevent stochastic DropConnect and BN running-stat drift during training, restored decoder BN buffers across inner-loop steps, and added optional training-only coarse alignment feature dropout (`feat_drop_p`, enabled for `metauas-256.pth`).
- **Data Synthesis & Augmentation (`dataset/pre_process_coco.py`, `dataset/inpaint_quality.py`, `dataset/coco_inpainted_dataset.py`)**: Upgraded CYWS generation with multi-instance priority, Big-LaMa `refine=True` with protected 2px feathering, and post-inpaint quality filtering; added high-resolution pre-affine warping (`pre_affine_size=448/576`) with anti-aliased downsampling.
- **Evaluation (`eval/eval_mvtec.py`, `eval/GoodsAD/`, `scripts/run_eval_mvtec.sh`)**: Added GoodsAD support and metadata JSONs, aligned 5-seed (`1,3,5,7,9`) evaluation across MVTec-AD / VisA / GoodsAD, and vectorized AUPRO computation.

## 🙏 Acknowledgements

We reference code from [MetaUAS](https://github.com/gaobb/MetaUAS), [LaMa](https://github.com/advimman/lama), and [CYWS](https://github.com/ragavsachdeva/The-Change-You-Want-to-See).

## 🤝 Contributing

- ⭐ If you find this project useful, a star would be greatly appreciated
- 🐛 Report bugs or ask questions via [Issues](https://github.com/DeLunnLi/MetaUAS/issues)
- 🔀 Fork and submit a PR with your improvements — we'll review and add you to the contributors

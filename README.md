# SuryaOCR_Quant_INT8

INT8 dynamic quantization for [Surya OCR](https://github.com/VikParuchuri/surya) using `torchao`, giving 1.5–2.3x faster CPU inference with minimal accuracy loss.

Surya's recognition model is built on Qwen2.5-VL under the hood. All Linear layers are quantized to INT8 while Conv, Norm, and Embedding layers stay in bfloat16.

---

## Results

| | Baseline | Quantized (INT8) |
|---|---|---|
| Speed | 1x | 1.5–2.3x faster |
| Model size | ~2.6 GB (cached) | ~862 MB (saved) |
| Text similarity | — | 95–100% |

---

## Requirements

- Python 3.12
- PyTorch 2.x
- surya-ocr
- torchao >= 0.16.0

---

## Installation

```bash
git clone https://github.com/yourname/SuryaOCR_Quant_INT8
cd SuryaOCR_Quant_INT8

python -m venv SuryaEnv
source SuryaEnv/bin/activate  # Windows: SuryaEnv\Scripts\activate

pip install surya-ocr torchao difflib
```

---

## Usage

### Single image — `Bench.py`

Runs baseline and quantized models on one image and prints a side-by-side comparison.

```bash
python Bench.py
```

By default it uses the sample image already in the repo. To change the image, edit this line in `Bench.py`:

```python
image = Image.open("images/BOM-Only-Text.jpeg")
```

Output:
```
=== torchao int8 ===
  Time: 14.75s | Lines: 38

=== Baseline ===
  Time: 34.35s | Lines: 38

=== Speed ===
  Speedup: 2.32x

=== OCR Quality ===
  Text similarity: 98.4%
  No differences — output is identical!
```

---

### Folder of images — `BenchFolder.py`

Runs both models across every image in a folder and saves results.

```bash
python BenchFolder.py
```

Edit the config at the top of `BenchFolder.py`:

```python
IMAGE_FOLDER = "images"      # folder with your images
OUTPUT_BASE  = "Results"     # where results are saved
RUNS         = 1             # runs per image (increase for averages)
```

Output structure:
```
Results/
  summary.txt          ← speed, speedup, similarity, diffs for every image
  baseline/
    image1.txt
    image2.txt
    ...
  quantized/
    image1.txt
    image2.txt
    ...
```

---

## How it works

Standard surya loads the recognition model in bfloat16. This repo applies `torchao` INT8 dynamic quantization on top:

```python
from torchao.quantization import quantize_, Int8DynamicActivationInt8WeightConfig

quantize_(model, Int8DynamicActivationInt8WeightConfig())
```

Weights are stored as INT8. Activations are quantized at runtime per-batch. No calibration data needed. The quantized model is applied in-place so the rest of surya's pipeline (detection, layout) works unchanged.

---

## Notes

- INT8 quantization is **slower on MPS** (Apple Silicon GPU) — use CPU or a CUDA GPU for production
- On x86 Linux (Intel/AMD), expect the best speedups due to native INT8 BLAS kernels
- The quantization runs every time the script starts — it takes ~10–20 seconds. See the saving section below to avoid this

### Saving the quantized model

```python
torch.save(model.state_dict(), "surya_int8.pt")
```

### Loading it back

```python
quantize_(model, Int8DynamicActivationInt8WeightConfig())
model.load_state_dict(torch.load("surya_int8.pt", map_location="cpu"), strict=False)
```

---

## Repo structure

```
SuryaOCR_Quant_INT8/
  Bench.py           ← single image benchmark
  BenchFolder.py     ← folder benchmark with summary + per-image txt files
  images/            ← sample images included
  Results/           ← generated on first run
  README.md
```

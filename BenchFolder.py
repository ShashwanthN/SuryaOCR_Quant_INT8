import torch
import time
import os
import difflib
from PIL import Image
from pathlib import Path
from surya.foundation import FoundationPredictor
from surya.recognition import RecognitionPredictor
from surya.detection import DetectionPredictor
from torchao.quantization import quantize_, Int8DynamicActivationInt8WeightConfig

# --- Config ---
IMAGE_FOLDER = "/teamspace/studios/this_studio/Variations2"  # change to your folder
OUTPUT_BASE  = "/teamspace/studios/this_studio/Results"
RUNS = 2

# --- Setup output folders ---
baseline_dir = Path(OUTPUT_BASE) / "baseline"
quant_dir    = Path(OUTPUT_BASE) / "quantized"
baseline_dir.mkdir(parents=True, exist_ok=True)
quant_dir.mkdir(parents=True, exist_ok=True)
summary_path = Path(OUTPUT_BASE) / "summary.txt"

# --- Load images ---
valid_ext = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
image_paths = [p for p in Path(IMAGE_FOLDER).iterdir() if p.suffix.lower() in valid_ext]
image_paths.sort()
print(f"Found {len(image_paths)} images")

# --- Load models ---
det_predictor = DetectionPredictor()

print("\nLoading quantized model...")
fp_q = FoundationPredictor()
rp_q = RecognitionPredictor(fp_q)
model_q = fp_q.model.eval()
quantize_(model_q, Int8DynamicActivationInt8WeightConfig())
model_q = torch.compile(model_q, backend="inductor", mode="max-autotune")

print("Loading baseline model...")
fp = FoundationPredictor()
rp = RecognitionPredictor(fp)

# --- Helper ---
def run_ocr(predictor, det_predictor, image):
    result = predictor([image], det_predictor=det_predictor)
    return [line.text for line in result[0].text_lines]

def benchmark_image(predictor, det_predictor, image, runs=RUNS):
    times = []
    lines = None
    for i in range(runs):
        start = time.time()
        lines = run_ocr(predictor, det_predictor, image)
        times.append(time.time() - start)
    return lines, sum(times)/len(times), min(times), max(times)

# --- Process each image ---
summary_lines = []
summary_lines.append("=" * 70)
summary_lines.append("BENCHMARK SUMMARY")
summary_lines.append("=" * 70)

for img_path in image_paths:
    name = img_path.stem
    print(f"\n{'='*50}")
    print(f"Processing: {img_path.name}")

    image = Image.open(img_path)

    # Quantized
    print(f"  [Quantized] running {RUNS} times...")
    q_lines, q_avg, q_min, q_max = benchmark_image(rp_q, det_predictor, image)

    # Baseline
    print(f"  [Baseline] running {RUNS} times...")
    b_lines, b_avg, b_min, b_max = benchmark_image(rp, det_predictor, image)

    # Similarity
    similarity = difflib.SequenceMatcher(
        None, "\n".join(b_lines), "\n".join(q_lines)
    ).ratio() * 100

    # Diffs
    diff_lines = [(i+1, b, q) for i, (b, q) in enumerate(zip(b_lines, q_lines)) if b != q]

    # Save individual OCR text files
    (baseline_dir / f"{name}.txt").write_text("\n".join(b_lines))
    (quant_dir   / f"{name}.txt").write_text("\n".join(q_lines))

    # Build summary block for this image
    block = [
        f"\nImage: {img_path.name}",
        f"  Lines detected  : baseline={len(b_lines)} | quantized={len(q_lines)}",
        f"  Baseline        : avg={b_avg:.2f}s  min={b_min:.2f}s  max={b_max:.2f}s",
        f"  Quantized       : avg={q_avg:.2f}s  min={q_min:.2f}s  max={q_max:.2f}s",
        f"  Speedup         : {b_avg/q_avg:.2f}x",
        f"  Text similarity : {similarity:.2f}%",
        f"  Differing lines : {len(diff_lines)}",
    ]

    if diff_lines:
        block.append("  Diffs (first 5):")
        for lineno, b, q in diff_lines[:5]:
            block.append(f"    Line {lineno}:")
            block.append(f"      BASE : {b}")
            block.append(f"      QUANT: {q}")

    summary_lines.extend(block)
    print("\n".join(block))

# --- Write summary file ---
summary_lines.append("\n" + "=" * 70)
summary_path.write_text("\n".join(summary_lines))
print(f"\n\nDone! Results saved to:")
print(f"  Summary : {summary_path}")
print(f"  Baseline: {baseline_dir}")
print(f"  Quantized: {quant_dir}")

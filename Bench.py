import torch
import time
from PIL import Image
from surya.foundation import FoundationPredictor
from surya.recognition import RecognitionPredictor
from surya.detection import DetectionPredictor
from torchao.quantization import quantize_, Int8DynamicActivationInt8WeightConfig
import difflib

image = Image.open("/teamspace/studios/this_studio/BOM-Only-Text.jpeg")
det_predictor = DetectionPredictor()
RUNS = 3

def run(recognition_predictor, detection_predictor, image):
    result = recognition_predictor([image], det_predictor=detection_predictor)
    lines = [line.text for line in result[0].text_lines]
    return lines

def benchmark(recognition_predictor, detection_predictor, image, runs=RUNS):
    times = []
    lines = None
    for i in range(runs):
        print(f"  Run {i+1}/{runs}...")
        start = time.time()
        lines = run(recognition_predictor, detection_predictor, image)
        times.append(time.time() - start)
    avg = sum(times) / len(times)
    print(f"  Avg: {avg:.2f}s | Min: {min(times):.2f}s | Max: {max(times):.2f}s")
    return lines, avg

# --- torchao int8 FIRST ---
print("=== torchao int8 ===")
fp_q = FoundationPredictor()
rp_q = RecognitionPredictor(fp_q)
model_q = fp_q.model.eval()
quantize_(model_q, Int8DynamicActivationInt8WeightConfig())
quant_lines, quant_avg = benchmark(rp_q, det_predictor, image)

# --- Baseline SECOND ---
print("\n=== Baseline ===")
fp = FoundationPredictor()
rp = RecognitionPredictor(fp)
baseline_lines, baseline_avg = benchmark(rp, det_predictor, image)

# --- Speed comparison ---
print("\n=== Speed ===")
print(f"  Baseline : {baseline_avg:.2f}s")
print(f"  Quantized: {quant_avg:.2f}s")
print(f"  Speedup  : {baseline_avg/quant_avg:.2f}x")

# --- Text quality comparison ---
print("\n=== OCR Quality ===")
baseline_text = "\n".join(baseline_lines)
quant_text = "\n".join(quant_lines)
similarity = difflib.SequenceMatcher(None, baseline_text, quant_text).ratio() * 100
print(f"  Text similarity: {similarity:.2f}%")
print(f"  Baseline lines : {len(baseline_lines)}")
print(f"  Quantized lines: {len(quant_lines)}")

diffs = 0
for i, (b, q) in enumerate(zip(baseline_lines, quant_lines)):
    if b != q:
        diffs += 1
        print(f"  Line {i+1}:")
        print(f"    BASE : {b}")
        print(f"    QUANT: {q}")
        if diffs >= 10:
            print("  ... (first 10 diffs only)")
            break

if diffs == 0:
    print("  No differences — output is identical!")

with open("baseline_output.txt", "w") as f:
    f.write("\n".join(baseline_lines))
with open("quantized_output.txt", "w") as f:
    f.write("\n".join(quant_lines))

print("\nFull outputs saved to baseline_output.txt and quantized_output.txt")
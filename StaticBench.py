import torch
from PIL import Image
from pathlib import Path
from surya.foundation import FoundationPredictor
from surya.recognition import RecognitionPredictor
from surya.detection import DetectionPredictor
from torchao.quantization import quantize_, Int8StaticActivationInt8WeightConfig

IMAGE_FOLDER = "/teamspace/studios/this_studio/Table Extraction Images"
SAVE_PATH    = "/teamspace/studios/this_studio/surya_static_int8.pt"

valid_ext = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
calib_paths = list(Path(IMAGE_FOLDER).iterdir())
calib_paths = [p for p in calib_paths if p.suffix.lower() in valid_ext]
print(f"Calibrating on {len(calib_paths)} images...")

det_predictor = DetectionPredictor()
fp_q = FoundationPredictor()
rp_q = RecognitionPredictor(fp_q)
model_q = fp_q.model.eval()

# Insert observers and calibrate
quantize_(model_q, Int8StaticActivationInt8WeightConfig())

with torch.no_grad():
    for i, img_path in enumerate(calib_paths):
        print(f"  {i+1}/{len(calib_paths)}: {img_path.name}")
        try:
            image = Image.open(img_path)
            rp_q([image], det_predictor=det_predictor)
        except Exception as e:
            print(f"  Skipped: {e}")

# Save
torch.save(model_q.state_dict(), SAVE_PATH)
print(f"\nSaved to {SAVE_PATH}")
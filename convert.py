import torch
from optimum.quanto import quantize, freeze, qint8
from surya.foundation import FoundationPredictor
from surya.recognition import RecognitionPredictor

# Initialize
foundation_predictor = FoundationPredictor()
recognition_predictor = RecognitionPredictor(foundation_predictor)

# FoundationPredictor holds the model
model = foundation_predictor.model.eval()

# Quantize in-place
quantize(model, weights=qint8)
freeze(model)

torch.save(model.state_dict(), "surya_rec_int8.pt")
print("Saved!")

print("Quantization done!")
print(model)
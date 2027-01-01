
from pathlib import Path
import torch

checkpoint_path = (
    Path(__file__).resolve().parents[1]
    / "checkpoints"
    / "visionguard_resnet18"
    / "best_model.pt"
)

print("Loading:", checkpoint_path)

checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=False
)

print("\n========== CHECKPOINT INSPECTION ==========")

print("Saved epoch:", checkpoint["epoch"])
print("Best validation loss:", checkpoint["best_val_loss"])
print("Class mapping:", checkpoint["class_mapping"])

model_weights = checkpoint["model_state_dict"]

print("\nNumber of model tensors:", len(model_weights))
print("First few model parameters:")

for name, tensor in list(model_weights.items())[:5]:
    print(name, tensor.shape)

print("\nCheckpoint verification: PASSED")

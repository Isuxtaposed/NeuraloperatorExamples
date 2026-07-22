from pathlib import Path

import torch
import matplotlib.pyplot as plt

from neuralop import get_model, LpLoss
from neuralop.data.datasets import load_darcy_flow_small


# --------------------------------------------------
# Device
# --------------------------------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------
# Load checkpoint
# --------------------------------------------------

checkpoint_path = Path(
    "/home/ichor/neuraloperator/checkpoints/darcy_fno_checkpoint.pt"
)

checkpoint = torch.load(
    checkpoint_path,
    map_location=device,
    weights_only=False,
)

config = checkpoint["config"]


# --------------------------------------------------
# Create model
# --------------------------------------------------

model = get_model(config).to(device)

model.load_state_dict(checkpoint["model_state_dict"])

model.eval()

print("Checkpoint loaded successfully.")


# --------------------------------------------------
# Load test dataset
# --------------------------------------------------

_, test_loaders, data_processor = load_darcy_flow_small(
    n_train=config.data.n_train,
    batch_size=1,
    test_resolutions=[32],
    n_tests=[10],
    test_batch_sizes=[1],
)

test_loader = test_loaders[32]


# --------------------------------------------------
# Get one test sample
# --------------------------------------------------

batch = next(iter(test_loader))

batch = data_processor.preprocess(batch)

x = batch["x"].to(device)
y_true = batch["y"].to(device)


# --------------------------------------------------
# Predict
# --------------------------------------------------

with torch.no_grad():
    y_pred = model(x)

output = {"y_pred": y_pred}

result = data_processor.postprocess(output, batch)

print(type(result))
print(result)
# --------------------------------------------------
# Calculate error
# --------------------------------------------------

loss = LpLoss(d=2, p=2)

error = loss(y_pred, y_true)

print(f"Relative L2 error: {error.item():.6f}")


# --------------------------------------------------
# Move tensors to CPU
# --------------------------------------------------

x = x.cpu()
y_true = y_true.cpu()
y_pred = y_pred.cpu()

error_map = (y_pred - y_true)[0, 0]


# --------------------------------------------------
# Plot
# --------------------------------------------------

fig, axes = plt.subplots(1, 4, figsize=(20, 5))

axes[0].imshow(x[0, 0], cmap="viridis")
axes[0].set_title("Input Permeability")

axes[1].imshow(y_true[0, 0], cmap="viridis")
axes[1].set_title("Ground Truth")

axes[2].imshow(y_pred[0, 0], cmap="viridis")
axes[2].set_title("FNO Prediction")

im = axes[3].imshow(error_map, cmap="seismic")
axes[3].set_title("Prediction Error")

plt.colorbar(im, ax=axes[3])

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.show()
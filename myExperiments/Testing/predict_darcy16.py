from pathlib import Path

import torch
import matplotlib.pyplot as plt

from neuralop import get_model, LpLoss
from neuralop.data.datasets import load_darcy_flow_small


# -----------------------------
# Device
# -----------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# -----------------------------
# Load checkpoint
# -----------------------------

checkpoint_path = Path(
    "/home/ichor/neuraloperator/checkpoints/darcy_fno_checkpoint.pt"
)

checkpoint = torch.load(
    checkpoint_path,
    map_location=device,
    weights_only=False,
)

config = checkpoint["config"]


# -----------------------------
# Recreate model
# -----------------------------

model = get_model(config)

model = model.to(device)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("Model loaded successfully")


# -----------------------------
# Load Darcy test_16 dataset
# -----------------------------

_, test_loaders, data_processor = load_darcy_flow_small(
    data_root=Path(config.data.folder).expanduser(),
    n_train=config.data.n_train,
    batch_size=1,
    test_resolutions=[16],
    n_tests=[100],
    test_batch_sizes=[1],
)


test_loader = test_loaders[16]


# -----------------------------
# Get one test example
# -----------------------------

batch = next(iter(test_loader))

batch = data_processor.preprocess(batch)

x = batch["x"].to(device)
y_true = batch["y"].to(device)


# -----------------------------
# Prediction
# -----------------------------

with torch.no_grad():

    y_pred = model(x)


# -----------------------------
# Calculate error
# -----------------------------

loss = LpLoss(d=2, p=2)

relative_error = loss(
    y_pred,
    y_true
)

print(
    f"Relative L2 error: {relative_error.item():.6f}"
)


# -----------------------------
# Move to CPU
# -----------------------------

x = x.cpu()
y_true = y_true.cpu()
y_pred = y_pred.cpu()


error_map = (
    y_pred - y_true
)[0,0]


# -----------------------------
# Plot comparison
# -----------------------------

fig, axes = plt.subplots(
    1,
    4,
    figsize=(20,5)
)


# Input

axes[0].imshow(
    x[0,0],
    cmap="viridis"
)

axes[0].set_title(
    "Input permeability"
)


# Ground truth

axes[1].imshow(
    y_true[0,0],
    cmap="viridis"
)

axes[1].set_title(
    "True pressure"
)


# Prediction

axes[2].imshow(
    y_pred[0,0],
    cmap="viridis"
)

axes[2].set_title(
    "FNO prediction"
)


# Error

im = axes[3].imshow(
    error_map,
    cmap="seismic"
)

axes[3].set_title(
    "Prediction error"
)

plt.colorbar(
    im,
    ax=axes[3]
)


for ax in axes:
    ax.axis("off")


plt.tight_layout()

plt.show()
from pathlib import Path

import torch
import matplotlib.pyplot as plt

from neuralop import get_model, LpLoss, H1Loss
from neuralop.data.datasets.darcy import load_darcy_pt


# --------------------------------------------------
# Device
# --------------------------------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# --------------------------------------------------
# Load checkpoint
# --------------------------------------------------

checkpoint_path = Path(
    "/home/ichor/neuraloperator/checkpoints/darcy_fno_train128_test128_h1.pt"
)

checkpoint = torch.load(
    checkpoint_path,
    map_location=device,
    weights_only=False,
)


# --------------------------------------------------
# Print metadata
# --------------------------------------------------

print("\n==============================")
print("MODEL METADATA")
print("==============================")

print("Checkpoint:", checkpoint_path.name)
print("Dataset:", checkpoint["dataset"])
print("Train resolution:", checkpoint["train_resolution"])
print("Test resolutions:", checkpoint["test_resolutions"])
print("Epochs:", checkpoint["epochs"])
print("Training loss:", checkpoint["loss_function"])
print("Architecture:", checkpoint["architecture"])
print("Hidden channels:", checkpoint["hidden_channels"])
print("Layers:", checkpoint["n_layers"])
print("Modes:", checkpoint["n_modes"])
print("Parameters:", checkpoint["num_parameters"])


config = checkpoint["config"]


# --------------------------------------------------
# Create model
# --------------------------------------------------

model = get_model(config).to(device)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("\nCheckpoint loaded successfully.")


# --------------------------------------------------
# Load 128 test dataset
# --------------------------------------------------

_, test_loaders, data_processor = load_darcy_pt(

    data_root=Path(
        config.data.folder
    ).expanduser(),

    # This is the resolution the model was trained on
    train_resolution=128,

    n_train=config.data.n_train,

    batch_size=1,

    # Test only on 128x128
    test_resolutions=[128],

    n_tests=[10],

    test_batch_sizes=[1],

    encode_input=False,

    encode_output=False,
)


test_loader = test_loaders[128]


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



# --------------------------------------------------
# Calculate errors
# --------------------------------------------------

l2_loss = LpLoss(
    d=2,
    p=2
)

h1_loss = H1Loss(
    d=2
)


l2_error = l2_loss(
    y_pred,
    y_true
)


h1_error = h1_loss(
    y_pred,
    y_true
)


print("\n==============================")
print("TEST RESULTS")
print("==============================")

print(
    f"Relative L2 error: {l2_error.item():.6f}"
)

print(
    f"H1 error: {h1_error.item():.6f}"
)



# --------------------------------------------------
# Move tensors to CPU
# --------------------------------------------------

x = x.cpu()

y_true = y_true.cpu()

y_pred = y_pred.cpu()


error_map = (
    y_pred - y_true
)[0, 0]



# --------------------------------------------------
# Plot
# --------------------------------------------------

fig, axes = plt.subplots(
    1,
    4,
    figsize=(20, 5)
)


# Input

axes[0].imshow(
    x[0, 0],
    cmap="viridis"
)

axes[0].set_title(
    "Input Permeability"
)


# Ground truth

axes[1].imshow(
    y_true[0, 0],
    cmap="viridis"
)

axes[1].set_title(
    "Ground Truth"
)


# Prediction

axes[2].imshow(
    y_pred[0, 0],
    cmap="viridis"
)

axes[2].set_title(
    "FNO 128→128 Prediction"
)


# Error

im = axes[3].imshow(
    error_map,
    cmap="seismic"
)

axes[3].set_title(
    "Prediction Error"
)


plt.colorbar(
    im,
    ax=axes[3]
)


for ax in axes:
    ax.axis("off")


plt.suptitle(
    "FNO trained at 128×128 and tested at 128×128",
    fontsize=16
)


plt.tight_layout()


plt.savefig(
    "fno_128to128_result.png",
    dpi=300,
    bbox_inches="tight"
)


plt.show()
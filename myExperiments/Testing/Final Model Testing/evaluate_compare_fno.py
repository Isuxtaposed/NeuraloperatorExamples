from pathlib import Path
import torch
import matplotlib.pyplot as plt

from neuralop import get_model, LpLoss
from neuralop.data.datasets.darcy import load_darcy_pt


# --------------------------------------------------
# Device
# --------------------------------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# --------------------------------------------------
# Checkpoints
# --------------------------------------------------

checkpoint_paths = {
    "FNO 32->128": Path(
        "/home/ichor/neuraloperator/checkpoints/darcy_fno_train32_test128_h1.pt"
    ),

    "FNO 128->128": Path(
        "/home/ichor/neuraloperator/checkpoints/darcy_fno_train128_test128_h1.pt"
    )
}



# --------------------------------------------------
# Load model function
# --------------------------------------------------

def load_checkpoint(path):

    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=False,
    )


    print("\n==============================")
    print("MODEL METADATA")
    print("==============================")

    print("Checkpoint:", path.name)

    print("Dataset:",
          checkpoint["dataset"])

    print("Train resolution:",
          checkpoint["train_resolution"])

    print("Test resolutions:",
          checkpoint["test_resolutions"])

    print("Epochs:",
          checkpoint["epochs"])

    print("Training loss:",
          checkpoint["loss_function"])

    print("Architecture:",
          checkpoint["architecture"])

    print("Hidden channels:",
          checkpoint["hidden_channels"])

    print("Layers:",
          checkpoint["n_layers"])

    print("Modes:",
          checkpoint["n_modes"])

    print("Parameters:",
          checkpoint["num_parameters"])


    config = checkpoint["config"]


    model = get_model(config)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(device)

    model.eval()


    return model, config



# --------------------------------------------------
# Load both models
# --------------------------------------------------

models = {}

for name, path in checkpoint_paths.items():

    models[name], config = load_checkpoint(path)



# --------------------------------------------------
# Load 128 test dataset
# --------------------------------------------------

_, test_loaders, data_processor = load_darcy_pt(

    data_root=Path(
        config.data.folder
    ).expanduser(),

    train_resolution=128,

    n_train=1000,

    batch_size=1,

    test_resolutions=[128],

    n_tests=[100],

    test_batch_sizes=[1],

    encode_input=False,

    encode_output=False,
)


test_loader = test_loaders[128]


# --------------------------------------------------
# Get identical test example
# --------------------------------------------------

batch = next(iter(test_loader))


batch = data_processor.preprocess(batch)


x = batch["x"].to(device)

y_true = batch["y"].to(device)



# --------------------------------------------------
# Run both models
# --------------------------------------------------

predictions = {}


with torch.no_grad():

    for name, model in models.items():

        predictions[name] = model(x)



# --------------------------------------------------
# Compute errors
# --------------------------------------------------

loss = LpLoss(
    d=2,
    p=2
)


print("\n==============================")
print("TEST RESULTS")
print("==============================")


errors = {}


for name, pred in predictions.items():

    error = loss(
        pred,
        y_true
    )

    errors[name] = error.item()

    print(
        f"{name}: "
        f"L2 error = {error.item():.6f}"
    )



# --------------------------------------------------
# Move to CPU
# --------------------------------------------------

x = x.cpu()

y_true = y_true.cpu()


for name in predictions:

    predictions[name] = predictions[name].cpu()



# --------------------------------------------------
# Create plots
# --------------------------------------------------

pred32 = predictions["FNO 32->128"]

pred128 = predictions["FNO 128->128"]


error32 = (
    pred32 - y_true
)[0,0]


error128 = (
    pred128 - y_true
)[0,0]


model_difference = (
    pred128 - pred32
)[0,0]



fig, axes = plt.subplots(
    2,
    4,
    figsize=(20,10)
)


# Row 1

axes[0,0].imshow(
    x[0,0],
    cmap="viridis"
)

axes[0,0].set_title(
    "Input permeability"
)



axes[0,1].imshow(
    y_true[0,0],
    cmap="viridis"
)

axes[0,1].set_title(
    "Ground truth"
)



axes[0,2].imshow(
    pred32[0,0],
    cmap="viridis"
)

axes[0,2].set_title(
    "FNO 32→128"
)



axes[0,3].imshow(
    pred128[0,0],
    cmap="viridis"
)

axes[0,3].set_title(
    "FNO 128→128"
)



# Row 2

axes[1,0].imshow(
    error32,
    cmap="seismic"
)

axes[1,0].set_title(
    "32→128 error"
)



axes[1,1].imshow(
    error128,
    cmap="seismic"
)

axes[1,1].set_title(
    "128→128 error"
)



axes[1,2].imshow(
    model_difference,
    cmap="seismic"
)

axes[1,2].set_title(
    "Prediction difference"
)



axes[1,3].axis("off")



for ax in axes.flat:

    ax.axis("off")


plt.tight_layout()

plt.show()
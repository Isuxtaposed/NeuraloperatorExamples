from neuralop.models import FNO

model = FNO(
    n_modes=(16,16),
    hidden_channels=64,
    in_channels=2,
    out_channels=1,
    n_layers=4
)

print(model)
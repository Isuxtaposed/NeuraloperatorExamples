import torch
import matplotlib.pyplot as plt

# Load Darcy dataset
data = torch.load("darcy_train_16.pt")

# Choose which PDE example to display
index = 0

# Input and output
x = data["x"][index]
y = data["y"][index]

# Remove channel dimension
x = x.squeeze()
y = y.squeeze()

print("Input shape:", x.shape)
print("Output shape:", y.shape)
print("Input min/max:", x.min().item(), x.max().item())
print("Output min/max:", y.min().item(), y.max().item())

# Plot results
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.imshow(x, cmap="viridis")
plt.colorbar()
plt.title("Input: Darcy coefficient")

plt.subplot(1, 2, 2)
plt.imshow(y, cmap="viridis")
plt.colorbar()
plt.title("Output: PDE solution")

plt.tight_layout()

# Save image
plt.savefig("darcy_result.png", dpi=300)

plt.show()


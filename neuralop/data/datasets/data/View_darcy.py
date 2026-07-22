import torch
import matplotlib.pyplot as plt

# Load dataset
data = torch.load("darcy_train_16.pt")

# Pick one PDE example
index = 0

# Input and true answer
x = data["x"][index]
y = data["y"][index]

# Remove channel dimension
x = x.squeeze()
y = y.squeeze()

print("Input shape:", x.shape)
print("Output shape:", y.shape)

print("Input:")
print(x)

print("True solution:")
print(y)

# Plot
plt.figure(figsize=(10,4))

plt.subplot(1,2,1)
plt.imshow(x, cmap="viridis")
plt.colorbar()
plt.title("Input coefficient x")

plt.subplot(1,2,2)
plt.imshow(y, cmap="viridis")
plt.colorbar()
plt.title("True PDE solution y")

plt.show()
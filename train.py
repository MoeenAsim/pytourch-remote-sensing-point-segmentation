import torch
from torch.utils.data import DataLoader
from torch.optim import Adam

from dataset import RemoteSensingDataset
from pointer_sampler import generate_point_labels
from model import get_model
from loss import PartialCrossEntropyLoss


# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using:", device)

# Dataset
dataset = RemoteSensingDataset(
    "dataset/images",
    "dataset/masks"
)

loader = DataLoader(
    dataset,
    batch_size=2,
    shuffle=True
)

# Model
model = get_model().to(device)

# Loss
criterion = PartialCrossEntropyLoss()

# Optimizer
optimizer = Adam(
    model.parameters(),
    lr=1e-4
)

epochs = 5

for epoch in range(epochs):

    model.train()

    total_loss = 0

    for images, masks in loader:

        images = images.to(device)

        # Generate sparse labels
        batch_labels = []

        for mask in masks:
            _, point_labels = generate_point_labels(mask, points_per_class=50)
            batch_labels.append(point_labels)

        point_labels = torch.stack(batch_labels).to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, point_labels)

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    print(
        f"Epoch {epoch+1}/{epochs} "
        f"Loss: {total_loss/len(loader):.4f}"
    )

torch.save(model.state_dict(), "unet_point_supervision.pth")

print("Training Finished!")
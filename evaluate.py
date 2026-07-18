import torch
from torch.utils.data import DataLoader

from dataset import RemoteSensingDataset
from model import get_model


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

dataset = RemoteSensingDataset(
    "dataset/images",
    "dataset/masks"
)

loader = DataLoader(dataset, batch_size=1)

model = get_model().to(device)
model.load_state_dict(torch.load("unet_point_supervision.pth", map_location=device))
model.eval()


correct = 0
total = 0

with torch.no_grad():

    for images, masks in loader:

        images = images.to(device)
        masks = masks.to(device)

        outputs = model(images)

        preds = torch.argmax(outputs, dim=1)

        correct += (preds == masks).sum().item()
        total += masks.numel()

accuracy = 100 * correct / total

print(f"Pixel Accuracy: {accuracy:.2f}%")
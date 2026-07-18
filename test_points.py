from dataset import RemoteSensingDataset
from pointer_sampler import generate_point_labels

dataset = RemoteSensingDataset(
    "dataset/images",
    "dataset/masks"
)

image, mask = dataset[0]

point_mask, point_labels = generate_point_labels(mask)

print("Number of labelled pixels:",
      point_mask.sum().item())

print("Classes:",
      point_labels.unique())
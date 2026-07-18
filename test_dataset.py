from dataset import RemoteSensingDataset

dataset = RemoteSensingDataset(
    "dataset/images",
    "dataset/masks"
)

print("Dataset size:", len(dataset))

image, mask = dataset[0]

print(image.shape)
print(mask.shape)
print(mask.unique())
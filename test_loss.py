import torch

from loss import PartialCrossEntropyLoss

criterion = PartialCrossEntropyLoss()

# Fake prediction
prediction = torch.randn(
    1,
    5,
    512,
    512
)

# Fake labels
labels = torch.randint(
    0,
    5,
    (1, 512, 512)
)

# Make most pixels unlabeled
labels[labels > 1] = -1

loss = criterion(prediction, labels)

print(loss)
import torch

from model import get_model

model = get_model()

x = torch.randn(1, 3, 512, 512)

y = model(x)

print(y.shape)
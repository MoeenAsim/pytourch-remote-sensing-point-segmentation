import torch
import torch.nn as nn
import torch.nn.functional as F


class PartialCrossEntropyLoss(nn.Module):
    """
    Cross Entropy Loss computed only on labelled points.
    Unlabelled pixels have label = -1.
    """

    def __init__(self):
        super().__init__()

    def forward(self, prediction, point_labels):

        # prediction shape:
        # [B, C, H, W]

        # point_labels shape:
        # [B, H, W]

        loss = F.cross_entropy(
            prediction,
            point_labels,
            ignore_index=-1
        )

        return loss
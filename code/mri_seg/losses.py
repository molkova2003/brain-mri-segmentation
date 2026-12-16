import torch
import torch.nn as nn
import torch.nn.functional as F


class BCEDiceLoss(nn.Module):
    """BCE (pixel-wise) + soft Dice (computed over the whole batch). Same loss for every model."""

    def __init__(self, smooth=1.0, dice_weight=1.0):
        super().__init__()
        self.smooth, self.dice_weight = smooth, dice_weight

    def forward(self, logits, target):
        bce = F.binary_cross_entropy_with_logits(logits, target)
        p = torch.sigmoid(logits)
        inter = (p * target).sum()
        dice = (2 * inter + self.smooth) / (p.sum() + target.sum() + self.smooth)
        return bce + self.dice_weight * (1 - dice)

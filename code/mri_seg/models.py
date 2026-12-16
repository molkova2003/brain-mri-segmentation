"""2D U-Net family. Only the feature widths change between experimental conditions."""
import torch
import torch.nn as nn

MODEL_WIDTHS = {
    "light": [16, 32, 64, 128],
    "mid": [32, 64, 128, 256],
    "standard": [64, 128, 256, 512],
}


class DoubleConv(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    """Classic U-Net (transposed-conv upsampling, BatchNorm, 4 down/up levels). Outputs logits."""

    def __init__(self, in_channels=3, out_channels=1, features=(64, 128, 256, 512)):
        super().__init__()
        features = list(features)
        self.downs, self.ups = nn.ModuleList(), nn.ModuleList()
        self.pool = nn.MaxPool2d(2, 2)
        c = in_channels
        for f in features:
            self.downs.append(DoubleConv(c, f))
            c = f
        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)
        for f in reversed(features):
            self.ups.append(nn.ConvTranspose2d(f * 2, f, 2, 2))
            self.ups.append(DoubleConv(f * 2, f))
        self.head = nn.Conv2d(features[0], out_channels, 1)

    def forward(self, x):
        skips = []
        for d in self.downs:
            x = d(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for i, skip in enumerate(reversed(skips)):
            x = self.ups[2 * i](x)
            x = torch.cat([skip, x], dim=1)
            x = self.ups[2 * i + 1](x)
        return self.head(x)


def build_model(name, widths=None):
    return UNet(3, 1, widths or MODEL_WIDTHS[name])


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_gflops(model, size=256):
    """Forward-pass GFLOPs for one 3xSxS image (FLOPs = 2 x MACs). Returns nan if unavailable."""
    try:
        from torch.utils.flop_counter import FlopCounterMode
        dev = next(model.parameters()).device
        was_training = model.training
        model.eval()
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            model(torch.zeros(1, 3, size, size, device=dev))
        model.train(was_training)
        return fc.get_total_flops() / 1e9
    except Exception:
        return float("nan")

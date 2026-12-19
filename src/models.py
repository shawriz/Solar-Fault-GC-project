"""Model definitions: baselines and the proposed lightweight attention network (SolarLiteNet)."""
import torch, torch.nn as nn
import torchvision

# ---------- Baseline 1: simple VGG-style CNN ----------
class SimpleCNN(nn.Module):
    def __init__(s, n=12):
        super().__init__()
        def blk(i, o): return [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True)]
        s.features = nn.Sequential(*blk(1, 32), *blk(32, 32), nn.MaxPool2d(2),
                                   *blk(32, 64), *blk(64, 64), nn.MaxPool2d(2),
                                   *blk(64, 128), nn.MaxPool2d(2))           # 40x24 -> 5x3
        s.head = nn.Sequential(nn.Flatten(), nn.Linear(128 * 5 * 3, 256), nn.ReLU(inplace=True),
                               nn.Dropout(0.3), nn.Linear(256, n))
    def forward(s, x): return s.head(s.features(x))

# ---------- Baseline 2: ResNet-18 adapted to small 1-channel images ----------
def resnet18(n=12):
    m = torchvision.models.resnet18(weights=None, num_classes=n)
    m.conv1 = nn.Conv2d(1, 64, 3, 1, 1, bias=False)
    # keep the max-pool: 40x24 -> 20x12 after stem (keeps CPU training cost practical)
    return m

# ---------- Baseline 3: MobileNetV2 adapted to small 1-channel images ----------
def mobilenetv2(n=12):
    m = torchvision.models.mobilenet_v2(weights=None, num_classes=n)
    m.features[0][0] = nn.Conv2d(1, 32, 3, 1, 1, bias=False)   # stride 1 instead of 2
    return m

# ---------- Proposed: SolarLiteNet ----------
class SE(nn.Module):
    """Squeeze-and-Excitation channel attention."""
    def __init__(s, c, r=4):
        super().__init__()
        s.pool = nn.AdaptiveAvgPool2d(1)
        s.fc = nn.Sequential(nn.Conv2d(c, c // r, 1), nn.ReLU(inplace=True), nn.Conv2d(c // r, c, 1), nn.Sigmoid())
    def forward(s, x): return x * s.fc(s.pool(x))

class DSBlock(nn.Module):
    """Depthwise-separable residual block with optional SE attention."""
    def __init__(s, i, o, stride=1, attn=True):
        super().__init__()
        s.body = nn.Sequential(
            nn.Conv2d(i, i, 3, stride, 1, groups=i, bias=False), nn.BatchNorm2d(i), nn.ReLU(inplace=True),
            nn.Conv2d(i, o, 1, bias=False), nn.BatchNorm2d(o))
        s.attn = SE(o) if attn else nn.Identity()
        s.skip = nn.Identity() if (i == o and stride == 1) else nn.Sequential(
            nn.Conv2d(i, o, 1, stride, bias=False), nn.BatchNorm2d(o))
        s.act = nn.ReLU(inplace=True)
    def forward(s, x): return s.act(s.attn(s.body(x)) + s.skip(x))

class SolarLiteNet(nn.Module):
    def __init__(s, n=12, attn=True, widths=(32, 48, 64, 96, 128, 160, 192)):
        super().__init__()
        w = widths
        s.stem = nn.Sequential(nn.Conv2d(1, w[0], 3, 1, 1, bias=False), nn.BatchNorm2d(w[0]), nn.ReLU(inplace=True))
        s.blocks = nn.Sequential(
            DSBlock(w[0], w[1], 1, attn), DSBlock(w[1], w[2], 2, attn),   # 40x24 -> 20x12
            DSBlock(w[2], w[3], 1, attn), DSBlock(w[3], w[4], 2, attn),   # -> 10x6
            DSBlock(w[4], w[5], 1, attn), DSBlock(w[5], w[6], 2, attn))   # -> 5x3
        s.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(w[6], n))
    def forward(s, x): return s.head(s.blocks(s.stem(x)))

def build(name, n=12):
    return {"simplecnn": lambda: SimpleCNN(n), "resnet18": lambda: resnet18(n),
            "mobilenetv2": lambda: mobilenetv2(n), "solarlitenet": lambda: SolarLiteNet(n),
            "solarlitenet_noattn": lambda: SolarLiteNet(n, attn=False)}[name]()

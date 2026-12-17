import inspect

import torch
from torch import nn
from torchvision.models import resnet18
from torchvision.transforms import InterpolationMode, Resize

SPECIES = {"corn": 4, "datepalm": 3, "tea": 8}
ABLATIONS = ("full", "no-head", "no-tail", "no-head-tail", "resize", "plain-head", "matched-mlp")


def make_resnet18():
    if "weights" in inspect.signature(resnet18).parameters:
        return resnet18(weights=None)
    return resnet18(pretrained=False)


def conv_block(in_channels, out_channels, kernel=3, stride=1, padding=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel, stride, padding),
        nn.BatchNorm2d(out_channels), nn.ReLU(inplace=False),
    )


class SqueezeExcitation(nn.Module):
    def __init__(self, channels, reduction):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False), nn.ReLU(),
            nn.Linear(channels // reduction, channels, bias=False), nn.Sigmoid(),
        )

    def forward(self, x):
        gate = self.gate(x.mean(dim=(2, 3)))[:, :, None, None]
        return x * gate


class SpeciesHead(nn.Module):
    def __init__(self, species):
        super().__init__()
        # §4.3 和附录 C.1。玉米和椰枣结构相同，分别实例化并独立训练。
        if species == "tea":
            self.layers = nn.Sequential(
                conv_block(3, 16, stride=2), conv_block(16, 8),
                SqueezeExcitation(8, 2), conv_block(8, 3),
            )
        else:
            self.layers = nn.Sequential(
                conv_block(3, 32, stride=2), SqueezeExcitation(32, 4),
                conv_block(32, 32), conv_block(32, 3),
            )

    def forward(self, x):
        return self.layers(x)


class SpeciesTail(nn.Module):
    def __init__(self, species):
        super().__init__()
        if species == "corn":
            self.layers = nn.Sequential(
                conv_block(512, 512, stride=2), conv_block(512, 256, stride=2),
                conv_block(256, 128, kernel=1, padding=0),
                nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3),
                nn.Linear(128, SPECIES[species]),
            )
        else:
            self.layers = nn.Sequential(
                conv_block(512, 128, stride=2), conv_block(128, 64, stride=2),
                nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.5),
                nn.Linear(64, SPECIES[species]),
            )

    def forward(self, x):
        return self.layers(x)


class SourceModel(nn.Module):
    def __init__(self, method):
        super().__init__()
        self.backbone = make_resnet18()
        if method == "clr":
            self.backbone.fc = nn.Sequential(
                nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 128)
            )
        else:
            self.backbone.fc = nn.Linear(512, 10)

    def forward(self, x):
        return self.backbone(x)


class MHMT(nn.Module):
    """冻结共享编码器，仅在表 5 和表 6 的对照实验中替换头或尾。"""

    def __init__(self, species, ablation="full"):
        super().__init__()
        if ablation not in ABLATIONS:
            raise ValueError(f"Unknown ablation: {ablation}")
        n_classes = SPECIES[species]
        backbone = make_resnet18()
        self.encoder = nn.Sequential(*list(backbone.children())[:-2])
        self.encoder.requires_grad_(False)
        self.encoder.eval()

        # 同一种子下先构造完整分支，保证各组中保留的模块有相同的初始权重。
        self.head = SpeciesHead(species)
        self.tail = SpeciesTail(species)
        if ablation in ("no-head", "no-head-tail"):
            self.head = nn.Identity()
        elif ablation == "resize":
            self.head = Resize((128, 128), interpolation=InterpolationMode.BILINEAR, antialias=True)
        elif ablation == "plain-head":
            a, b = (15, 9) if species == "tea" else (29, 37)
            self.head = nn.Sequential(
                conv_block(3, a, stride=2), conv_block(a, b), conv_block(b, 3),
            )

        if ablation in ("no-tail", "no-head-tail"):
            self.tail = nn.Sequential(
                nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(512, 512),
                nn.ReLU(), nn.Linear(512, n_classes),
            )
        elif ablation == "matched-mlp":
            target = sum(p.numel() for p in self.tail.parameters())
            hidden = round((target - n_classes) / (512 + 1 + n_classes))
            self.tail = nn.Sequential(
                nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(512, hidden),
                nn.ReLU(), nn.Dropout(0.3 if species == "corn" else 0.5),
                nn.Linear(hidden, n_classes),
            )

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def forward(self, x):
        return self.tail(self.encoder(self.head(x)))

    def load_source(self, path, method):
        checkpoint = torch.load(path, map_location="cpu")
        if checkpoint.get("method") != method or checkpoint.get("stage") != "pretrain":
            raise ValueError("请提供对应方法的源域预训练 checkpoint（本版本格式）。")
        source = SourceModel(method)
        source.load_state_dict(checkpoint["state_dict"], strict=True)
        encoder = nn.Sequential(*list(source.backbone.children())[:-2])
        self.encoder.load_state_dict(encoder.state_dict(), strict=True)

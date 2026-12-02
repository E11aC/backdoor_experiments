"""
ResNet-18 variants.

  resnet18       CIFAR-style ResNet-18 (3x3 stem, no max-pool). This is the standard choice for
                 32x32 inputs and what your CIFAR-10 midterm numbers (~93.7%) imply you used.
  vit_small      ViT-Small (patch 4, dim 384, 12 layers, 6 heads), trained from scratch with AdamW.
  vit_tiny       ViT-Tiny (dim 192, 3 heads): same design, about 3x faster.
  tv_resnet18    torchvision's ImageNet ResNet-18 (7x7 stride-2 stem + max-pool). This is what
                 BackdoorBench's `--model resnet18` builds. On 32x32 images it shrinks the feature
                 map to 1x1 by the last stage, so expect lower clean accuracy. Only use it if you
                 need to match BackdoorBench numbers exactly.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(nn.Conv2d(in_planes, planes, 1, stride, bias=False), nn.BatchNorm2d(planes))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class ResNet18(nn.Module):
    def __init__(self, num_classes=43):
        super().__init__()
        self.in_planes = 64
        self.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make(64, 2, 1)
        self.layer2 = self._make(128, 2, 2)
        self.layer3 = self._make(256, 2, 2)
        self.layer4 = self._make(512, 2, 2)
        self.linear = nn.Linear(512, num_classes)

    def _make(self, planes, n, stride):
        layers = []
        for s in [stride] + [1] * (n - 1):
            layers.append(BasicBlock(self.in_planes, planes, s))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer4(self.layer3(self.layer2(self.layer1(out))))
        out = F.adaptive_avg_pool2d(out, 1).flatten(1)
        return self.linear(out)


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(q, k, v)  # uses flash / memory-efficient kernels when available
        return self.proj(x.transpose(1, 2).reshape(B, N, C))


class Block(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class ViT(nn.Module):
    """Standard pre-norm ViT (Dosovitskiy et al. 2021) with a [CLS] token and learned position embeddings.

    For 32x32 inputs we use 4x4 patches -> 8x8 = 64 patch tokens + 1 [CLS] token. (The ImageNet ViT-Small
    uses 16x16 patches on 224x224 images, which would leave only 4 tokens on a 32x32 image.)
    """

    def __init__(self, img_size=32, patch=4, dim=384, depth=12, heads=6, num_classes=43):
        super().__init__()
        self.patch_embed = nn.Conv2d(3, dim, patch, patch)
        n = (img_size // patch) ** 2
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n + 1, dim))
        self.blocks = nn.Sequential(*[Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.patch_embed(x).flatten(2).transpose(1, 2)            # (B, 64, dim)
        x = torch.cat([self.cls_token.expand(x.shape[0], -1, -1), x], 1) + self.pos_embed
        x = self.norm(self.blocks(x))
        return self.head(x[:, 0])


def build_model(name, num_classes=43):
    if name == "resnet18":
        return ResNet18(num_classes)
    if name == "tv_resnet18":
        return torchvision.models.resnet18(num_classes=num_classes)
    if name == "vit_small":   # ViT-S: 384 dim, 12 layers, 6 heads, ~21M params (ResNet-18 is ~11M)
        return ViT(dim=384, depth=12, heads=6, num_classes=num_classes)
    if name == "vit_tiny":    # ViT-Ti: 192 dim, 12 layers, 3 heads, ~5M params, ~3-4x faster than ViT-S
        return ViT(dim=192, depth=12, heads=3, num_classes=num_classes)
    raise ValueError(name)


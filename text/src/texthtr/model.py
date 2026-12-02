"""de-htr-web-v2 re-implemented in PyTorch so it matches the shipped ONNX graph exactly.

image [B,1,64,W] in [0,1] (white=1) -> logits [B,T,112] raw (T = W/4).
Graph: gray->3ch, ImageNet normalise, ResNet18 stem+layer1..3 (BN fused into conv, bias=True),
maxpool stride (2,1), layer2 stride 2, layer3 stride (2,1), 1x1 conv 256->1536 + ReLU,
mean over height, 3x BiLSTM(256), Linear 512->112.
"""
import json
from pathlib import Path
import torch
import torch.nn as nn

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def load_alphabet(cfg_path):
    cfg = json.load(open(cfg_path, encoding="utf-8"))
    return cfg["alphabet"]


class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1)
        self.downsample = nn.Conv2d(cin, cout, 1, stride) if (stride != (1, 1) and stride != 1) or cin != cout else None
        self.relu = nn.ReLU(inplace=False)

    def forward(self, x):
        y = self.conv2(self.relu(self.conv1(x)))
        sc = x if self.downsample is None else self.downsample(x)
        return self.relu(y + sc)


class DeHTR2(nn.Module):
    def __init__(self, n_classes=112, hidden=256):
        super().__init__()
        self.n_classes = n_classes
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3)
        self.pool = nn.MaxPool2d(3, stride=(2, 1), padding=1)
        self.layer1 = nn.Sequential(Block(64, 64, 1), Block(64, 64, 1))
        self.layer2 = nn.Sequential(Block(64, 128, 2), Block(128, 128, 1))
        self.layer3 = nn.Sequential(Block(128, 256, (2, 1)), Block(256, 256, 1))
        self.proj = nn.Conv2d(256, 1536, 1)
        self.lstm = nn.ModuleList([
            nn.LSTM(1536, hidden, batch_first=True, bidirectional=True),
            nn.LSTM(2 * hidden, hidden, batch_first=True, bidirectional=True),
            nn.LSTM(2 * hidden, hidden, batch_first=True, bidirectional=True)])
        self.classifier = nn.Linear(2 * hidden, n_classes)

    def forward(self, image, frames=None):
        """frames: optional [B] valid frame counts (training with white-padded batches): LSTMs are length-packed."""
        x = image.expand(-1, 3, -1, -1) if image.shape[1] == 1 else image
        x = (x - self.mean) / self.std
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.layer3(self.layer2(self.layer1(x)))
        x = torch.relu(self.proj(x)).mean(2)       # [B,1536,T]
        x = x.transpose(1, 2)                       # [B,T,1536]
        T = x.shape[1]
        for l in self.lstm:
            if frames is None:
                x, _ = l(x)
            else:
                pk = nn.utils.rnn.pack_padded_sequence(x, frames.cpu().clamp(max=T), batch_first=True, enforce_sorted=False)
                x, _ = l(pk)
                x, _ = nn.utils.rnn.pad_packed_sequence(x, batch_first=True, total_length=T)
        return self.classifier(x)                   # raw logits [B,T,112]


def build_model(cfg_path=None):
    n = 113 if cfg_path is None else len(load_alphabet(cfg_path)) + 1
    return DeHTR2(n_classes=n)


def n_params(m):
    return sum(p.numel() for p in m.parameters())

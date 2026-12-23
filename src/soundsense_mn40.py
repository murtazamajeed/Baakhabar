"""
MobileNetV3 "mn40_as_ext" AudioSet model (CPU inference only).

Network and mel front end are a compact re-write of parts of EfficientAT,
https://github.com/fschmid56/EfficientAT, MIT License,
Copyright (c) 2022 Florian Schmid. Only torch is needed.
"""

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

SR = 32000
WIDTH = 4.0
EMBED_DIM = 3840
N_FFT, WIN, HOP, N_MELS, FMIN, FMAX = 1024, 800, 320, 128, 0.0, 15000.0

# (input, kernel, expanded, output, squeeze-excite, hard-swish, stride)
BLOCKS = [
    (16, 3, 16, 16, 0, 0, 1), (16, 3, 64, 24, 0, 0, 2),
    (24, 3, 72, 24, 0, 0, 1), (24, 5, 72, 40, 1, 0, 2),
    (40, 5, 120, 40, 1, 0, 1), (40, 5, 120, 40, 1, 0, 1),
    (40, 3, 240, 80, 0, 1, 2), (80, 3, 200, 80, 0, 1, 1),
    (80, 3, 184, 80, 0, 1, 1), (80, 3, 184, 80, 0, 1, 1),
    (80, 3, 480, 112, 1, 1, 1), (112, 3, 672, 112, 1, 1, 1),
    (112, 5, 672, 160, 1, 1, 2), (160, 5, 960, 160, 1, 1, 1),
    (160, 5, 960, 160, 1, 1, 1),
]


def _ch(channels, divisor=8):
    v = channels * WIDTH
    new = max(divisor, int(v + divisor / 2) // divisor * divisor)
    return new + divisor if new < 0.9 * v else new


def _conv(cin, cout, kernel=1, stride=1, groups=1, act=None):
    layers = [nn.Conv2d(cin, cout, kernel, stride, (kernel - 1) // 2,
                        groups=groups, bias=False),
              nn.BatchNorm2d(cout, eps=0.001, momentum=0.01)]
    if act is not None:
        layers.append(act())
    return nn.Sequential(*layers)


class _SE(nn.Module):
    def __init__(self, channels):
        super().__init__()
        small = max(8, int(channels // 4 + 4) // 8 * 8)
        if small < 0.9 * (channels // 4):
            small += 8
        self.fc1 = nn.Linear(channels, small)
        self.fc2 = nn.Linear(small, channels)

    def forward(self, x):
        s = torch.relu(self.fc1(x.mean((2, 3))))
        return x * torch.sigmoid(self.fc2(s))[:, :, None, None]


class _SEList(nn.Module):                  # keeps the checkpoint's key names
    def __init__(self, channels):
        super().__init__()
        self.conc_se_layers = nn.ModuleList([_SE(channels)])

    def forward(self, x):
        return self.conc_se_layers[0](x)


class _Block(nn.Module):
    def __init__(self, cin, kernel, expanded, cout, se, hs, stride):
        super().__init__()
        cin, expanded, cout = _ch(cin), _ch(expanded), _ch(cout)
        act = nn.Hardswish if hs else nn.ReLU
        layers = []
        if expanded != cin:
            layers.append(_conv(cin, expanded, act=act))
        layers.append(_conv(expanded, expanded, kernel, stride,
                            groups=expanded, act=act))
        if se:
            layers.append(_SEList(expanded))
        layers.append(_conv(expanded, cout))
        self.block = nn.Sequential(*layers)
        self.residual = stride == 1 and cin == cout

    def forward(self, x):
        y = self.block(x)
        return y + x if self.residual else y


class _Net(nn.Module):
    def __init__(self):
        super().__init__()
        last = _ch(160)
        self.features = nn.Sequential(
            _conv(1, _ch(16), 3, 2, act=nn.Hardswish),
            *[_Block(*b) for b in BLOCKS],
            _conv(last, 6 * last, act=nn.Hardswish))
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(start_dim=1),
            nn.Linear(6 * last, _ch(1280)), nn.Hardswish(), nn.Dropout(0.2),
            nn.Linear(_ch(1280), 527))

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x), x.mean((2, 3))


def mel_filters():
    """Triangular filters on the Kaldi mel scale, (N_MELS, N_FFT/2 + 1)."""
    def mel(f):
        return 1127.0 * np.log1p(np.asarray(f, dtype=np.float64) / 700.0)

    low, high = mel(FMIN), mel(FMAX)
    step = (high - low) / (N_MELS + 1)
    left = low + np.arange(N_MELS)[:, None] * step
    bins = mel(SR / N_FFT * np.arange(N_FFT // 2))[None, :]
    up = (bins - left) / step
    down = (left + 2 * step - bins) / step
    bank = np.maximum(0.0, np.minimum(up, down))
    return torch.tensor(np.pad(bank, ((0, 0), (0, 1))), dtype=torch.float32)


class Mn40:
    def __init__(self, checkpoint):
        self.net = _Net()
        state = torch.load(Path(checkpoint), map_location="cpu",
                           weights_only=True)
        self.net.load_state_dict(state)
        self.net.eval()
        self.window = torch.hann_window(WIN, periodic=False)
        self.bank = mel_filters()

    def infer(self, audio_32k):
        """(3840-D embedding, 527 AudioSet scores)."""
        x = torch.from_numpy(np.array(audio_32k, dtype=np.float32))
        x = x[1:] - 0.97 * x[:-1]                       # pre-emphasis
        spec = torch.stft(x[None], N_FFT, hop_length=HOP, win_length=WIN,
                          window=self.window, center=True,
                          return_complex=True).abs() ** 2
        logmel = (torch.log(self.bank @ spec + 0.00001) + 4.5) / 5.0
        with torch.no_grad():
            logits, emb = self.net(logmel[:, None])
        return emb[0].numpy(), torch.sigmoid(logits[0]).numpy()

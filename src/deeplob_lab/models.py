"""DeepLOB (Zhang, Zohren & Roberts, IEEE TSP 2019) and a small Transformer baseline.

Both models return raw logits. Softmax is applied only inside the loss (CrossEntropyLoss)
or at prediction time; applying it in forward() as well would squash the gradients.
"""
from __future__ import annotations

import torch
from torch import nn


def _conv(cin: int, cout: int, kernel, stride=(1, 1), act: str = "leaky", padding=0) -> list[nn.Module]:
    activation = nn.LeakyReLU(0.01) if act == "leaky" else nn.Tanh()
    return [nn.Conv2d(cin, cout, kernel, stride=stride, padding=padding), activation, nn.BatchNorm2d(cout)]


class DeepLOB(nn.Module):
    """Input (batch, 1, T, 40) -> logits (batch, 3).

    Block 1 pairs each price with its volume, block 2 pairs ask with bid at each level,
    block 3 merges all 10 levels; every block then convolves over time with (4, 1) kernels.
    """

    def __init__(self, n_classes: int = 3, filters: int = 32, inception: int = 64, lstm_hidden: int = 64):
        super().__init__()
        f, g = filters, inception
        self.block1 = nn.Sequential(*_conv(1, f, (1, 2), (1, 2)), *_conv(f, f, (4, 1)), *_conv(f, f, (4, 1)))
        self.block2 = nn.Sequential(*_conv(f, f, (1, 2), (1, 2), "tanh"), *_conv(f, f, (4, 1), act="tanh"),
                                    *_conv(f, f, (4, 1), act="tanh"))
        self.block3 = nn.Sequential(*_conv(f, f, (1, 10)), *_conv(f, f, (4, 1)), *_conv(f, f, (4, 1)))
        # Inception: three parallel paths over time, padded so the time length is kept.
        self.inc1 = nn.Sequential(*_conv(f, g, (1, 1)), *_conv(g, g, (3, 1), padding=(1, 0)))
        self.inc2 = nn.Sequential(*_conv(f, g, (1, 1)), *_conv(g, g, (5, 1), padding=(2, 0)))
        self.inc3 = nn.Sequential(nn.MaxPool2d((3, 1), stride=(1, 1), padding=(1, 0)), *_conv(f, g, (1, 1)))
        self.lstm = nn.LSTM(input_size=3 * g, hidden_size=lstm_hidden, batch_first=True)
        self.head = nn.Linear(lstm_hidden, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block3(self.block2(self.block1(x)))            # (B, f, T', 1)
        x = torch.cat([self.inc1(x), self.inc2(x), self.inc3(x)], dim=1)  # (B, 3g, T', 1)
        x = x.squeeze(-1).transpose(1, 2)                       # (B, T', 3g)
        out, _ = self.lstm(x)
        return self.head(out[:, -1])


class LOBTransformer(nn.Module):
    """A small encoder-only Transformer over the T snapshots. Input (batch, 1, T, 40)."""

    def __init__(self, T: int = 100, n_features: int = 40, d_model: int = 64, heads: int = 4,
                 layers: int = 2, dropout: float = 0.1, n_classes: int = 3):
        super().__init__()
        self.proj = nn.Linear(n_features, d_model)
        self.pos = nn.Parameter(torch.zeros(1, T, d_model))
        layer = nn.TransformerEncoderLayer(d_model, heads, dim_feedforward=4 * d_model,
                                           dropout=dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x.squeeze(1)) + self.pos[:, : x.shape[2]]
        x = self.encoder(x)
        return self.head(self.norm(x[:, -1]))  # predict from the latest snapshot's token


def build_model(name: str, T: int = 100) -> nn.Module:
    if name == "deeplob":
        return DeepLOB()
    if name == "transformer":
        return LOBTransformer(T=T)
    raise ValueError(f"unknown model {name!r}; use 'deeplob' or 'transformer'")

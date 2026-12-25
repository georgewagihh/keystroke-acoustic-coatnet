"""Lightweight hybrid CoAtNet for keystroke-sound classification (paper Table 3 / Fig. 2).

Layer stack (``C`` = number of classes)::

    input (B, 1, 128, T)
    1. Conv2d(1, 32, kernel_size=3, padding=1)                      ->  320 parameters
    2. BatchNorm2d(32)                                              ->   64 parameters
    3. ReLU
    4. MaxPool2d(kernel_size=2, stride=2)                           ->  (B, 32, 64, T // 2)
    5. spatial-to-sequence: pool the frequency axis                 ->  (B, T // 2, 32)
    6. TransformerEncoder(TransformerEncoderLayer(d_model=32, nhead=8,
       dim_feedforward=2048, batch_first=True), num_layers=2)       ->  275,008 parameters
    7. masked global average pooling over the time tokens           ->  (B, 32)
    8. Linear(32, C)                                                ->  33 * C parameters

For C = 71 (HP) the total is exactly 277,735 trainable parameters.

Design notes (paper discrepancies and choices, see README):

* ``forward`` returns **raw logits**. Table 3 lists a Softmax output layer, but
  ``nn.CrossEntropyLoss`` expects logits, so softmax is applied only in ``predict_proba``.
* Step 5 is not specified in the paper beyond ``d_model = 32``. Pooling the frequency axis
  (mean by default) keeps ``d_model = 32`` with zero extra learnable parameters, which is what the
  published parameter count implies.
* No positional encoding is added because Table 3 lists none, so the paper's model is followed
  strictly. Consequently the encoder plus mean pooling is insensitive to the order of the time
  tokens; temporal order is captured only locally by the convolution.
* Zero-padded frames from dynamic batching are excluded from attention and pooling through a
  key-padding mask derived from the clip lengths. Padding invariance is exact for clips with an
  even number of frames; for odd lengths ``MaxPool2d`` drops the last frame of an unpadded clip.
"""

from __future__ import annotations

import torch
from torch import nn

from ..config import ModelConfig
from ..data.collate import pooled_padding_mask

POOL_FACTOR = 2  # MaxPool2d(2, 2) halves the time axis


class FrequencyPool(nn.Module):
    """Collapse the frequency axis and return a token sequence ``(B, T, C)``."""

    def __init__(self, mode: str = "mean") -> None:
        super().__init__()
        if mode not in {"mean", "max"}:
            raise ValueError(f"freq_pool must be 'mean' or 'max', got {mode!r}")
        self.mode = mode

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        pooled = features.mean(dim=2) if self.mode == "mean" else features.amax(dim=2)
        return pooled.transpose(1, 2)


class MaskedMeanPool(nn.Module):
    """Average tokens over time, ignoring padded positions (``True`` in the mask = padded)."""

    def forward(
        self, tokens: torch.Tensor, padding_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        if padding_mask is None:
            return tokens.mean(dim=1)
        valid = (~padding_mask).unsqueeze(-1).to(tokens.dtype)
        return (tokens * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)


class ImprovedCoAtNet(nn.Module):
    """Hybrid conv + transformer classifier from paper Table 3 / Fig. 2."""

    def __init__(self, num_classes: int, config: ModelConfig | None = None) -> None:
        super().__init__()
        cfg = config or ModelConfig()
        if num_classes < 2:
            raise ValueError("num_classes must be >= 2")
        if cfg.d_model != cfg.conv_channels:
            raise ValueError(
                "d_model must equal conv_channels: the frequency-pooled feature map provides "
                f"the tokens (got d_model={cfg.d_model}, conv_channels={cfg.conv_channels})"
            )
        if cfg.d_model % cfg.nhead != 0:
            raise ValueError("d_model must be divisible by nhead")
        self.num_classes = num_classes
        self.config = cfg
        self.conv = nn.Conv2d(1, cfg.conv_channels, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(cfg.conv_channels)
        self.act = nn.ReLU()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.to_tokens = FrequencyPool(cfg.freq_pool)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.nhead,
            dim_feedforward=cfg.dim_feedforward,
            dropout=cfg.dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=cfg.num_layers, enable_nested_tensor=False
        )
        self.seq_pool = MaskedMeanPool()
        self.classifier = nn.Linear(cfg.d_model, num_classes)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        """Return raw class logits.

        Args:
            x: ``(B, 1, n_mels, T)`` Mel-spectrograms, zero-padded along time.
            lengths: Optional ``(B,)`` true frame counts; padded frames are masked when given.
        """
        features = self.pool(self.act(self.bn(self.conv(x))))
        tokens = self.to_tokens(features)
        mask = None
        if lengths is not None:
            mask = pooled_padding_mask(lengths.to(x.device), POOL_FACTOR, tokens.shape[1])
        encoded = self.encoder(tokens, src_key_padding_mask=mask)
        return self.classifier(self.seq_pool(encoded, mask))

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        """Softmax class probabilities ``(B, C)`` (runs in eval mode, then restores the mode)."""
        was_training = self.training
        self.eval()
        try:
            return torch.softmax(self.forward(x, lengths), dim=-1)
        finally:
            self.train(was_training)


def build_model(num_classes: int, config: ModelConfig | None = None) -> ImprovedCoAtNet:
    """Create the Table 3 model for ``num_classes`` classes."""
    return ImprovedCoAtNet(num_classes, config)


def count_parameters(module: nn.Module, trainable_only: bool = True) -> int:
    """Count (trainable) parameters of a module."""
    return sum(p.numel() for p in module.parameters() if p.requires_grad or not trainable_only)

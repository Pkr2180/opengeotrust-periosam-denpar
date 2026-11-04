"""v3 models. One shared ResNet-34 encoder (ImageNet) + task decoders; MC-dropout via forward hooks on decoder blocks.

`MultiTaskV3`   tooth + crest + CEJ/apex heads; `kp_dropout`, `dropout` and `kp_sigmoid` are explicit so each landmark-head
                candidate (K0..K3) is a pure configuration, not a code fork.
`SingleTaskV3`  crest head only. `arch` in {unet, unetpp, manet}; `dropout` applies to the decoder blocks when the
                decoder exposes a block list (U-Net, MAnet); UNet++ has none and is run without MC-dropout (stated in the paper).
"""
from __future__ import annotations

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn


class _HookedDecoder(nn.Module):
    def __init__(self, decoder: nn.Module, p: float):
        super().__init__()
        self.decoder, self.p = decoder, p
        self.drop = nn.Dropout2d(p=p)
        self.n_hooked = 0
        if p > 0 and hasattr(decoder, "blocks") and isinstance(decoder.blocks, (nn.ModuleList, list)):
            for blk in decoder.blocks:
                blk.register_forward_hook(lambda _m, _i, out: self.drop(out))
                self.n_hooked += 1

    def forward(self, feats):
        return self.decoder(feats)


def _unet(encoder_weights, in_channels=1, channels=(256, 128, 64, 32, 16)):
    return smp.Unet(encoder_name="resnet34", encoder_weights=encoder_weights, in_channels=in_channels,
                    classes=2, decoder_channels=channels)


class MultiTaskV3(nn.Module):
    def __init__(self, encoder_weights: str | None = "imagenet", dropout: float = 0.30,
                 kp_dropout: float | None = None, kp_sigmoid: bool = False, in_channels: int = 1):
        super().__init__()
        base = _unet(encoder_weights, in_channels)
        self.encoder = base.encoder
        kp_dropout = dropout if kp_dropout is None else kp_dropout
        self.tooth_decoder = _HookedDecoder(_unet(None, in_channels).decoder, dropout)
        self.bone_decoder = _HookedDecoder(_unet(None, in_channels).decoder, dropout)
        self.kp_decoder = _HookedDecoder(_unet(None, in_channels).decoder, kp_dropout)
        c = 16
        self.tooth_head, self.bone_head, self.kp_head = (nn.Conv2d(c, 2, 1) for _ in range(3))
        self.kp_sigmoid = kp_sigmoid

    def forward(self, x):
        f = self.encoder(x)
        kp = self.kp_head(self.kp_decoder(f))
        return dict(tooth_logits=self.tooth_head(self.tooth_decoder(f)),
                    bone_logits=self.bone_head(self.bone_decoder(f)),
                    kp_logits=kp, kp_heatmaps=torch.sigmoid(kp) if self.kp_sigmoid else kp)


class SingleTaskV3(nn.Module):
    def __init__(self, arch: str = "unet", encoder_weights: str | None = "imagenet", dropout: float = 0.30,
                 in_channels: int = 1):
        super().__init__()
        kw = dict(encoder_name="resnet34", encoder_weights=encoder_weights, in_channels=in_channels, classes=2)
        a = arch.lower()
        net = {"unet": smp.Unet, "unetpp": smp.UnetPlusPlus, "manet": smp.MAnet}[a](**kw)
        self.encoder = net.encoder
        self.decoder = _HookedDecoder(net.decoder, dropout if a != "unetpp" else 0.0)
        self.head = net.segmentation_head
        self.arch, self.dropout_active = a, (dropout > 0 and a != "unetpp")

    def forward(self, x):
        return dict(bone_logits=self.head(self.decoder(self.encoder(x))))


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def set_mc_dropout(model: nn.Module, on: bool):
    """Switch only Dropout2d layers to train mode (BatchNorm stays in eval)."""
    for m in model.modules():
        if isinstance(m, nn.Dropout2d):
            m.train(on)

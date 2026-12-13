
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.checkpoint import checkpoint


def make_norm(channels, num_groups=8):
    if channels % num_groups != 0:
        raise ValueError(
            f"Channels ({channels}) must be divisible "
            f"by num_groups ({num_groups})"
        )

    return nn.GroupNorm(
        num_groups=num_groups,
        num_channels=channels,
    )


class ConvBlock(nn.Module):
    """Two convolution layers with GroupNorm and ReLU."""

    def __init__(
        self,
        in_channels,
        out_channels,
        gradient_checkpointing=True,
    ):
        super().__init__()

        self.gradient_checkpointing = gradient_checkpointing

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            make_norm(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            make_norm(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        if (
            self.gradient_checkpointing
            and self.training
            and torch.is_grad_enabled()
        ):
            return checkpoint(
                self.block,
                x,
                use_reentrant=False,
            )

        return self.block(x)


class Encoder(nn.Module):
    """Shared U-Net encoder."""

    def __init__(
        self,
        in_channels=3,
        base_channels=32,
        gradient_checkpointing=True,
    ):
        super().__init__()

        self.enc1 = ConvBlock(
            in_channels,
            base_channels,
            gradient_checkpointing,
        )

        self.enc2 = ConvBlock(
            base_channels,
            base_channels * 2,
            gradient_checkpointing,
        )

        self.enc3 = ConvBlock(
            base_channels * 2,
            base_channels * 4,
            gradient_checkpointing,
        )

        self.enc4 = ConvBlock(
            base_channels * 4,
            base_channels * 8,
            gradient_checkpointing,
        )

        self.pool = nn.MaxPool2d(2)

        self.bottleneck = ConvBlock(
            base_channels * 8,
            base_channels * 16,
            gradient_checkpointing,
        )

    def forward(self, x):
        x1 = self.enc1(x)
        x2 = self.enc2(self.pool(x1))
        x3 = self.enc3(self.pool(x2))
        x4 = self.enc4(self.pool(x3))

        bottleneck = self.bottleneck(self.pool(x4))

        return x1, x2, x3, x4, bottleneck


class Decoder(nn.Module):
    """Independent decoder for one PBR map."""

    def __init__(
        self,
        base_channels=32,
        gradient_checkpointing=True,
    ):
        super().__init__()

        self.up4 = ConvBlock(
            base_channels * 16 + base_channels * 8,
            base_channels * 8,
            gradient_checkpointing,
        )

        self.up3 = ConvBlock(
            base_channels * 8 + base_channels * 4,
            base_channels * 4,
            gradient_checkpointing,
        )

        self.up2 = ConvBlock(
            base_channels * 4 + base_channels * 2,
            base_channels * 2,
            gradient_checkpointing,
        )

        self.up1 = ConvBlock(
            base_channels * 2 + base_channels,
            base_channels,
            gradient_checkpointing,
        )

    @staticmethod
    def upsample_and_concat(x, skip):
        x = F.interpolate(
            x,
            size=skip.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        return torch.cat([x, skip], dim=1)

    def forward(self, features):
        x1, x2, x3, x4, bottleneck = features

        x = self.upsample_and_concat(bottleneck, x4)
        x = self.up4(x)

        x = self.upsample_and_concat(x, x3)
        x = self.up3(x)

        x = self.upsample_and_concat(x, x2)
        x = self.up2(x)

        x = self.upsample_and_concat(x, x1)
        x = self.up1(x)

        return x


class MultiHeadUNet(nn.Module):
    """
    Multi-task U-Net for PBR texture generation.

    Normalization: GroupNorm with 8 groups.
    Gradient checkpointing: enabled by default during training.

    Input:
        RGB image [B, 3, H, W]

    Output:
        albedo    [B, 3, H, W], range [0, 1]
        normal    [B, 3, H, W], range [-1, 1]
        roughness [B, 1, H, W], range [0, 1]
        height    [B, 1, H, W], range [0, 1]
    """

    def __init__(
        self,
        in_channels=3,
        base_channels=32,
        gradient_checkpointing=True,
    ):
        super().__init__()

        self.gradient_checkpointing = gradient_checkpointing

        self.encoder = Encoder(
            in_channels=in_channels,
            base_channels=base_channels,
            gradient_checkpointing=gradient_checkpointing,
        )

        self.decoders = nn.ModuleDict({
            "albedo": Decoder(
                base_channels,
                gradient_checkpointing,
            ),
            "normal": Decoder(
                base_channels,
                gradient_checkpointing,
            ),
            "roughness": Decoder(
                base_channels,
                gradient_checkpointing,
            ),
            "height": Decoder(
                base_channels,
                gradient_checkpointing,
            ),
        })

        self.heads = nn.ModuleDict({
            "albedo": nn.Conv2d(
                base_channels, 3, kernel_size=1
            ),
            "normal": nn.Conv2d(
                base_channels, 3, kernel_size=1
            ),
            "roughness": nn.Conv2d(
                base_channels, 1, kernel_size=1
            ),
            "height": nn.Conv2d(
                base_channels, 1, kernel_size=1
            ),
        })

    def forward(self, x):
        features = self.encoder(x)

        albedo_features = self.decoders["albedo"](features)
        normal_features = self.decoders["normal"](features)
        roughness_features = self.decoders["roughness"](features)
        height_features = self.decoders["height"](features)

        albedo = torch.sigmoid(
            self.heads["albedo"](albedo_features)
        )

        normal = torch.tanh(
            self.heads["normal"](normal_features)
        )

        roughness = torch.sigmoid(
            self.heads["roughness"](roughness_features)
        )

        height = torch.sigmoid(
            self.heads["height"](height_features)
        )

        return {
            "albedo": albedo,
            "normal": normal,
            "roughness": roughness,
            "height": height,
        }

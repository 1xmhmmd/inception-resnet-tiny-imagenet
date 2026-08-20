"""Custom Inception-Residual CNN for Tiny ImageNet."""

from __future__ import annotations

from typing import Callable, Sequence

import torch
from torch import Tensor, nn


class InceptionModule(nn.Module):
    """Three-path Inception-style block with 1x1, k3xk3 and k5xk5 paths."""

    def __init__(
        self,
        in_channels: int,
        filters_1x1: int,
        filters_3x3_reduce: int,
        filters_3x3: int,
        filters_5x5_reduce: int,
        filters_5x5: int,
        kernel_sizes: Sequence[int] = (1, 3, 5),
        activation: nn.Module | None = None,
    ) -> None:
        super().__init__()
        if len(kernel_sizes) != 3:
            raise ValueError("kernel_sizes must contain exactly three values")

        k1, k3, k5 = kernel_sizes
        if any(k < 1 or k % 2 == 0 for k in kernel_sizes):
            raise ValueError("All kernel sizes must be positive odd integers")

        self.path1 = nn.Conv2d(in_channels, filters_1x1, kernel_size=k1, padding=k1 // 2)
        self.path2_reduce = nn.Conv2d(in_channels, filters_3x3_reduce, kernel_size=1)
        self.path2 = nn.Conv2d(
            filters_3x3_reduce, filters_3x3, kernel_size=k3, padding=k3 // 2
        )
        self.path3_reduce = nn.Conv2d(in_channels, filters_5x5_reduce, kernel_size=1)
        self.path3 = nn.Conv2d(
            filters_5x5_reduce, filters_5x5, kernel_size=k5, padding=k5 // 2
        )
        self.activation = activation or nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        path1 = self.activation(self.path1(x))
        path2 = self.activation(self.path2_reduce(x))
        path2 = self.activation(self.path2(path2))
        path3 = self.activation(self.path3_reduce(x))
        path3 = self.activation(self.path3(path3))
        return torch.cat((path1, path2, path3), dim=1)


class InceptionResidualBlock(nn.Module):
    """Inception module followed by a projection skip connection."""

    def __init__(
        self,
        in_channels: int,
        inception_filters: Sequence[int],
        kernel_sizes: Sequence[int],
        use_bn: bool = True,
        activation: nn.Module | None = None,
    ) -> None:
        super().__init__()
        if len(inception_filters) != 5:
            raise ValueError("inception_filters must contain five values")

        f1, f3r, f3, f5r, f5 = inception_filters
        out_channels = f1 + f3 + f5
        self.inception = InceptionModule(
            in_channels, f1, f3r, f3, f5r, f5, kernel_sizes, activation
        )
        self.skip = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels) if use_bn else nn.Identity()
        self.activation = activation or nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        return self.activation(self.bn(self.inception(x) + self.skip(x)))


class CustomInceptionResNet(nn.Module):
    """Configurable custom CNN inspired by Inception and ResNet.

    The original academic implementation used 64x64 Tiny ImageNet inputs and
    a max-pooling operation after every Inception-Residual block. This version
    keeps that design while replacing hard-coded flatten dimensions with
    AdaptiveAvgPool2d, making the model reusable with different input sizes.
    """

    def __init__(
        self,
        inception_configs: Sequence[Sequence[int]],
        kernel_sizes_list: Sequence[Sequence[int]],
        fc_arch: Sequence[int] = (1024, 512, 256),
        use_bn: bool = True,
        dropout_rate: float = 0.2,
        pool_size: int = 2,
        pool_stride: int = 2,
        num_classes: int = 200,
        activation_factory: Callable[[], nn.Module] = lambda: nn.LeakyReLU(0.1, inplace=True),
    ) -> None:
        super().__init__()
        if len(inception_configs) != len(kernel_sizes_list):
            raise ValueError("Each block needs a corresponding kernel-size configuration")
        if not inception_configs:
            raise ValueError("At least one Inception-Residual block is required")

        self.blocks = nn.ModuleList()
        self.pools = nn.ModuleList()
        in_channels = 3

        for config, kernels in zip(inception_configs, kernel_sizes_list):
            activation = activation_factory()
            self.blocks.append(
                InceptionResidualBlock(
                    in_channels,
                    config,
                    kernels,
                    use_bn=use_bn,
                    activation=activation,
                )
            )
            f1, _, f3, _, f5 = config
            in_channels = f1 + f3 + f5
            self.pools.append(nn.MaxPool2d(kernel_size=pool_size, stride=pool_stride))

        self.global_pool = nn.Identity()
        self.fc_layers = nn.ModuleList()
        self.bn_layers = nn.ModuleList()
        self.dropout = nn.Dropout(dropout_rate) if dropout_rate > 0 else nn.Identity()

        # Infer the flattened feature size from the actual block/pooling stack.
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 64, 64)
            features = dummy
            for block, pool in zip(self.blocks, self.pools):
                features = pool(block(features))
            input_size = features.flatten(1).shape[1]
        for hidden_size in fc_arch:
            self.fc_layers.append(nn.Linear(input_size, hidden_size))
            self.bn_layers.append(nn.BatchNorm1d(hidden_size) if use_bn else nn.Identity())
            input_size = hidden_size

        self.output = nn.Linear(input_size, num_classes)
        self.output_bn = nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        for block, pool in zip(self.blocks, self.pools):
            x = pool(block(x))
        x = torch.flatten(self.global_pool(x), 1)
        for fc, bn in zip(self.fc_layers, self.bn_layers):
            x = fc(x)
            x = bn(x)
            x = torch.nn.functional.leaky_relu(x, negative_slope=0.1)
            x = self.dropout(x)
        return self.output(x)


def build_default_model(
    num_blocks: int = 3,
    base_filters: int = 64,
    k3: int = 3,
    k5: int = 5,
    fc_arch: Sequence[int] = (1024, 512, 256),
    use_bn: bool = True,
    dropout_rate: float = 0.2,
    num_classes: int = 200,
) -> CustomInceptionResNet:
    """Build the architecture used as the main portfolio baseline."""
    configs = []
    kernels = []
    for i in range(num_blocks):
        f = base_filters * (2**i)
        configs.append((f, f // 2, f, f // 4, f))
        kernels.append((1, k3, k5))

    return CustomInceptionResNet(
        inception_configs=configs,
        kernel_sizes_list=kernels,
        fc_arch=fc_arch,
        use_bn=use_bn,
        dropout_rate=dropout_rate,
        num_classes=num_classes,
    )

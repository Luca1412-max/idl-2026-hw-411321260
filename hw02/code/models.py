import torch
import torch.nn as nn


class MLP(nn.Module):
    """攤平後的多層感知器（輸入 28x28 -> 784 維）"""

    def __init__(self, input_dim: int = 784, hidden_dims=(512, 128), num_classes: int = 24):
        super().__init__()
        layers = [nn.Flatten()]
        in_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.ReLU())
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CNN(nn.Module):
    """2 層「卷積 + ReLU + 最大池化」+ 全連接分類層（輸入 1x28x28）"""

    def __init__(self, num_classes: int = 24):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: (1, 28, 28) -> (32, 28, 28) -> (32, 14, 14)
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Block 2: (32, 14, 14) -> (64, 14, 14) -> (64, 7, 7)
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.classifier(x)
        return x


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def print_model_summary(model: nn.Module, name: str, input_shape: tuple) -> None:
    print(f"\n=== {name} ===")
    print(f"Input shape: {input_shape}")
    x = torch.zeros(1, *input_shape)
    total = 0

    for layer_name, module in model.named_modules():
        if layer_name == "" or isinstance(module, nn.Sequential):
            continue
        x = module(x)
        params = sum(p.numel() for p in module.parameters(recurse=False))
        total += params
        print(f"{layer_name:18s} | out={str(tuple(x.shape[1:])):15s} | params={params:,}")

    actual_total = count_parameters(model)
    print(f"Total params (sum layers): {total:,}")
    print(f"Total params (model)     : {actual_total:,}")
    assert total == actual_total, "參數加總不一致！"


if __name__ == "__main__":
    mlp = MLP(input_dim=784, hidden_dims=(512, 128), num_classes=24)
    cnn = CNN(num_classes=24)
    print_model_summary(mlp, "MLP (784-512-128-24)", (1, 28, 28))
    print_model_summary(cnn, "CNN (2x Conv-ReLU-Pool + FC)", (1, 28, 28))
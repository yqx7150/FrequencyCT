import torch
import torch.nn as nn
import torch.nn.init as init


class FrequencyCTNet(nn.Module):
    def __init__(self, in_channels: int = 1, features: int = 64) -> None:
        super().__init__()
        self.activation = nn.LeakyReLU(negative_slope=0.2, inplace=True)
        self.hidden = nn.ModuleList(
            [
                nn.Conv2d(in_channels, features, 3, padding=1),
                nn.Conv2d(features, features, 3, padding=1),
                nn.Conv2d(features, features, 3, padding=1),
                nn.Conv2d(features, features, 3, padding=1),
                nn.Conv2d(features, features, 3, padding=1),
            ]
        )
        self.output = nn.Conv2d(features, in_channels, 1)
        self._initialize_weights()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.hidden:
            x = self.activation(layer(x))
        return torch.clamp_min(self.output(x), 0.0)

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                init.orthogonal_(module.weight)
                if module.bias is not None:
                    init.constant_(module.bias, 0.0)

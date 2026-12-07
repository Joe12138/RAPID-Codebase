from typing import Optional

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence


class BasicConv1d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        norm: bool = True,
        act: bool = True,
        padding: int = 0,
        stride: int = 1,
        dilation: int = 1,
    ) -> None:
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.padding = int(padding)
        self.stride = int(stride)
        self.dilation = int(dilation)
        layers = [
            nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size=self.kernel_size,
                padding=self.padding,
                stride=self.stride,
                dilation=self.dilation,
            )
        ]
        if norm:
            layers.append(nn.BatchNorm1d(out_channels))
        if act:
            layers.append(nn.ReLU(inplace=True))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def output_length(self, input_lengths: torch.Tensor) -> torch.Tensor:
        """Compute per-sample sequence length after this Conv1d."""
        lengths = input_lengths.to(dtype=torch.long)
        k = self.kernel_size
        p = self.padding
        s = self.stride
        d = self.dilation
        return ((lengths + 2 * p - d * (k - 1) - 1) // s + 1).clamp(min=1)


class RouteEncoder(nn.Module):
    """Encode agent-centric route polylines into a fixed-size embedding."""

    def __init__(
        self,
        hidden_dim: int,
        route_input_dim: int = 2,
        route_embed_size: int = 64,
        route_enc_size: Optional[int] = None,
        route_lstm_layers: int = 1,
    ) -> None:
        super().__init__()
        enc_size = hidden_dim if route_enc_size is None else route_enc_size
        # padding=1 keeps conv output length equal to input length for kernel_size=3,
        # which simplifies pack_padded_sequence lengths and handles short routes safely.
        self.temp_conv = BasicConv1d(
            in_channels=route_input_dim,
            out_channels=route_embed_size,
            kernel_size=3,
            norm=True,
            act=True,
            padding=1,
        )
        self.lstm = nn.LSTM(
            input_size=route_embed_size,
            hidden_size=enc_size,
            num_layers=route_lstm_layers,
            batch_first=False,
        )
        self.proj = nn.Sequential(
            nn.Linear(enc_size, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
        )

    def _effective_lengths(
        self,
        batch_size: int,
        num_points: int,
        route_mask: Optional[torch.Tensor],
        device: torch.device,
    ) -> torch.Tensor:
        if route_mask is not None:
            return route_mask.long().sum(dim=1).clamp(min=1)
        return torch.full((batch_size,), num_points, dtype=torch.long, device=device)

    def forward(
        self,
        route_points: torch.Tensor,
        route_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # route_points: [B, P, 2]
        batch_size, num_points, _ = route_points.shape
        lengths = self._effective_lengths(batch_size, num_points, route_mask, route_points.device)

        x = route_points
        if route_mask is not None:
            x = x.masked_fill(~route_mask.unsqueeze(-1), 0.0)

        x = x.permute(0, 2, 1)  # [B, 2, P]
        x = self.temp_conv(x)   # [B, embed_size, P_conv]
        conv_lengths = self.temp_conv.output_length(lengths).clamp(max=x.size(-1))

        x = x.permute(2, 0, 1)  # [P_conv, B, embed_size]
        packed = pack_padded_sequence(
            x,
            lengths=conv_lengths.detach().cpu(),
            enforce_sorted=False,
        )
        _, (hidden_n, _) = self.lstm(packed)
        if hidden_n.dim() == 3:
            hidden_n = hidden_n[-1]
        return self.proj(hidden_n)

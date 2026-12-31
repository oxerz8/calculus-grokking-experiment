from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class _TransformerBlockWithoutLayerNorm(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ff_width: int,
        dropout: float,
        activation: str,
    ) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.linear1 = nn.Linear(d_model, 4 * d_model)
        self.linear2 = nn.Linear(4 * d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(
        self,
        hidden: torch.Tensor,
        causal_mask: torch.Tensor,
        key_padding_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        attention_output = self.self_attn(
            hidden,
            hidden,
            hidden,
            attn_mask=causal_mask,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )[0]
        hidden = hidden + self.dropout1(attention_output)
        feed_forward = self.linear2(
            self.dropout(self.activation(self.linear1(hidden)))
        )
        return hidden + self.dropout2(feed_forward)


class TinyCausalTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        max_seq_len: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.1,
        layer_norm: bool = True,
        activation: str = "relu",
        ff_width: int | None = None,
    ) -> None:
        super().__init__()
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if activation not in ("relu", "gelu"):
            raise ValueError("activation must be 'relu' or 'gelu'")
        ff_width = 4 * d_model if ff_width is None else ff_width
        if ff_width < 1:
            raise ValueError("ff_width must be positive")
        self.max_seq_len = max_seq_len
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.position_embedding = nn.Embedding(max_seq_len, d_model)
        if layer_norm:
            layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=ff_width,
                dropout=dropout,
                batch_first=True,
                norm_first=True,
                activation=activation,
            )
            self.transformer: nn.Module = nn.TransformerEncoder(
                layer, num_layers=n_layers, enable_nested_tensor=False
            )
        else:
            self.transformer = nn.ModuleList(
                [
                    _TransformerBlockWithoutLayerNorm(
                        d_model, n_heads, ff_width, dropout, activation
                    )
                    for _ in range(n_layers)
                ]
            )
        self.output_norm = nn.LayerNorm(d_model) if layer_norm else nn.Identity()
        self.output = nn.Linear(d_model, vocab_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sequence_length = input_ids.shape[1]
        if sequence_length > self.max_seq_len:
            raise ValueError(
                f"input length {sequence_length} exceeds max_seq_len {self.max_seq_len}"
            )
        if position_ids is None:
            position_ids = torch.arange(
                sequence_length, device=input_ids.device
            ).unsqueeze(0)
        elif position_ids.shape != input_ids.shape:
            raise ValueError("position_ids must match the shape of input_ids")
        hidden = self.token_embedding(input_ids) + self.position_embedding(position_ids)
        causal_mask = torch.triu(
            torch.ones(sequence_length, sequence_length, device=input_ids.device, dtype=torch.bool),
            diagonal=1,
        )
        if isinstance(self.transformer, nn.TransformerEncoder):
            hidden = self.transformer(
                hidden, mask=causal_mask, src_key_padding_mask=key_padding_mask
            )
        else:
            for layer in self.transformer:
                hidden = layer(hidden, causal_mask, key_padding_mask)
        hidden = self.output_norm(hidden)
        return self.output(hidden), hidden

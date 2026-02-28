from typing import Literal

import torch
import torch.nn.functional as F
from einops import rearrange
from causal_conv1d import causal_conv1d_fn

from src.models.components.network_blocks.flashbla_attention import linear_attention


class RMSNormGated(torch.nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.rms_norm = torch.nn.RMSNorm(dim, eps=eps)

    def forward(self, embeddings: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        dtype = embeddings.dtype
        embeddings = self.rms_norm(embeddings) * torch.nn.functional.silu(gate)
        return embeddings.to(dtype)


class LinearAttention(torch.nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        num_heads: int | None = None,
        d_kv: int | None = None,
        conv_kernel_size: int = 4,
        conv_activation: Literal["silu", "swish"] | None = None,
        prepadded: bool = True,
        eps: float = 1e-4,
        normalization: Literal["rmsnorm", "rmsnorm_gated"] | None = None,
        use_gate: bool = True,
        use_conv1d: bool = True,
    ):
        super().__init__()
        self.eps = eps
        self.normalization = normalization

        self.embedding_dim = embedding_dim
        self.num_heads = num_heads or embedding_dim // 64
        if d_kv is not None:
            self.head_dim = d_kv
            self.attention_inner_dim = self.num_heads * self.head_dim
        else:
            assert embedding_dim % self.num_heads == 0, "embedding_dim must be divisible by num_heads when d_kv is not set"
            self.head_dim = embedding_dim // self.num_heads
            self.attention_inner_dim = embedding_dim

        self.q = torch.nn.Linear(embedding_dim, self.attention_inner_dim)
        self.k = torch.nn.Linear(embedding_dim, self.attention_inner_dim)
        self.v = torch.nn.Linear(embedding_dim, self.attention_inner_dim)

        if self.normalization == "rmsnorm_gated":
            self.z = torch.nn.Linear(embedding_dim, self.attention_inner_dim)

        if use_gate:
            self.gate = torch.nn.Sequential(
                torch.nn.Linear(embedding_dim, embedding_dim),
                torch.nn.ReLU(),
                torch.nn.Linear(embedding_dim, self.num_heads),
            )
        else:
            self.gate = None

        if use_conv1d:
            self.conv1d = torch.nn.Conv1d(
                in_channels=embedding_dim,
                out_channels=embedding_dim,
                bias=False,
                kernel_size=conv_kernel_size,
                groups=embedding_dim,
                padding=conv_kernel_size - 1,
            )
            self.conv_activation = conv_activation
        else:
            self.conv1d = None
            self.conv_activation = None

        if self.normalization == "rmsnorm":
            self.norm = torch.nn.RMSNorm(self.head_dim)
        elif self.normalization == "rmsnorm_gated":
            self.norm = RMSNormGated(self.head_dim)
        else:
            assert self.normalization is None
            self.norm = None

        self.out = torch.nn.Linear(self.attention_inner_dim, embedding_dim)

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:

        if self.conv1d is not None:
            embeddings = rearrange(embeddings, "b l d -> b d l")

            embeddings: torch.Tensor = causal_conv1d_fn(
                x=embeddings,
                weight=self.conv1d.weight.squeeze(1),
                bias=self.conv1d.bias,
                activation=self.conv_activation,
                seq_idx=None,
            )

            embeddings = rearrange(embeddings, "b d l -> b l d").contiguous()
            assert embeddings.is_contiguous()

        # projections
        query = rearrange(self.q(embeddings), "b l (h d) -> b l h d", h=self.num_heads)
        key = rearrange(self.k(embeddings), "b l (h d) -> b l h d", h=self.num_heads)
        value = rearrange(self.v(embeddings), "b l (h d) -> b l h d", h=self.num_heads)

        query = torch.nn.functional.elu(query) + 1.0
        key = torch.nn.functional.elu(key) + 1.0

        if self.gate is not None:
            gate = self.gate(embeddings)
            gate = torch.nn.functional.softmax(gate, dim=1)
            key = (key * gate.unsqueeze(-1)).to(key.dtype)

        output = linear_attention(query, key, value)

        if self.normalization == "rmsnorm_gated":
            assert self.norm is not None
            z = rearrange(self.z(embeddings), "b l (h d) -> b l h d", h=self.num_heads)
            output = self.norm(output, z)
        elif self.normalization == "rmsnorm":
            assert self.norm is not None
            output = self.norm(output)

        output = rearrange(output, "b l h d -> b l (h d)")
        output = self.out(output)

        return output

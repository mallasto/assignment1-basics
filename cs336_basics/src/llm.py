import numpy as np
import torch
from einops import einsum, rearrange
from torch.nn import Module, Parameter


class Linear(Module):

    def __init__(
        self,
        in_features: int,
        out_features: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()

        self.W = Parameter(
            torch.empty(
                in_features,
                out_features,
                device=device,
                dtype=dtype,
            )
        )

        mu = 0
        sigma = float(np.sqrt(2 / (in_features + out_features)))
        bound = 3 * sigma

        torch.nn.init.trunc_normal_(
            self.W,
            mean=mu,
            std=sigma,
            a=-bound,
            b=bound,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return einsum(
            self.W, x, "in_features out_features, ... in_features -> ... out_features"
        )


class Embedding(Module):

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()

        self.embedding_matrix = Parameter(
            torch.empty(
                num_embeddings,
                embedding_dim,
                device=device,
                dtype=dtype,
            )
        )
        torch.nn.init.trunc_normal_(self.embedding_matrix, mean=0, std=1, a=-3, b=3)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        # token_ids is (batch, sequence_size)

        return self.embedding_matrix[token_ids]


class RMSNorm(Module):

    def __init__(
        self,
        d_model: int,
        eps: float = 1e-5,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()

        self.d_model = d_model
        self.eps = eps
        self.g = Parameter(torch.ones(d_model, device=device, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x is (batch_size, sequence_length, d_model)
        in_dtype = x.dtype
        x = x.to(torch.float32)

        rms_x = torch.sqrt(x.square().mean(dim=-1, keepdim=True) + self.eps)
        result = (x / rms_x) * self.g

        return result.to(in_dtype)


class SiLU(Module):

    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x * torch.sigmoid(x)


class SwiGLU(Module):
    def __init__(
        self,
        d_model: int,
        d_ff: int | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()

        self.d_model = d_model
        self.dff = (
            d_ff if d_ff is not None else int((round((8 / 3) * d_model) / 64) * 64)
        )

        self.silu = SiLU()

        self.W1 = Linear(self.d_model, self.dff, device=device, dtype=dtype)
        self.W2 = Linear(self.dff, self.d_model, device=device, dtype=dtype)
        self.W3 = Linear(self.d_model, self.dff, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.W2(self.silu(self.W1(x)) * (self.W3(x)))


class RotaryPositionalEmbedding(Module):
    pe_sin: torch.Tensor
    pe_cos: torch.Tensor

    def __init__(
        self,
        theta: float,
        d_k: int,
        max_seq_len: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()

        self.theta = theta
        self.d_k = d_k
        self.max_seq_len = max_seq_len

        thetas = torch.tensor(
            [
                [self.get_theta(i, k + 1) for i in range(self.max_seq_len)]
                for k in range(self.d_k // 2)
            ],
            device=device,
            dtype=dtype,
        )

        pe_sin = torch.sin(thetas).transpose(0, 1)
        pe_cos = torch.cos(thetas).transpose(0, 1)

        self.register_buffer("pe_sin", pe_sin, persistent=False)
        self.register_buffer("pe_cos", pe_cos, persistent=False)

        return None

    def get_theta(self, i: int, k: int) -> float:
        return i / (self.theta ** ((2 * k - 2) / self.d_k))

    def forward(
        self,
        x: torch.Tensor,
        token_positions: torch.Tensor,
    ) -> torch.Tensor:
        pairs = x.reshape(*x.shape[:-1], self.d_k // 2, 2)
        even, odd = pairs[..., 0], pairs[..., 1]

        cos = self.pe_cos[token_positions]
        sin = self.pe_sin[token_positions]

        # Add singleton dimensions if x has extra axes, such as a heads axis.
        while cos.ndim < even.ndim:
            cos = cos.unsqueeze(-3)
            sin = sin.unsqueeze(-3)

        rotated = torch.stack(
            (even * cos - odd * sin, even * sin + odd * cos),
            dim=-1,
        )
        return rotated.flatten(-2)


class SoftMax(Module):

    def __init__(self, dim: int = -1):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shifted = x - torch.max(x, dim=self.dim, keepdim=True).values
        exp = torch.exp(shifted)
        return exp / exp.sum(dim=self.dim, keepdim=True)


class ScaledDotProductAttention(Module):

    def __init__(self):
        super().__init__()

        self.softmax = SoftMax()

    def forward(
        self,
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Q, V are (batch_size, .., seq_len, d_k),
        K is (batch_size, .., seq_len, d_k )
        mask is (seq_len, seq_len)

        returns (batch_size, .., seq_len, d_v)
        """

        d_k = K.shape[-1]
        softmax_input = (1 / np.sqrt(d_k)) * einsum(
            Q,
            K,
            "... seq_len d_k, ... seq_len2 d_k -> ... seq_len seq_len2",
        )
        if mask is not None:
            softmax_input = softmax_input.masked_fill(~mask, -torch.inf)

        softmax_output = self.softmax(softmax_input)

        attention: torch.Tensor = einsum(
            softmax_output,
            V,
            "... seq_len seq_len2, ... seq_len2 d_v -> ... seq_len d_v",
        )

        return attention


class CausalMultiHeadSelfAttention(Module):
    causal_mask: torch.Tensor

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        theta: float = 10**4,
        max_seq_len: int = 512,
        causal: bool = True,
        use_rope: bool = True,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()

        self.device = device
        self.dtype = dtype

        self.d_model = d_model
        self.num_heads = num_heads
        self.max_seq_len = max_seq_len
        self.causal = causal
        self.use_rope = use_rope

        if d_model % num_heads != 0:
            raise ValueError("d_model should be divisible by num.heads")

        d = int(d_model // num_heads)
        self.d_k = d
        self.d_v = d

        self.Q = Linear(d_model, d_model, device=device, dtype=dtype)
        self.K = Linear(d_model, d_model, device=device, dtype=dtype)
        self.V = Linear(d_model, d_model, device=device, dtype=dtype)
        self.O = Linear(d_model, d_model, device=device, dtype=dtype)

        self.attention = ScaledDotProductAttention()
        self.rope = RotaryPositionalEmbedding(
            theta=theta,
            d_k=self.d_k,
            max_seq_len=max_seq_len,
            device=device,
            dtype=dtype,
        )

        self.register_buffer(
            "causal_mask",
            torch.tril(
                torch.ones(
                    self.max_seq_len, self.max_seq_len, dtype=torch.bool, device=device
                )
            ),
            persistent=False,
        )

    def multiply_and_rearrange(self, op: Linear, x: torch.Tensor) -> torch.Tensor:
        return rearrange(
            op(x),
            "... len_seq (num_heads d_k) -> ...  num_heads len_seq d_k",
            num_heads=self.num_heads,
        )

    def forward(
        self,
        x: torch.Tensor,
        token_positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        seq_len = x.shape[-2]
        Qx = self.multiply_and_rearrange(self.Q, x)
        Kx = self.multiply_and_rearrange(self.K, x)
        if self.use_rope:
            positions = (
                token_positions
                if token_positions is not None
                else torch.arange(seq_len, device=x.device)
            )
            Qx = self.rope(Qx, positions)
            Kx = self.rope(Kx, positions)

        Vx = self.multiply_and_rearrange(self.V, x)
        causal_mask = self.causal_mask[:seq_len, :seq_len] if self.causal else None

        MHA = rearrange(
            self.attention(Qx, Kx, Vx, causal_mask),
            "... num_heads len_seq d_k -> ... len_seq (num_heads d_k)",
        )

        return self.O(MHA)


class TransformerBlock(Module):

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        theta: float = 10**4,
        max_seq_len: int = 512,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.max_seq_len = max_seq_len

        self.rmsnorm1 = RMSNorm(d_model, device=device, dtype=dtype)
        self.rmsnorm2 = RMSNorm(d_model, device=device, dtype=dtype)
        self.mhsa = CausalMultiHeadSelfAttention(
            d_model,
            num_heads,
            max_seq_len=max_seq_len,
            theta=theta,
            device=device,
            dtype=dtype,
        )
        self.swiglu = SwiGLU(
            d_model,
            d_ff,
            device=device,
            dtype=dtype,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.mhsa(self.rmsnorm1(x))
        return x + self.swiglu(self.rmsnorm2(x))


class TransformerLM(Module):

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        num_heads: int,
        num_layers: int,
        context_length: int,
        vocab_size: int,
        theta: float = 10**4,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()

        self.token_embeddings = Embedding(
            vocab_size, d_model, device=device, dtype=dtype
        )
        self.blocks = torch.nn.ModuleList(
            [
                TransformerBlock(
                    d_model,
                    num_heads,
                    d_ff,
                    theta,
                    context_length,
                    device=device,
                    dtype=dtype,
                )
                for _ in range(num_layers)
            ]
        )

        self.rmsnorm = RMSNorm(d_model, device=device, dtype=dtype)
        self.proj = Linear(d_model, vocab_size, device=device, dtype=dtype)
        self.softmax = SoftMax()

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        x = self.token_embeddings(input)
        for block in self.blocks:
            x = block(x)

        return self.proj(self.rmsnorm(x))

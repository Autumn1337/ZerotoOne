"""Token-wise feed-forward networks shared by dense layers and always-on shared experts."""

from torch import nn
from torch.nn import functional as F


class SwiGLUFFN(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x):
        # Both views share storage; in-place SiLU would break autograd version tracking.
        gate, up = self.gate_up(x).chunk(2, -1)  # [B,T,D] -> 2 × [B,T,D_ff]
        return self.down(F.silu(gate) * up)


class ReLUSquaredFFN(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.up = nn.Linear(d_model, d_ff, bias=False)
        self.down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x):
        return self.down(F.relu(self.up(x)).square())  # [B,T,D] -> [B,T,D_ff] -> [B,T,D]


def make_ffn(config, width):
    cls = SwiGLUFFN if config.ffn_type == "swiglu" else ReLUSquaredFFN
    return cls(config.d_model, width)

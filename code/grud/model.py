"""GRU-D (Che et al., "Recurrent Neural Networks for Multivariate Time Series
with Missing Values", Scientific Reports 8:6085, 2018) in PyTorch.

At every step t, with input x_t, observation mask m_t and time since the last
observation delta_t:

  input decay     gamma_x = exp(-max(0, W_gx * delta_t + b_gx))      (diagonal W_gx)
  imputed input   x^_t    = m_t * x_t + (1 - m_t) * (gamma_x * x_last + (1 - gamma_x) * x_mean)
  hidden decay    gamma_h = exp(-max(0, W_gh delta_t + b_gh))         (full W_gh)
                  h^_{t-1} = gamma_h * h_{t-1}
  GRU update      z = sigmoid(W_z x^ + U_z h^ + V_z m + b_z)
                  r = sigmoid(W_r x^ + U_r h^ + V_r m + b_r)
                  h~ = tanh(W x^ + U (r * h^) + V m + b)
                  h_t = (1 - z) * h^ + z * h~

x_last is the last observed value of each variable in the sequence (x_mean
before the first observation); x_mean is the training mean, which is 0 after
standardisation with training statistics. Observed values enter unchanged.
An optional padding mask freezes the hidden state on padded steps; it is kept
separate from the observation mask. The head returns one logit.
"""
from __future__ import annotations

import torch
from torch import nn


class GRUD(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, x_mean: torch.Tensor | None = None,
                 dropout: float = 0.0):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        xm = torch.zeros(input_size) if x_mean is None else torch.as_tensor(x_mean, dtype=torch.float32)
        self.register_buffer("x_mean", xm)
        # input decay: one weight and bias per variable (diagonal)
        self.w_gx = nn.Parameter(torch.zeros(input_size))
        self.b_gx = nn.Parameter(torch.zeros(input_size))
        # hidden-state decay: full linear map delta -> hidden
        self.gamma_h = nn.Linear(input_size, hidden_size)
        # GRU gates with mask input
        self.x_gates = nn.Linear(input_size, 3 * hidden_size)        # W_z, W_r, W
        self.m_gates = nn.Linear(input_size, 3 * hidden_size, bias=False)  # V_z, V_r, V
        self.h_zr = nn.Linear(hidden_size, 2 * hidden_size, bias=False)    # U_z, U_r
        self.h_c = nn.Linear(hidden_size, hidden_size, bias=False)         # U
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, 1)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.uniform_(self.w_gx, 0.0, 0.1)
        nn.init.zeros_(self.b_gx)
        for lin in (self.x_gates, self.m_gates, self.h_zr, self.h_c, self.gamma_h, self.head):
            nn.init.xavier_uniform_(lin.weight)
            if lin.bias is not None:
                nn.init.zeros_(lin.bias)

    def decays(self, delta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gx = torch.exp(-torch.relu(self.w_gx * delta + self.b_gx))
        gh = torch.exp(-torch.relu(self.gamma_h(delta)))
        return gx, gh

    def forward(self, x: torch.Tensor, m: torch.Tensor, delta: torch.Tensor,
                pad: torch.Tensor | None = None) -> torch.Tensor:
        """x, m, delta: (batch, time, features); x may hold any value where m == 0.
        pad: (batch, time), 1 for real steps, 0 for padding. Returns logits (batch,)."""
        B, T, D = x.shape
        H = self.hidden_size
        h = x.new_zeros(B, H)
        x_mean = self.x_mean.expand(B, D)
        x_last = x_mean.clone()
        x = torch.where(m > 0, x, torch.zeros_like(x))  # unobserved entries never used directly
        for t in range(T):
            xt, mt, dt = x[:, t], m[:, t], delta[:, t]
            gx, gh = self.decays(dt)
            x_hat = mt * xt + (1 - mt) * (gx * x_last + (1 - gx) * x_mean)
            h_hat = gh * h
            gx_all = self.x_gates(x_hat) + self.m_gates(mt)
            gz, gr, gc = gx_all.chunk(3, dim=1)
            hz, hr = self.h_zr(h_hat).chunk(2, dim=1)
            z = torch.sigmoid(gz + hz)
            r = torch.sigmoid(gr + hr)
            c = torch.tanh(gc + self.h_c(r * h_hat))
            h_new = (1 - z) * h_hat + z * c
            x_last_new = mt * xt + (1 - mt) * x_last
            if pad is not None:
                p = pad[:, t].unsqueeze(1).to(h.dtype)
                h = p * h_new + (1 - p) * h
                x_last = p * x_last_new + (1 - p) * x_last
            else:
                h, x_last = h_new, x_last_new
        return self.head(self.dropout(h)).squeeze(1)

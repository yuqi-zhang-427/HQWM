"""Classical world model baselines:
1. LocalClassicalConvGRU: Size-invariant O(1) (~118k param) spatio-temporal 1D Conv-GRU classical
   world model operating strictly on the exact same 5N-2 local observables (matching HQWM's
   spatial locality, parameter budget, and zero-shot size-transfer capability).
2. ExplicitCPTPClassicalWM: Dense 2^N x 2^N CPTP classical density-matrix world model via
   matrix_exp + Cholesky Kraus, exposing the exact O(4^N) parameter & runtime scaling wall.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from hqwm.physics.spin_boson_chain import (
    pauli_matrices,
    op_on_qubit,
    op_on_two_qubits,
    build_local_obs_stack,
)
from hqwm.models.hqwm import encode_bath_features, obs_to_per_site_features


class LocalClassicalConvGRU(nn.Module):
    """Parameter-matched (~100k, O(1)) size-invariant spatio-temporal Conv-GRU classical WM."""

    def __init__(
        self,
        n_local_obs: int = 18,  # kept for API compatibility; architecture is N-independent
        sys_dim: int = 4,
        bath_dim: int = 3,
        ctrl_dim: int = 2,
        hidden_dim: int = 84,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        # Per-site input = 19 local/static features (including physical Stark detuning) + 2 controls = 21
        in_dim = 19 + ctrl_dim
        self.node_lift = nn.Linear(in_dim, hidden_dim)
        self.conv1 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.act = nn.SiLU()

        self.init_h = nn.Linear(3 + sys_dim + bath_dim, hidden_dim)
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.h_norm = nn.LayerNorm(hidden_dim)

        self.node_head = nn.Sequential(
            nn.Linear(hidden_dim + 3 + ctrl_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 3),  # delta for <X_i>, <Y_i>, <Z_i>
        )
        self.edge_head = nn.Sequential(
            nn.Linear(3 * hidden_dim + 2 + ctrl_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2),  # delta for <Z_i Z_{i+1}>, <X_i X_{i+1}>
        )

    def forward(
        self,
        init_obs: torch.Tensor,      # (B, 5N-2)
        sys_params: torch.Tensor,
        bath_params: torch.Tensor,
        controls: torch.Tensor,
        assimilate_obs: torch.Tensor | None = None,
        dt: float = 0.25,
    ) -> dict[str, torch.Tensor]:
        B, T, _ = controls.shape
        device = init_obs.device
        n_sys = (init_obs.shape[-1] + 2) // 5
        bath_feat = encode_bath_features(bath_params, dt=dt)

        offsets = torch.linspace(0.6, -0.6, n_sys, device=device)
        is_l = torch.zeros(n_sys, device=device); is_l[0] = 1.0
        is_r = torch.zeros(n_sys, device=device); is_r[-1] = 1.0
        n_pos = torch.stack([offsets, is_l, is_r], dim=-1).unsqueeze(0).expand(B, n_sys, 3)
        sb = torch.cat([sys_params, bath_feat], dim=-1).unsqueeze(1).expand(B, n_sys, -1)
        h = torch.tanh(self.init_h(torch.cat([n_pos, sb], dim=-1)))  # (B, N, d_hid)

        zero_nb = torch.zeros((B, n_sys), device=device, dtype=init_obs.dtype)
        obs_t = init_obs
        preds = [obs_t]
        k_assim = 0 if assimilate_obs is None else assimilate_obs.shape[1]

        for t in range(T):
            obs_feed = assimilate_obs[:, t, :] if t < k_assim else obs_t
            c_t = controls[:, t, :]
            c_n = c_t.unsqueeze(1).expand(B, n_sys, -1)
            stark_om = (0.5 * sys_params[:, 0:1] + 1.25 * c_t[:, 0:1]) * offsets.unsqueeze(0)
            x_n = obs_to_per_site_features(obs_feed, zero_nb, sys_params, bath_feat, n_sys, stark_omega=stark_om)
            z = self.act(self.node_lift(torch.cat([x_n, c_n], dim=-1)))
            z = z + self.act(self.norm1(self.conv1(z.transpose(1, 2)).transpose(1, 2)))
            z = z + self.act(self.norm2(self.conv2(z.transpose(1, 2)).transpose(1, 2)))
            h = self.h_norm(self.gru(z.reshape(B * n_sys, -1), h.reshape(B * n_sys, -1))).view(B, n_sys, -1)

            # Predict node 1Q observables and edge 2Q observables in bounded [-1, 1]
            ox = obs_feed[:, 0:n_sys]
            oy = obs_feed[:, n_sys : 2 * n_sys]
            oz = obs_feed[:, 2 * n_sys : 3 * n_sys]
            o1 = torch.stack([ox, oy, oz], dim=-1)  # (B, N, 3)
            d1 = self.node_head(torch.cat([h, o1, c_n], dim=-1))
            o1_next = torch.tanh(torch.atanh(o1.clamp(-0.995, 0.995)) + 0.5 * d1)

            ozz = obs_feed[:, 3 * n_sys : 4 * n_sys - 1]
            oxx = obs_feed[:, 4 * n_sys - 1 : 5 * n_sys - 2]
            o2 = torch.stack([ozz, oxx], dim=-1)  # (B, E, 2)
            c_e = c_t.unsqueeze(1).expand(B, n_sys - 1, -1)
            h_l, h_r = h[:, :-1, :], h[:, 1:, :]
            d2 = self.edge_head(torch.cat([h_l, h_r, h_l * h_r, o2, c_e], dim=-1))
            o2_next = torch.tanh(torch.atanh(o2.clamp(-0.995, 0.995)) + 0.5 * d2)

            obs_t = torch.cat(
                [o1_next[:, :, 0], o1_next[:, :, 1], o1_next[:, :, 2], o2_next[:, :, 0], o2_next[:, :, 1]],
                dim=-1,
            )
            preds.append(obs_t)

        return {"obs": torch.stack(preds, dim=1)}


# Backward-compatible alias
LocalClassicalGRU = LocalClassicalConvGRU


class ExplicitCPTPClassicalWM(nn.Module):
    """Dense 2^N x 2^N CPTP classical density-matrix world model via matrix_exp + Cholesky Kraus.

    Exposes the O(4^N) scaling wall: 23.7k (N=2), 154.9k (N=4), 2.26M (N=6), 35.9M (N=8).
    """

    def __init__(
        self,
        n_sys: int,
        sys_dim: int = 4,
        bath_dim: int = 3,
        ctrl_dim: int = 2,
        hidden_dim: int = 64,
        n_kraus_extra: int = 2,
    ):
        super().__init__()
        self.n_sys = n_sys
        self.d_sys = 1 << n_sys
        self.n_kraus_extra = n_kraus_extra

        rho_dim = self.d_sys * self.d_sys
        in_dim = rho_dim + ctrl_dim + sys_dim + bath_dim
        self.gru = nn.GRUCell(in_dim, hidden_dim)
        self.init_h = nn.Linear(sys_dim + bath_dim, hidden_dim)
        self.h_head = nn.Linear(hidden_dim + ctrl_dim + sys_dim, rho_dim)
        self.k_head = nn.Linear(hidden_dim + ctrl_dim + sys_dim, n_kraus_extra * 2 * rho_dim)
        nn.init.normal_(self.h_head.weight, std=0.01)
        nn.init.zeros_(self.h_head.bias)
        nn.init.normal_(self.k_head.weight, std=0.01)
        nn.init.zeros_(self.k_head.bias)

        I2, X, Y, Z = pauli_matrices(torch.device("cpu"))
        offsets = torch.linspace(0.6, -0.6, n_sys)
        soc_w = [1.0 if i == n_sys - 1 else 0.45 for i in range(n_sys)]
        alt = [1.0 if i % 2 == 0 else -0.7 for i in range(n_sys)]

        self.register_buffer("h_omega", sum((0.5 * float(offsets[i])) * op_on_qubit(Z, i, n_sys, I2) for i in range(n_sys)))
        self.register_buffer("h_hx", sum(float(soc_w[i]) * op_on_qubit(X, i, n_sys, I2) for i in range(n_sys)))
        self.register_buffer(
            "h_jxy",
            sum(op_on_two_qubits(X, i, X, i + 1, n_sys, I2) + op_on_two_qubits(Y, i, Y, i + 1, n_sys, I2) for i in range(n_sys - 1)),
        )
        self.register_buffer("h_jz", sum(op_on_two_qubits(Z, i, Z, i + 1, n_sys, I2) for i in range(n_sys - 1)))
        self.register_buffer("h_c0", sum(float(offsets[i]) * op_on_qubit(Z, i, n_sys, I2) for i in range(n_sys)))
        self.register_buffer(
            "h_c1",
            sum(float(alt[i]) * op_on_qubit(X, i, n_sys, I2) + 0.5 * op_on_qubit(Y, i, n_sys, I2) for i in range(n_sys)),
        )
        self.register_buffer("eye_d", torch.eye(self.d_sys, dtype=torch.complex64))
        self.register_buffer("obs_stack", build_local_obs_stack(n_sys, torch.device("cpu")))

    def _rho_to_vec(self, rho: torch.Tensor) -> torch.Tensor:
        B, D, _ = rho.shape
        return (torch.tril(rho.real) + torch.triu(rho.imag, diagonal=1)).reshape(B, D * D)

    def _vec_to_hermitian(self, v: torch.Tensor) -> torch.Tensor:
        B, D = v.shape[0], self.d_sys
        m = v.view(B, D, D)
        re = torch.tril(m) + torch.tril(m, diagonal=-1).transpose(-1, -2)
        im_u = torch.triu(m, diagonal=1)
        im = im_u - im_u.transpose(-1, -2)
        return torch.complex(re, im)

    def _bare_h(self, sys_params: torch.Tensor, ctrl: torch.Tensor) -> torch.Tensor:
        B = sys_params.shape[0]
        return (
            sys_params[:, 0].view(B, 1, 1) * self.h_omega.unsqueeze(0)
            + sys_params[:, 1].view(B, 1, 1) * self.h_jxy.unsqueeze(0)
            + sys_params[:, 2].view(B, 1, 1) * self.h_jz.unsqueeze(0)
            + sys_params[:, 3].view(B, 1, 1) * self.h_hx.unsqueeze(0)
            + (1.25 * ctrl[:, 0]).view(B, 1, 1) * self.h_c0.unsqueeze(0)
            + (0.95 * ctrl[:, 1]).view(B, 1, 1) * self.h_c1.unsqueeze(0)
        )

    def forward(
        self,
        init_rho: torch.Tensor,
        sys_params: torch.Tensor,
        bath_params: torch.Tensor,
        controls: torch.Tensor,
        dt: float = 0.25,
    ) -> dict[str, torch.Tensor]:
        B, T, _ = controls.shape
        D = self.d_sys
        bath_feat = encode_bath_features(bath_params, dt=dt)

        h = torch.tanh(self.init_h(torch.cat([sys_params, bath_feat], dim=-1)))
        rho = init_rho
        preds = [torch.einsum("kab,mba->mk", self.obs_stack, rho).real]

        for t in range(T):
            c_t = controls[:, t, :]
            rho_v = self._rho_to_vec(rho)
            h = self.gru(torch.cat([rho_v, c_t, sys_params, bath_feat], dim=-1), h)
            ctx = torch.cat([h, c_t, sys_params], dim=-1)

            h_delta = 0.6 * self._vec_to_hermitian(self.h_head(ctx))
            h_tot = self._bare_h(sys_params, c_t) + h_delta
            u = torch.matrix_exp((-1j * dt) * h_tot)
            rho_u = u @ rho @ u.conj().transpose(-1, -2)

            k_raw = self.k_head(ctx).view(B, self.n_kraus_extra, 2, D, D)
            k_list = [self.eye_d.unsqueeze(0).expand(B, D, D)]
            for m in range(self.n_kraus_extra):
                k_list.append(0.18 * torch.complex(k_raw[:, m, 0], k_raw[:, m, 1]))
            s_mat = sum(k.conj().transpose(-1, -2) @ k for k in k_list)
            L = torch.linalg.cholesky(s_mat)
            rho_next = torch.zeros_like(rho_u)
            for k in k_list:
                k_tilde = torch.linalg.solve_triangular(
                    L, k.conj().transpose(-1, -2), upper=False
                ).conj().transpose(-1, -2)
                rho_next = rho_next + k_tilde @ rho_u @ k_tilde.conj().transpose(-1, -2)
            rho = rho_next
            preds.append(torch.einsum("kab,mba->mk", self.obs_stack, rho).real)

        return {"obs": torch.stack(preds, dim=1)}

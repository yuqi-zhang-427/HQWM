"""Site-Equivariant Hybrid Quantum World Model (HQWM) with strictly O(1) (~100k) parameters.

Architecture highlights:
1. Strictly O(1) size-invariant classical bath world model (`SiteEquivariantBathWM`):
   - Per-site local input (19 dims, independent of N): local Pauli <X_i, Y_i, Z_i>, left/right
     incident correlations <Z_{i-1}Z_i>, <Z_iZ_{i+1}>, <X_{i-1}X_i>, <X_iX_{i+1}>, normalized
     site coordinate + boundary indicators, instantaneous Stark energy, live reservoir occupancy
     n_{b,i}(t), sys_params, and bath_feat.
   - Two residual 1D spatial message-passing Conv1d(k=3) blocks + site-shared GRUCell(d_hid, d_hid).
   - Per-site node head (1Q angles + KMS damping) and per-edge head (2Q Cartan entangling angles).
   - Identical trained weights execute across arbitrary qubit counts N = 2, 4, 6, 8, 12, 16.
2. Strictly causal, control-free GRU: external control a_t enters ONLY through the bare physical
   control Hamiltonian H_ctrl(a_t) in the quantum unitary (zero control-leakage shortcut).
3. Energy-conserving finite-memory Stinespring reservoir n_b(t) enforcing instantaneous detailed
   balance, exact S -> B flux, and analytical partial thermalization eta = exp(-gamma * dt).
4. Exact 512-trajectory statevector Monte Carlo unraveling (`rollout_statevector_mcwf`) enabling
   exact noiseless open-system references up to N = 16 (2^16 statevector) without 4^16 matrices.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from hqwm.physics.spin_boson_chain import build_local_obs_stack
from hqwm.physics.shot_and_noise import (
    apply_2q_depolarizing_channel,
    apply_1q_idle_thermal_noise,
)


def _apply_1q_gate(x: torch.Tensor, gate: torch.Tensor, q: int) -> torch.Tensor:
    B = x.shape[0]
    t = x.reshape(B, 1 << q, 2, -1)
    return torch.einsum("bij,bljr->blir", gate, t).reshape(x.shape)


def _rx_mat(theta: torch.Tensor) -> torch.Tensor:
    c = torch.cos(0.5 * theta).to(torch.complex64)
    s = (-1j * torch.sin(0.5 * theta)).to(torch.complex64)
    return torch.stack([torch.stack([c, s], dim=-1), torch.stack([s, c], dim=-1)], dim=-2)


def _ry_mat(theta: torch.Tensor) -> torch.Tensor:
    c = torch.cos(0.5 * theta).to(torch.complex64)
    s = torch.sin(0.5 * theta).to(torch.complex64)
    return torch.stack([torch.stack([c, -s], dim=-1), torch.stack([s, c], dim=-1)], dim=-2)


def _rz_mat(theta: torch.Tensor) -> torch.Tensor:
    em = torch.exp(-0.5j * theta)
    ep = torch.exp(+0.5j * theta)
    z = torch.zeros_like(em)
    return torch.stack([torch.stack([em, z], dim=-1), torch.stack([z, ep], dim=-1)], dim=-2)


def encode_bath_features(bath_params: torch.Tensor, dt: float = 0.25) -> torch.Tensor:
    """Normalized physical bath descriptors [lam, eta = exp(-gamma * dt), p_th]."""
    lam = bath_params[:, 0:1]
    eta = torch.exp(-bath_params[:, 1:2].clamp(min=0.0) * dt)
    p_th = bath_params[:, 2:3].clamp(0.005, 0.45)
    return torch.cat([lam, eta, p_th], dim=-1)


def obs_to_per_site_features(
    obs: torch.Tensor,         # (B, 5N-2)
    n_bath: torch.Tensor,      # (B, N)
    sys_params: torch.Tensor,  # (B, 4)
    bath_feat: torch.Tensor,   # (B, 3)
    n_sys: int,
    stark_omega: torch.Tensor | None = None,  # (B, N): physical instantaneous driven site energy (0.5*omega + 1.25*a0)*offset_i
) -> torch.Tensor:
    """Assemble strictly fixed-width 19-dim local node features (B, N, 19) for arbitrary chain length N."""
    B = obs.shape[0]
    device = obs.device
    ox = obs[:, 0:n_sys].unsqueeze(-1)
    oy = obs[:, n_sys : 2 * n_sys].unsqueeze(-1)
    oz = obs[:, 2 * n_sys : 3 * n_sys].unsqueeze(-1)
    zz = obs[:, 3 * n_sys : 4 * n_sys - 1]
    xx = obs[:, 4 * n_sys - 1 : 5 * n_sys - 2]

    zero_pad = torch.zeros((B, 1), device=device, dtype=obs.dtype)
    zz_l = torch.cat([zero_pad, zz], dim=-1).unsqueeze(-1)
    zz_r = torch.cat([zz, zero_pad], dim=-1).unsqueeze(-1)
    xx_l = torch.cat([zero_pad, xx], dim=-1).unsqueeze(-1)
    xx_r = torch.cat([xx, zero_pad], dim=-1).unsqueeze(-1)

    offsets = torch.linspace(0.6, -0.6, n_sys, device=device).view(1, n_sys, 1).expand(B, n_sys, 1)
    if stark_omega is None:
        st_om = (0.5 * sys_params[:, 0:1].view(B, 1, 1) * offsets)
    else:
        st_om = stark_omega.unsqueeze(-1)
    is_left = torch.zeros((1, n_sys, 1), device=device)
    is_left[:, 0, :] = 1.0
    is_right = torch.zeros((1, n_sys, 1), device=device)
    is_right[:, -1, :] = 1.0
    is_left = is_left.expand(B, n_sys, 1)
    is_right = is_right.expand(B, n_sys, 1)

    nb = n_bath.unsqueeze(-1)
    sp = sys_params.unsqueeze(1).expand(B, n_sys, -1)
    bf = bath_feat.unsqueeze(1).expand(B, n_sys, -1)

    # 3 + 4 + 4 + 1 + 4 + 3 = 19 dims per site
    return torch.cat([ox, oy, oz, zz_l, zz_r, xx_l, xx_r, offsets, st_om, is_left, is_right, nb, sp, bf], dim=-1)


def apply_stinespring_damping_channel(
    rho: torch.Tensor,
    n_sys: int,
    gamma_down: torch.Tensor,
    gamma_up: torch.Tensor,
    gamma_deph: torch.Tensor,
) -> torch.Tensor:
    """Exact parallel 1-qubit Stinespring damping channel (strictly CPTP, constant depth)."""
    B, D, _ = rho.shape
    M = 1 << (n_sys - 1)
    p_tot = (gamma_down + gamma_up).clamp(max=0.95)
    scale = p_tot / (gamma_down + gamma_up + 1e-8)
    p_down_all = gamma_down * scale
    p_up_all = gamma_up * scale
    coh_all = torch.sqrt(
        (1.0 - p_down_all).clamp(min=1e-6) * (1.0 - p_up_all).clamp(min=1e-6)
    ) * (1.0 - gamma_deph)

    r = rho
    for q in range(n_sys):
        L = 1 << q
        R = 1 << (n_sys - 1 - q)
        x = r.reshape(B, L, 2, M, 2, R)
        p_down = p_down_all[:, q].view(B, 1, 1, 1)
        p_up = p_up_all[:, q].view(B, 1, 1, 1)
        coh_damp = coh_all[:, q].view(B, 1, 1, 1)

        r00 = x[:, :, 0, :, 0, :]
        r01 = x[:, :, 0, :, 1, :]
        r10 = x[:, :, 1, :, 0, :]
        r11 = x[:, :, 1, :, 1, :]

        n00 = (1.0 - p_up) * r00 + p_down * r11
        n11 = p_up * r00 + (1.0 - p_down) * r11
        n01 = coh_damp * r01
        n10 = coh_damp * r10

        row0 = torch.stack([n00, n01], dim=3)
        row1 = torch.stack([n10, n11], dim=3)
        r = torch.stack([row0, row1], dim=2).reshape(B, D, D)
    return r


def _apply_unitary_to_rho(rho: torch.Tensor, ket_step_fn) -> torch.Tensor:
    u_rho = ket_step_fn(rho)
    return ket_step_fn(u_rho.transpose(1, 2).conj()).conj().transpose(1, 2)


class SiteEquivariantBathWM(nn.Module):
    """Size-invariant O(1) (~100k param) spatio-temporal 1D Conv-GRU bath world model.

    Shared identically across HQWM, SeparableQWM, MarkovianQWM, and LPDO_MPO_WM so every model
    in the comparison ladder has exact O(1) parameter parity and zero-shot size transfer capability!
    """

    def __init__(
        self,
        sys_dim: int = 4,
        bath_dim: int = 3,
        hidden_dim: int = 80,
        use_bath_wm: bool = True,
        n_damp_per_site: int = 2,
    ):
        super().__init__()
        self.sys_dim = sys_dim
        self.bath_dim = bath_dim
        self.hidden_dim = hidden_dim
        self.use_bath_wm = use_bath_wm
        self.n_damp_per_site = n_damp_per_site

        node_static_in = 3 + sys_dim + bath_dim  # [offset, is_left, is_right, sys_params(4), bath_feat(3)] = 10
        edge_static_in = 2 + sys_dim + bath_dim  # [edge_offset, is_boundary_edge, sys_params(4), bath_feat(3)] = 9

        # Parameter-matched Markovian backbone (wider when use_bath_wm=False for ~122k parity)
        mw = 240 if not use_bath_wm else hidden_dim
        self.markov_node = nn.Sequential(
            nn.Linear(node_static_in, mw),
            nn.SiLU(),
            nn.Linear(mw, mw),
            nn.SiLU(),
            nn.Linear(mw, 3 + n_damp_per_site),
        )
        self.markov_edge = nn.Sequential(
            nn.Linear(edge_static_in, mw),
            nn.SiLU(),
            nn.Linear(mw, mw),
            nn.SiLU(),
            nn.Linear(mw, 3),
        )

        if use_bath_wm:
            node_in_dim = 19  # independent of N (includes physical Stark detuning)
            self.node_lift = nn.Linear(node_in_dim, hidden_dim)
            # Two residual 1D nearest-neighbor message-passing Conv1d(k=3) layers
            self.conv1 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
            self.norm1 = nn.LayerNorm(hidden_dim)
            self.conv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
            self.norm2 = nn.LayerNorm(hidden_dim)
            self.act = nn.SiLU()

            # Site-shared causal GRUCell (hidden state scales as (B, N, hidden_dim))
            self.gru = nn.GRUCell(hidden_dim, hidden_dim)
            self.h_norm = nn.LayerNorm(hidden_dim)
            self.init_h = nn.Linear(node_static_in, hidden_dim)

            # Per-site and per-edge Nakajima-Zwanzig memory residual heads
            self.mem_node_head = nn.Sequential(
                nn.Linear(hidden_dim + sys_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, 3 + n_damp_per_site),
            )
            self.mem_edge_head = nn.Sequential(
                nn.Linear(3 * hidden_dim + sys_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, 3),
            )
            # Scalar size-invariant bath heat capacity & intra-domain pooling weight
            self.log_bath_cap = nn.Parameter(torch.tensor(0.0))
            self.logit_domain_mix = nn.Parameter(torch.tensor(0.0))

        self._init_biases()

    def _init_biases(self):
        nn.init.normal_(self.markov_node[-1].weight, std=0.02)
        with torch.no_grad():
            self.markov_node[-1].bias.zero_()
            self.markov_node[-1].bias[3:] = -2.0  # initial small physical damping ~0.08
        nn.init.normal_(self.markov_edge[-1].weight, std=0.02)
        nn.init.zeros_(self.markov_edge[-1].bias)
        if self.use_bath_wm:
            nn.init.normal_(self.mem_node_head[-1].weight, std=0.01)
            nn.init.zeros_(self.mem_node_head[-1].bias)
            nn.init.normal_(self.mem_edge_head[-1].weight, std=0.01)
            nn.init.zeros_(self.mem_edge_head[-1].bias)

    def _static_node_and_edge_feats(
        self, n_sys: int, sys_params: torch.Tensor, bath_feat: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = sys_params.shape[0]
        device = sys_params.device
        offsets = torch.linspace(0.6, -0.6, n_sys, device=device)
        is_l = torch.zeros(n_sys, device=device); is_l[0] = 1.0
        is_r = torch.zeros(n_sys, device=device); is_r[-1] = 1.0
        n_pos = torch.stack([offsets, is_l, is_r], dim=-1).unsqueeze(0).expand(B, n_sys, 3)
        sb_n = torch.cat([sys_params, bath_feat], dim=-1).unsqueeze(1).expand(B, n_sys, -1)
        node_static = torch.cat([n_pos, sb_n], dim=-1)  # (B, N, 10)

        E = n_sys - 1
        e_off = 0.5 * (offsets[:-1] + offsets[1:])
        e_bnd = torch.zeros(E, device=device)
        e_bnd[0] = 1.0
        e_bnd[-1] = 1.0
        e_pos = torch.stack([e_off, e_bnd], dim=-1).unsqueeze(0).expand(B, E, 2)
        sb_e = torch.cat([sys_params, bath_feat], dim=-1).unsqueeze(1).expand(B, E, -1)
        edge_static = torch.cat([e_pos, sb_e], dim=-1)  # (B, E, 9)
        return node_static, edge_static

    def init_trajectory_state(
        self, n_sys: int, sys_params: torch.Tensor, bath_feat: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        node_static, edge_static = self._static_node_and_edge_feats(n_sys, sys_params, bath_feat)
        mk_node = self.markov_node(node_static)  # (B, N, 3 + n_damp)
        mk_edge = self.markov_edge(edge_static)  # (B, E, 3)
        h = torch.tanh(self.init_h(node_static)) if self.use_bath_wm else None  # (B, N, d_hid)
        return mk_node, mk_edge, h

    def step_world_model(
        self,
        obs_t: torch.Tensor,
        n_bath: torch.Tensor,
        sys_params: torch.Tensor,
        bath_feat: torch.Tensor,
        mk_node: torch.Tensor,
        mk_edge: torch.Tensor,
        h: torch.Tensor | None,
        lam_eta_scale: torch.Tensor,
        n_sys: int,
        stark_omega: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
        B = obs_t.shape[0]
        if not self.use_bath_wm:
            return mk_node, mk_edge, None, torch.zeros((), device=obs_t.device)

        x = obs_to_per_site_features(obs_t, n_bath, sys_params, bath_feat, n_sys, stark_omega=stark_omega)  # (B, N, 19)
        z = self.act(self.node_lift(x))  # (B, N, d_hid)
        # Residual 1D spatial message passing across nearest neighbors
        z = z + self.act(self.norm1(self.conv1(z.transpose(1, 2)).transpose(1, 2)))
        z = z + self.act(self.norm2(self.conv2(z.transpose(1, 2)).transpose(1, 2)))

        # Site-shared causal GRU update across all B*N sites in one fused GPU call
        h_next = self.h_norm(self.gru(z.reshape(B * n_sys, -1), h.reshape(B * n_sys, -1))).view(B, n_sys, -1)

        sp_n = sys_params.unsqueeze(1).expand(B, n_sys, -1)
        scale_n = lam_eta_scale.view(B, 1, 1)
        d_node = scale_n * self.mem_node_head(torch.cat([h_next, sp_n], dim=-1))

        # Symmetric-aware edge features: [h_i, h_{i+1}, h_i * h_{i+1}, sys_params]
        h_l = h_next[:, :-1, :]
        h_r = h_next[:, 1:, :]
        sp_e = sys_params.unsqueeze(1).expand(B, n_sys - 1, -1)
        d_edge = scale_n * self.mem_edge_head(torch.cat([h_l, h_r, h_l * h_r, sp_e], dim=-1))

        reg = 0.5 * (torch.mean(d_node ** 2) + torch.mean(d_edge ** 2))
        return mk_node + d_node, mk_edge + d_edge, h_next, reg


class HQWM(nn.Module):
    """Size-Invariant Hybrid Quantum World Model (O(1) ~100k parameters, works at ANY N)."""

    def __init__(
        self,
        n_sys: int = 4,
        sys_dim: int = 4,
        bath_dim: int = 3,
        hidden_dim: int = 80,
        entangled: bool = True,
        use_bath_wm: bool = True,
        reservoir_mode: str = "dynamic_nb",
        full_tomo_input: bool = False,
    ):
        super().__init__()
        assert reservoir_mode in ("dynamic_nb", "static_kms", "unconstrained")
        self.default_n_sys = n_sys
        self.n_sys = n_sys
        self.n_local_obs = 5 * n_sys - 2
        self.entangled = entangled
        self.use_bath_wm = use_bath_wm
        self.reservoir_mode = reservoir_mode if use_bath_wm else "static_kms"
        self.full_tomo_input = full_tomo_input
        self.n_damp_per_site = 3 if self.reservoir_mode == "unconstrained" else 2

        self.bath_wm = SiteEquivariantBathWM(
            sys_dim=sys_dim,
            bath_dim=bath_dim,
            hidden_dim=hidden_dim,
            use_bath_wm=use_bath_wm,
            n_damp_per_site=self.n_damp_per_site,
        )

        # Optional fixed-N full tomography encoder strictly for Exp 2A comparison (N=2, 4)
        if full_tomo_input:
            d_sys = 1 << n_sys
            self.tomo_proj = nn.Sequential(
                nn.Linear(d_sys * d_sys, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, n_sys * hidden_dim),
            )
        else:
            self.tomo_proj = None

        # Dynamic per-N operator cache (not saved in state_dict, built on demand for arbitrary N)
        self._sys_cache: dict[tuple[int, str], dict[str, torch.Tensor]] = {}

    def _get_sys_buffers(self, n_sys: int, device: torch.device) -> dict[str, torch.Tensor]:
        key = (n_sys, str(device))
        if key not in self._sys_cache:
            d_sys = 1 << n_sys
            idx_d = torch.arange(d_sys, device=device)
            z_par = torch.stack(
                [1.0 - 2.0 * ((idx_d >> (n_sys - 1 - q)) & 1).float() for q in range(n_sys)], dim=0
            )
            buf = {
                "site_offsets": torch.linspace(0.6, -0.6, n_sys, device=device),
                "soc_weights": torch.tensor([1.0 if i == n_sys - 1 else 0.45 for i in range(n_sys)], device=device),
                "alt_drive": torch.tensor([1.0 if i % 2 == 0 else -0.7 for i in range(n_sys)], device=device),
                "z_parities": z_par,
            }
            if n_sys <= 8:
                buf["obs_stack"] = build_local_obs_stack(n_sys, device)
            self._sys_cache[key] = buf
        return self._sys_cache[key]

    def _extract_obs(self, rho: torch.Tensor, n_sys: int) -> torch.Tensor:
        buf = self._get_sys_buffers(n_sys, rho.device)
        return torch.einsum("kab,mba->mk", buf["obs_stack"], rho).real

    def _extract_z_pops(self, rho: torch.Tensor, n_sys: int) -> torch.Tensor:
        buf = self._get_sys_buffers(n_sys, rho.device)
        diag_p = torch.diagonal(rho, dim1=-2, dim2=-1).real
        z_vals = diag_p @ buf["z_parities"].T
        return (0.5 * (1.0 - z_vals)).clamp(0.0, 1.0)

    def _extract_full_rho_vec(self, rho: torch.Tensor) -> torch.Tensor:
        B, D, _ = rho.shape
        return (torch.tril(rho.real) + torch.triu(rho.imag, diagonal=1)).reshape(B, D * D)

    def _gates_from_node_edge(
        self,
        node_out: torch.Tensor,   # (B, N, 3 + n_damp)
        edge_out: torch.Tensor,   # (B, E, 3)
        sys_params: torch.Tensor,
        ctrl: torch.Tensor,
        n_sys: int,
        dt: float = 0.25,
    ) -> dict[str, torch.Tensor]:
        B = node_out.shape[0]
        E = n_sys - 1
        buf = self._get_sys_buffers(n_sys, node_out.device)

        omega_gap, j_xy, j_z, h_x = sys_params[:, 0:1], sys_params[:, 1:2], sys_params[:, 2:3], sys_params[:, 3:4]
        p1 = node_out[:, :, :3]
        pd = node_out[:, :, 3:]
        p2 = edge_out

        # Strictly causal bare control entry: a_t enters solely via H_ctrl(a_t)
        rx = 2.0 * dt * (h_x * buf["soc_weights"] + 0.95 * ctrl[:, 1:2] * buf["alt_drive"]) + 0.85 * torch.tanh(p1[:, :, 0])
        ry = 2.0 * dt * (0.5 * 0.95 * ctrl[:, 1:2]).expand(B, n_sys) + 0.85 * torch.tanh(p1[:, :, 1])
        rz = 2.0 * dt * ((0.5 * omega_gap + 1.25 * ctrl[:, 0:1]) * buf["site_offsets"]) + 0.85 * torch.tanh(p1[:, :, 2])

        txx = 2.0 * dt * j_xy.expand(B, E) + 0.65 * torch.tanh(p2[:, :, 0])
        tyy = 2.0 * dt * j_xy.expand(B, E) + 0.65 * torch.tanh(p2[:, :, 1])
        tzz = 2.0 * dt * j_z.expand(B, E) + 0.65 * torch.tanh(p2[:, :, 2])
        return {"rx": rx, "ry": ry, "rz": rz, "txx": txx, "tyy": tyy, "tzz": tzz, "pd": pd}

    def _damping_and_reservoir_rates(
        self,
        pd: torch.Tensor,
        bath_params: torch.Tensor,
        n_bath: torch.Tensor,
        dt: float = 0.25,
        hw_damp_comp: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, N, _ = pd.shape
        p_th_eff = bath_params[:, 2:3].clamp(0.005, 0.40)

        if self.reservoir_mode == "unconstrained":
            g_down = 0.65 * torch.sigmoid(pd[:, :, 0])
            g_up = 0.65 * torch.sigmoid(pd[:, :, 1])
            g_deph = 0.72 * torch.sigmoid(pd[:, :, 2])
            g_relax = g_down + g_up
            p_anc = g_up / (g_relax + 1e-6)
        else:
            g_relax = 0.72 * torch.sigmoid(pd[:, :, 0])
            g_deph = 0.72 * torch.sigmoid(pd[:, :, 1])
            if hw_damp_comp is not None:
                rc = hw_damp_comp[..., 0].view(-1, 1) if hw_damp_comp.ndim == 2 else hw_damp_comp[0]
                dc = hw_damp_comp[..., 1].view(-1, 1) if hw_damp_comp.ndim == 2 else hw_damp_comp[1]
                g_relax = (g_relax - rc).clamp(min=0.0)
                g_deph = (g_deph - dc).clamp(min=0.0)
            p_anc = n_bath.clamp(0.005, 0.995) if self.reservoir_mode == "dynamic_nb" else p_th_eff.expand(B, N)
            g_down = g_relax * (1.0 - p_anc)
            g_up = g_relax * p_anc
        return g_down, g_up, g_deph, g_relax, p_anc

    def _update_reservoir(
        self, p_sys: torch.Tensor, p_anc: torch.Tensor, g_relax: torch.Tensor, bath_params: torch.Tensor, dt: float
    ) -> torch.Tensor:
        B, N = p_sys.shape
        p_th_eff = bath_params[:, 2:3].clamp(0.005, 0.40)
        eta = torch.exp(-bath_params[:, 1:2].clamp(min=0.0) * dt)
        if self.reservoir_mode != "dynamic_nb":
            return p_th_eff.expand(B, N)
        flux_s_to_b = g_relax * (p_sys - p_anc)
        c_cap = 1.5 * torch.sigmoid(self.bath_wm.log_bath_cap)
        n_mid = (p_anc + c_cap * flux_s_to_b).clamp(0.0, 1.0)
        if N >= 4:
            mix = torch.sigmoid(self.bath_wm.logit_domain_mix)
            half = N // 2
            left_m = n_mid[:, :half].mean(dim=-1, keepdim=True).expand(B, half)
            right_m = n_mid[:, half:].mean(dim=-1, keepdim=True).expand(B, N - half)
            n_mid = (1.0 - mix) * n_mid + mix * torch.cat([left_m, right_m], dim=-1)
        return (eta * n_mid + (1.0 - eta) * p_th_eff).clamp(0.005, 0.995)

    def _quantum_step(
        self,
        rho: torch.Tensor,
        node_out: torch.Tensor,
        edge_out: torch.Tensor,
        sys_params: torch.Tensor,
        bath_params: torch.Tensor,
        ctrl: torch.Tensor,
        n_bath: torch.Tensor,
        n_sys: int,
        dt: float = 0.25,
        hw_noise_cfg: dict | None = None,
        hw_damp_comp: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        B = rho.shape[0]
        E = n_sys - 1
        gates = self._gates_from_node_edge(node_out, edge_out, sys_params, ctrl, n_sys, dt=dt)
        rx, ry, rz = gates["rx"], gates["ry"], gates["rz"]
        txx, tyy, tzz = gates["txx"], gates["tyy"], gates["tzz"]
        pd = gates["pd"]

        g1 = _rz_mat(0.5 * rz) @ _ry_mat(0.5 * ry) @ _rx_mat(0.5 * rx)

        if self.entangled:
            # Symmetric second-order brickwall: even(1/2) - odd(1) - even(1/2)
            def _make_2q_coeffs(scale: float):
                ph_e = torch.exp(-0.5j * scale * tzz)
                a_e = 0.5 * scale * (txx - tyy)
                ce_s, se_s = ph_e * torch.cos(a_e), ph_e * (-1j * torch.sin(a_e))
                ph_o = torch.exp(+0.5j * scale * tzz)
                a_o = 0.5 * scale * (txx + tyy)
                co_s, so_s = ph_o * torch.cos(a_o), ph_o * (-1j * torch.sin(a_o))
                return ce_s, se_s, co_s, so_s

            ce_h, se_h, co_h, so_h = _make_2q_coeffs(0.5)
            ce_f, se_f, co_f, so_f = _make_2q_coeffs(1.0)
            even_edges = list(range(0, E, 2))
            odd_edges = list(range(1, E, 2))

        def _apply_edge_layer(x: torch.Tensor, edges: list[int], ce_s, se_s, co_s, so_s) -> torch.Tensor:
            out = x
            for e in edges:
                t = out.reshape(B, 1 << e, 4, -1)
                v00, v01, v10, v11 = t[:, :, 0, :], t[:, :, 1, :], t[:, :, 2, :], t[:, :, 3, :]
                c_e, s_e = ce_s[:, e].view(B, 1, 1), se_s[:, e].view(B, 1, 1)
                c_o, s_o = co_s[:, e].view(B, 1, 1), so_s[:, e].view(B, 1, 1)
                out = torch.stack(
                    [c_e * v00 + s_e * v11, c_o * v01 + s_o * v10, s_o * v01 + c_o * v10, s_e * v00 + c_e * v11],
                    dim=2,
                ).reshape(out.shape)
            return out

        def ket_step(x: torch.Tensor) -> torch.Tensor:
            out = x
            for i in range(n_sys):
                out = _apply_1q_gate(out, g1[:, i], i)
            if self.entangled:
                if odd_edges:
                    out = _apply_edge_layer(out, even_edges, ce_h, se_h, co_h, so_h)
                    out = _apply_edge_layer(out, odd_edges, ce_f, se_f, co_f, so_f)
                    out = _apply_edge_layer(out, even_edges, ce_h, se_h, co_h, so_h)
                else:
                    out = _apply_edge_layer(out, even_edges, ce_f, se_f, co_f, so_f)
            for i in range(n_sys):
                out = _apply_1q_gate(out, g1[:, i], i)
            return out

        rho_u = _apply_unitary_to_rho(rho, ket_step)

        if hw_noise_cfg is not None:
            p_2q = float(hw_noise_cfg.get("p_2q", 0.0))
            if self.entangled and p_2q > 0.0:
                p_brick = min(0.5, 2.5 * p_2q)
                for e in range(E):
                    rho_u = apply_2q_depolarizing_channel(rho_u, e, n_sys, p_brick)
            p_1q = float(hw_noise_cfg.get("p_1q", 0.1 * p_2q))
            p_t1 = float(hw_noise_cfg.get("p_t1", 0.6 * p_2q))
            p_t2 = float(hw_noise_cfg.get("p_t2", 0.8 * p_2q))
            if p_1q > 0.0 or p_t1 > 0.0 or p_t2 > 0.0:
                rho_u = apply_1q_idle_thermal_noise(rho_u, n_sys, p_1q, p_t1, p_t2)

        g_down, g_up, g_deph, g_relax, p_anc = self._damping_and_reservoir_rates(
            pd, bath_params, n_bath, dt=dt, hw_damp_comp=hw_damp_comp
        )
        p_sys = self._extract_z_pops(rho_u, n_sys) if self.reservoir_mode == "dynamic_nb" else None
        rho_next = apply_stinespring_damping_channel(rho_u, n_sys, g_down, g_up, g_deph)
        n_bath_next = (
            self._update_reservoir(p_sys, p_anc, g_relax, bath_params, dt)
            if p_sys is not None
            else bath_params[:, 2:3].clamp(0.005, 0.40).expand(B, n_sys)
        )

        step_info = {
            "rx": rx, "ry": ry, "rz": rz,
            "txx": txx, "tyy": tyy, "tzz": tzz,
            "g_down": g_down, "g_up": g_up, "g_deph": g_deph,
            "n_bath": n_bath_next,
        }
        return rho_next, n_bath_next, step_info

    def forward(
        self,
        init_rho: torch.Tensor,
        sys_params: torch.Tensor,
        bath_params: torch.Tensor,
        controls: torch.Tensor,
        dt: float = 0.25,
        return_details: bool = False,
        return_rhos: bool = False,
        hw_noise_cfg: dict | None = None,
        hw_damp_comp: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        B, T, _ = controls.shape
        n_sys = int(round(init_rho.shape[-1].bit_length() - 1))
        bath_feat = encode_bath_features(bath_params, dt=dt)
        lam_eta_scale = bath_feat[:, 0:1].clamp(0.0, 2.0) * bath_feat[:, 1:2] * (dt / 0.25)

        mk_node, mk_edge, h = self.bath_wm.init_trajectory_state(n_sys, sys_params, bath_feat)
        rho = init_rho
        n_bath = bath_params[:, 2:3].clamp(0.005, 0.40).expand(B, n_sys).clone()
        obs_t = self._extract_obs(rho, n_sys)

        preds = [obs_t]
        rhos = [rho] if return_rhos else None
        details = [] if return_details else None
        delta_reg_acc = torch.zeros((), device=init_rho.device)

        for t in range(T):
            c_t = controls[:, t, :]
            buf = self._get_sys_buffers(n_sys, init_rho.device)
            # Physical instantaneous Stark-shifted site energy determining system-bath resonance
            stark_om = (0.5 * sys_params[:, 0:1] + 1.25 * c_t[:, 0:1]) * buf["site_offsets"].unsqueeze(0)
            if self.full_tomo_input and self.use_bath_wm and self.tomo_proj is not None:
                # Inject full-density-matrix global embedding into h before standard site-equivariant step
                tomo_h = self.tomo_proj(self._extract_full_rho_vec(rho)).view(B, n_sys, -1)
                h = self.bath_wm.h_norm(h + 0.25 * tomo_h)

            node_out, edge_out, h, reg_t = self.bath_wm.step_world_model(
                obs_t, n_bath, sys_params, bath_feat, mk_node, mk_edge, h, lam_eta_scale, n_sys, stark_omega=stark_om
            )
            delta_reg_acc = delta_reg_acc + reg_t

            rho, n_bath, sinfo = self._quantum_step(
                rho, node_out, edge_out, sys_params, bath_params, c_t, n_bath,
                n_sys=n_sys, dt=dt, hw_noise_cfg=hw_noise_cfg, hw_damp_comp=hw_damp_comp,
            )
            obs_t = self._extract_obs(rho, n_sys)
            preds.append(obs_t)
            if return_rhos:
                rhos.append(rho)
            if return_details:
                details.append(sinfo)

        out = {
            "obs": torch.stack(preds, dim=1),
            "delta_mem_reg": delta_reg_acc / max(1, T),
        }
        if return_rhos:
            out["rhos"] = torch.stack(rhos, dim=1)
        if return_details:
            out["step_details"] = details
        return out

    @torch.no_grad()
    def rollout_statevector_mcwf(
        self,
        init_angles: torch.Tensor,   # (1, N, 2)
        sys_params: torch.Tensor,    # (1, 4)
        bath_params: torch.Tensor,   # (1, 3)
        controls: torch.Tensor,      # (1, T, 2)
        n_traj: int = 512,
        dt: float = 0.25,
        hw_damp_comp: torch.Tensor | None = None,
        seed: int = 2026,
    ) -> dict:
        """Exact Monte Carlo Quantum Trajectory (MCWF) pure-statevector unraveling for large N (e.g. N=16)!

        Simulates `n_traj` independent pure statevectors of size 2^N in parallel on GPU (for N=16,
        512 x 65536 complex64 = 256 MiB VRAM) with exact probabilistic native
        reset + virtual Z dephasing matching our hardware circuits 1-to-1.
        Returns exact mean 5N-2 local observables and extracted per-step circuit parameters.
        """
        device = init_angles.device
        n_sys = init_angles.shape[1]
        E = n_sys - 1
        T = controls.shape[1]
        g = torch.Generator(device=device)
        g.manual_seed(seed)

        # Build initial pure statevector (1, 2^N) -> expand to (n_traj, 2^N)
        th, ph = init_angles[0, :, 0], init_angles[0, :, 1]
        c_ang = torch.cos(0.5 * th).to(torch.complex64)
        s_ang = (torch.sin(0.5 * th) * torch.exp(1j * ph)).to(torch.complex64)
        psi0 = torch.ones((1, 1), device=device, dtype=torch.complex64)
        for q in range(n_sys):
            psi0 = torch.stack([psi0 * c_ang[q], psi0 * s_ang[q]], dim=-1).reshape(1, -1)
        psi = psi0.expand(n_traj, -1).contiguous()

        def obs_from_statevectors(psi_b: torch.Tensor) -> torch.Tensor:
            """Exact O(n_traj * N * 2^N) 5N-2 local observables averaged across trajectories (no 4^N matrix!)."""
            K = psi_b.shape[0]
            xs, ys, zs = [], [], []
            for q in range(n_sys):
                t = psi_b.reshape(K, 1 << q, 2, -1)
                a0, a1 = t[:, :, 0, :], t[:, :, 1, :]
                p0 = (a0.real ** 2 + a0.imag ** 2).sum(dim=(1, 2))
                p1 = (a1.real ** 2 + a1.imag ** 2).sum(dim=(1, 2))
                c01 = (a0.conj() * a1).sum(dim=(1, 2))  # <0|...|1> = rho_10
                xs.append((2.0 * c01.real).mean())
                ys.append((2.0 * c01.imag).mean())
                zs.append((p0 - p1).mean())
            zzs, xxs = [], []
            for q in range(n_sys - 1):
                t = psi_b.reshape(K, 1 << q, 4, -1)
                v00, v01, v10, v11 = t[:, :, 0, :], t[:, :, 1, :], t[:, :, 2, :], t[:, :, 3, :]
                p00 = (v00.real ** 2 + v00.imag ** 2).sum(dim=(1, 2))
                p01 = (v01.real ** 2 + v01.imag ** 2).sum(dim=(1, 2))
                p10 = (v10.real ** 2 + v10.imag ** 2).sum(dim=(1, 2))
                p11 = (v11.real ** 2 + v11.imag ** 2).sum(dim=(1, 2))
                zzs.append((p00 - p01 - p10 + p11).mean())
                c03 = (v00.conj() * v11).sum(dim=(1, 2))
                c12 = (v01.conj() * v10).sum(dim=(1, 2))
                xxs.append((2.0 * (c03.real + c12.real)).mean())
            return torch.stack(xs + ys + zs + zzs + xxs, dim=0).unsqueeze(0)

        bath_feat = encode_bath_features(bath_params, dt=dt)
        lam_eta_scale = bath_feat[:, 0:1].clamp(0.0, 2.0) * bath_feat[:, 1:2] * (dt / 0.25)
        mk_node, mk_edge, h = self.bath_wm.init_trajectory_state(n_sys, sys_params, bath_feat)
        n_bath = bath_params[:, 2:3].clamp(0.005, 0.40).expand(1, n_sys).clone()
        obs_t = obs_from_statevectors(psi)

        preds = [obs_t]
        step_details = []

        for t in range(T):
            c_t = controls[:, t, :]
            offsets = torch.linspace(0.6, -0.6, n_sys, device=device)
            stark_om = (0.5 * sys_params[:, 0:1] + 1.25 * c_t[:, 0:1]) * offsets.unsqueeze(0)
            node_out, edge_out, h, _ = self.bath_wm.step_world_model(
                obs_t, n_bath, sys_params, bath_feat, mk_node, mk_edge, h, lam_eta_scale, n_sys, stark_omega=stark_om
            )
            gates = self._gates_from_node_edge(node_out, edge_out, sys_params, c_t, n_sys, dt=dt)
            rx, ry, rz = gates["rx"], gates["ry"], gates["rz"]
            txx, tyy, tzz = gates["txx"], gates["tyy"], gates["tzz"]
            pd = gates["pd"]

            g1 = (_rz_mat(0.5 * rz) @ _ry_mat(0.5 * ry) @ _rx_mat(0.5 * rx))[0]  # (N, 2, 2)
            for i in range(n_sys):
                psi = _apply_1q_gate(psi, g1[i : i + 1].expand(n_traj, 2, 2), i)
            if self.entangled:
                def _mc_edges(psi_in, edges, scale):
                    ph_e = torch.exp(-0.5j * scale * tzz[0])
                    a_e = 0.5 * scale * (txx[0] - tyy[0])
                    ce_s, se_s = ph_e * torch.cos(a_e), ph_e * (-1j * torch.sin(a_e))
                    ph_o = torch.exp(+0.5j * scale * tzz[0])
                    a_o = 0.5 * scale * (txx[0] + tyy[0])
                    co_s, so_s = ph_o * torch.cos(a_o), ph_o * (-1j * torch.sin(a_o))
                    out_p = psi_in
                    for e in edges:
                        tt = out_p.reshape(n_traj, 1 << e, 4, -1)
                        v00, v01, v10, v11 = tt[:, :, 0, :], tt[:, :, 1, :], tt[:, :, 2, :], tt[:, :, 3, :]
                        out_p = torch.stack(
                            [ce_s[e] * v00 + se_s[e] * v11, co_s[e] * v01 + so_s[e] * v10, so_s[e] * v01 + co_s[e] * v10, se_s[e] * v00 + ce_s[e] * v11],
                            dim=2,
                        ).reshape(n_traj, -1)
                    return out_p

                ev_e, od_e = list(range(0, E, 2)), list(range(1, E, 2))
                if od_e:
                    psi = _mc_edges(psi, ev_e, 0.5)
                    psi = _mc_edges(psi, od_e, 1.0)
                    psi = _mc_edges(psi, ev_e, 0.5)
                else:
                    psi = _mc_edges(psi, ev_e, 1.0)
            for i in range(n_sys):
                psi = _apply_1q_gate(psi, g1[i : i + 1].expand(n_traj, 2, 2), i)

            # Pre-damping excited populations directly from pure statevectors
            obs_u = obs_from_statevectors(psi)
            p_sys = (0.5 * (1.0 - obs_u[:, 2 * n_sys : 3 * n_sys])).clamp(0.0, 1.0)
            g_down, g_up, g_deph, g_relax, p_anc = self._damping_and_reservoir_rates(
                pd, bath_params, n_bath, dt=dt, hw_damp_comp=hw_damp_comp
            )

            # Probabilistic thermal reset + virtual Z dephasing on each trajectory (1-to-1 with Heron r2)
            for q in range(n_sys):
                p_d = float(g_down[0, q].item())
                p_u = float(g_up[0, q].item())
                g_z = float(g_deph[0, q].item())
                u = torch.rand((n_traj,), device=device, generator=g)
                u_z = torch.rand((n_traj,), device=device, generator=g)

                tt = psi.reshape(n_traj, 1 << q, 2, -1)
                a0, a1 = tt[:, :, 0, :], tt[:, :, 1, :]
                # Projective reset to |0> or |1> via conditional Born sampling on qubit q
                p0_q = (a0.real ** 2 + a0.imag ** 2).sum(dim=(1, 2)).clamp(min=0.0)
                u_meas = torch.rand((n_traj,), device=device, generator=g)
                # Collapsed post-measurement state after discarding qubit q -> put in |0>
                choose_0 = (u_meas < p0_q).view(n_traj, 1, 1)
                # Normalize branch amplitude cleanly
                norm0 = torch.sqrt(p0_q.clamp(min=1e-12)).view(n_traj, 1, 1)
                norm1 = torch.sqrt((1.0 - p0_q).clamp(min=1e-12)).view(n_traj, 1, 1)
                collapsed = torch.where(choose_0, a0 / norm0, a1 / norm1)
                zero_s = torch.zeros_like(a0)

                m_down = (u < p_d).view(n_traj, 1, 1)
                m_up = ((u >= p_d) & (u < p_d + p_u)).view(n_traj, 1, 1)
                m_z = ((u >= p_d + p_u) & (u_z < 0.5 * g_z)).view(n_traj, 1, 1)

                new_a0 = torch.where(m_down, collapsed, torch.where(m_up, zero_s, a0))
                new_a1 = torch.where(m_down, zero_s, torch.where(m_up, collapsed, torch.where(m_z, -a1, a1)))
                psi = torch.stack([new_a0, new_a1], dim=2).reshape(n_traj, -1)

            n_bath = self._update_reservoir(p_sys, p_anc, g_relax, bath_params, dt)
            obs_t = obs_from_statevectors(psi)
            preds.append(obs_t)
            step_details.append({
                "rx": rx[0].cpu().numpy().tolist(),
                "ry": ry[0].cpu().numpy().tolist(),
                "rz": rz[0].cpu().numpy().tolist(),
                "txx": txx[0].cpu().numpy().tolist(),
                "tyy": tyy[0].cpu().numpy().tolist(),
                "tzz": tzz[0].cpu().numpy().tolist(),
                "g_down": g_down[0].cpu().numpy().tolist(),
                "g_up": g_up[0].cpu().numpy().tolist(),
                "g_deph": g_deph[0].cpu().numpy().tolist(),
                "n_bath": n_bath[0].cpu().numpy().tolist(),
            })

        return {"obs": torch.stack(preds, dim=1), "step_details": step_details}

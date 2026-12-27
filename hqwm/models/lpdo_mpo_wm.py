"""Locally Purified Density Operator (LPDO / MPO) Classical World Model baseline.

Uses the EXACT SAME size-invariant O(1) (~100k param) `SiteEquivariantBathWM` as `HQWM`,
replacing only the 2^N quantum core with a strictly PSD bond-dimension-chi locally purified
tensor network (rho = X X^dag, Werner et al. PRL 2016) evolved via differentiable TEBD SVD.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from hqwm.models.hqwm import (
    _rx_mat,
    _ry_mat,
    _rz_mat,
    encode_bath_features,
    SiteEquivariantBathWM,
)


class _SafeComplexSVD(torch.autograd.Function):
    """Differentiable complex SVD with Lorentzian broadening (Liao et al., PRX 9, 031041, 2019)."""

    @staticmethod
    def forward(ctx, A: torch.Tensor):
        U, S, Vh = torch.linalg.svd(A, full_matrices=False)
        ctx.save_for_backward(U, S, Vh)
        return U, S, Vh

    @staticmethod
    def backward(ctx, dU: torch.Tensor, dS: torch.Tensor, dVh: torch.Tensor):
        U, S, Vh = ctx.saved_tensors
        eps = 1e-6
        V = Vh.conj().transpose(-2, -1)
        S2 = S * S
        diff = S2.unsqueeze(-2) - S2.unsqueeze(-1)
        F = diff / (diff * diff + eps)
        eye = torch.eye(S.shape[-1], device=S.device, dtype=S.dtype)
        F = F * (1.0 - eye)

        S_safe = S / (S * S + eps)
        Ut_dU = U.conj().transpose(-2, -1) @ dU
        Vt_dV = V.conj().transpose(-2, -1) @ dVh.conj().transpose(-2, -1)

        J_u = F * (Ut_dU - Ut_dU.conj().transpose(-2, -1))
        J_v = F * (Vt_dV - Vt_dV.conj().transpose(-2, -1))
        d_diag = torch.diagonal(Ut_dU, dim1=-2, dim2=-1)
        imag_phase = (0.5 * (d_diag - d_diag.conj())) * S_safe

        core = torch.diag_embed(dS.to(U.dtype) + imag_phase) + J_u * S.unsqueeze(-2) + S.unsqueeze(-1) * J_v
        grad_A = U @ core @ Vh

        m, n = U.shape[-2], Vh.shape[-1]
        k = S.shape[-1]
        if m > k:
            dU_perp = dU - U @ Ut_dU
            grad_A = grad_A + (dU_perp * S_safe.unsqueeze(-2)) @ Vh
        if n > k:
            dV = dVh.conj().transpose(-2, -1)
            dV_perp = dV - V @ Vt_dV
            grad_A = grad_A + U @ (S_safe.unsqueeze(-1) * dV_perp.conj().transpose(-2, -1))
        return grad_A


def safe_svd(A: torch.Tensor):
    return _SafeComplexSVD.apply(A)


def _exact_stinespring_kraus_4(
    p_down: torch.Tensor, p_up: torch.Tensor, g_deph: torch.Tensor
) -> torch.Tensor:
    """Exact analytical 4-operator Kraus set (B, 4, 2, 2) of the 1-qubit Stinespring channel."""
    B = p_down.shape[0]
    p_tot = (p_down + p_up).clamp(max=0.95)
    scale = p_tot / (p_down + p_up + 1e-8)
    pd = p_down * scale
    pu = p_up * scale

    a = (1.0 - pu).clamp(min=1e-6)
    b = (1.0 - pd).clamp(min=1e-6)
    c = torch.sqrt(a * b) * (1.0 - g_deph)

    t = 0.5 * (a + b)
    d = 0.5 * (a - b)
    r = torch.sqrt(d * d + c * c + 1e-12)
    lam_p = (t + r).clamp(min=0.0)
    lam_m = (t - r).clamp(min=0.0)

    cos_2phi = (d / r).clamp(-1.0, 1.0)
    cos_phi = torch.sqrt(0.5 * (1.0 + cos_2phi).clamp(min=0.0))
    sin_phi = torch.sqrt(0.5 * (1.0 - cos_2phi).clamp(min=0.0)) * torch.sign(c + 1e-12)

    s_lp = torch.sqrt(lam_p)
    s_lm = torch.sqrt(lam_m)
    s_pd = torch.sqrt(pd.clamp(min=0.0))
    s_pu = torch.sqrt(pu.clamp(min=0.0))

    K = torch.zeros((B, 4, 2, 2), device=p_down.device, dtype=torch.complex64)
    K[:, 0, 0, 0] = s_lp * cos_phi
    K[:, 0, 1, 1] = s_lp * sin_phi
    K[:, 1, 0, 0] = -s_lm * sin_phi
    K[:, 1, 1, 1] = s_lm * cos_phi
    K[:, 2, 0, 1] = s_pd
    K[:, 3, 1, 0] = s_pu
    return K


class LPDO_MPO_WM(nn.Module):
    """Size-Invariant Compressed LPDO/MPO Classical World Model (exact PSD, O(N chi^3) TEBD step)."""

    def __init__(
        self,
        n_sys: int = 4,
        chi: int = 4,
        d_kraus: int = 2,
        sys_dim: int = 4,
        bath_dim: int = 3,
        hidden_dim: int = 80,
    ):
        super().__init__()
        self.default_n_sys = n_sys
        self.chi = chi
        self.d_kraus = d_kraus

        self.register_buffer("op_X", torch.tensor([[0, 1], [1, 0]], dtype=torch.complex64))
        self.register_buffer("op_Y", torch.tensor([[0, -1j], [1j, 0]], dtype=torch.complex64))
        self.register_buffer("op_Z", torch.tensor([[1, 0], [0, -1]], dtype=torch.complex64))

        # Identical O(1) SiteEquivariantBathWM as HQWM
        self.bath_wm = SiteEquivariantBathWM(
            sys_dim=sys_dim, bath_dim=bath_dim, hidden_dim=hidden_dim, use_bath_wm=True, n_damp_per_site=2
        )

    def init_lpdo_from_angles(self, init_angles: torch.Tensor) -> list[torch.Tensor]:
        B, N, _ = init_angles.shape
        th, ph = init_angles[:, :, 0], init_angles[:, :, 1]
        c = torch.cos(0.5 * th).to(torch.complex64)
        s = (torch.sin(0.5 * th) * torch.exp(1j * ph)).to(torch.complex64)
        return [torch.stack([c[:, q], s[:, q]], dim=-1).view(B, 1, 2, 1, 1) for q in range(N)]

    def _transfer_left_fast(self, L: torch.Tensor, A: torch.Tensor, op: torch.Tensor | None = None) -> torch.Tensor:
        T1 = torch.einsum("bij,biskr->bjskr", L, A)
        if op is not None:
            T1 = torch.einsum("qs,bjskr->bjqkr", op, T1)
        return torch.einsum("bjskr,bjsku->bru", T1, A.conj())

    def _transfer_right_fast(self, R: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        T1 = torch.einsum("blskr,bru->blsku", A, R)
        return torch.einsum("blsku,bpsku->blp", T1, A.conj())

    def extract_local_observables(self, tensors: list[torch.Tensor]) -> torch.Tensor:
        N = len(tensors)
        B = tensors[0].shape[0]
        device = tensors[0].device

        L_envs = [torch.ones((B, 1, 1), device=device, dtype=torch.complex64)]
        for i in range(N):
            L_envs.append(self._transfer_left_fast(L_envs[-1], tensors[i], None))

        R_envs = [None] * (N + 1)
        R_envs[N] = torch.ones((B, 1, 1), device=device, dtype=torch.complex64)
        for i in range(N - 1, -1, -1):
            R_envs[i] = self._transfer_right_fast(R_envs[i + 1], tensors[i])

        norm = L_envs[N][:, 0, 0].real.clamp(min=1e-8)

        xs, ys, zs = [], [], []
        for i in range(N):
            Lx = self._transfer_left_fast(L_envs[i], tensors[i], self.op_X)
            Ly = self._transfer_left_fast(L_envs[i], tensors[i], self.op_Y)
            Lz = self._transfer_left_fast(L_envs[i], tensors[i], self.op_Z)
            xs.append(torch.einsum("bij,bij->b", Lx, R_envs[i + 1]).real / norm)
            ys.append(torch.einsum("bij,bij->b", Ly, R_envs[i + 1]).real / norm)
            zs.append(torch.einsum("bij,bij->b", Lz, R_envs[i + 1]).real / norm)

        zzs, xxs = [], []
        for i in range(N - 1):
            Lz2 = self._transfer_left_fast(self._transfer_left_fast(L_envs[i], tensors[i], self.op_Z), tensors[i + 1], self.op_Z)
            zzs.append(torch.einsum("bij,bij->b", Lz2, R_envs[i + 2]).real / norm)
            Lx2 = self._transfer_left_fast(self._transfer_left_fast(L_envs[i], tensors[i], self.op_X), tensors[i + 1], self.op_X)
            xxs.append(torch.einsum("bij,bij->b", Lx2, R_envs[i + 2]).real / norm)

        return torch.stack(xs + ys + zs + zzs + xxs, dim=-1).clamp(-1.0, 1.0)

    def _apply_2q_tebd_brick(
        self, A1: torch.Tensor, A2: torch.Tensor, ce: torch.Tensor, se: torch.Tensor, co: torch.Tensor, so: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, l, _, k1, m = A1.shape
        _, _, _, k2, r = A2.shape
        th = torch.einsum("blpkm,bmjqr->blpjkqr", A1, A2)
        th = th.permute(0, 1, 4, 5, 6, 2, 3).reshape(B, l * k1 * k2 * r, 4)
        v00, v01, v10, v11 = th[:, :, 0], th[:, :, 1], th[:, :, 2], th[:, :, 3]
        c_e, s_e = ce.view(B, 1), se.view(B, 1)
        c_o, s_o = co.view(B, 1), so.view(B, 1)
        out = torch.stack(
            [c_e * v00 + s_e * v11, c_o * v01 + s_o * v10, s_o * v01 + c_o * v10, s_e * v00 + c_e * v11],
            dim=-1,
        )
        mat = out.view(B, l, k1, k2, r, 2, 2).permute(0, 1, 5, 2, 6, 3, 4).reshape(B, l * 2 * k1, 2 * k2 * r)
        U, S, Vh = safe_svd(mat)
        chi_new = min(self.chi, S.shape[-1])
        sqrt_S = torch.sqrt(S[:, :chi_new].clamp(min=0.0) + 1e-12).to(U.dtype)
        new_A1 = (U[:, :, :chi_new] * sqrt_S.unsqueeze(1)).reshape(B, l, 2, k1, chi_new)
        new_A2 = (sqrt_S.unsqueeze(2) * Vh[:, :chi_new, :]).reshape(B, chi_new, 2, k2, r)
        return new_A1, new_A2

    def _apply_local_kraus_and_compress(self, A: torch.Tensor, K_ops: torch.Tensor) -> torch.Tensor:
        B, l, _, k_old, r = A.shape
        A_exp = torch.einsum("bmqp,blpkr->blqkmr", K_ops, A)
        k_tot = k_old * 4
        if k_tot <= self.d_kraus:
            return A_exp.reshape(B, l, 2, k_tot, r)
        mat = A_exp.permute(0, 1, 2, 5, 3, 4).reshape(B, l * 2 * r, k_tot)
        U, S, _ = safe_svd(mat)
        k_keep = min(self.d_kraus, S.shape[-1])
        A_comp = U[:, :, :k_keep] * S[:, :k_keep].to(U.dtype).unsqueeze(1)
        return A_comp.reshape(B, l, 2, r, k_keep).permute(0, 1, 2, 4, 3).contiguous()

    def _normalize_lpdo(self, tensors: list[torch.Tensor]) -> list[torch.Tensor]:
        B = tensors[0].shape[0]
        N = len(tensors)
        L = torch.ones((B, 1, 1), device=tensors[0].device, dtype=torch.complex64)
        for A in tensors:
            L = self._transfer_left_fast(L, A, None)
        tr = L[:, 0, 0].real.clamp(min=1e-8)
        scale = (tr ** (-0.5 / N)).to(torch.complex64).view(B, 1, 1, 1, 1)
        return [A * scale for A in tensors]

    def _lpdo_step(
        self,
        tensors: list[torch.Tensor],
        node_out: torch.Tensor,
        edge_out: torch.Tensor,
        sys_params: torch.Tensor,
        bath_params: torch.Tensor,
        ctrl: torch.Tensor,
        n_bath: torch.Tensor,
        dt: float = 0.25,
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        B = node_out.shape[0]
        N = len(tensors)
        E = N - 1
        device = node_out.device

        offsets = torch.linspace(0.6, -0.6, N, device=device)
        soc_w = torch.tensor([1.0 if i == N - 1 else 0.45 for i in range(N)], device=device)
        alt_d = torch.tensor([1.0 if i % 2 == 0 else -0.7 for i in range(N)], device=device)

        omega_gap, j_xy, j_z, h_x = sys_params[:, 0:1], sys_params[:, 1:2], sys_params[:, 2:3], sys_params[:, 3:4]
        p1, pd, p2 = node_out[:, :, :3], node_out[:, :, 3:], edge_out

        rx = 2.0 * dt * (h_x * soc_w + 0.95 * ctrl[:, 1:2] * alt_d) + 0.85 * torch.tanh(p1[:, :, 0])
        ry = 2.0 * dt * (0.5 * 0.95 * ctrl[:, 1:2]).expand(B, N) + 0.85 * torch.tanh(p1[:, :, 1])
        rz = 2.0 * dt * ((0.5 * omega_gap + 1.25 * ctrl[:, 0:1]) * offsets) + 0.85 * torch.tanh(p1[:, :, 2])
        g1 = _rz_mat(0.5 * rz) @ _ry_mat(0.5 * ry) @ _rx_mat(0.5 * rx)

        txx = 2.0 * dt * j_xy.expand(B, E) + 0.65 * torch.tanh(p2[:, :, 0])
        tyy = 2.0 * dt * j_xy.expand(B, E) + 0.65 * torch.tanh(p2[:, :, 1])
        tzz = 2.0 * dt * j_z.expand(B, E) + 0.65 * torch.tanh(p2[:, :, 2])

        def _lpdo_2q_coeffs(scale: float):
            ph_e = torch.exp(-0.5j * scale * tzz)
            a_e = 0.5 * scale * (txx - tyy)
            ce_s, se_s = ph_e * torch.cos(a_e), ph_e * (-1j * torch.sin(a_e))
            ph_o = torch.exp(+0.5j * scale * tzz)
            a_o = 0.5 * scale * (txx + tyy)
            co_s, so_s = ph_o * torch.cos(a_o), ph_o * (-1j * torch.sin(a_o))
            return ce_s, se_s, co_s, so_s

        ce_h, se_h, co_h, so_h = _lpdo_2q_coeffs(0.5)
        ce_f, se_f, co_f, so_f = _lpdo_2q_coeffs(1.0)
        even_e, odd_e = list(range(0, E, 2)), list(range(1, E, 2))

        ts = [torch.einsum("bqp,blpkr->blqkr", g1[:, i], tensors[i]) for i in range(N)]
        if odd_e:
            for e in even_e:
                ts[e], ts[e + 1] = self._apply_2q_tebd_brick(ts[e], ts[e + 1], ce_h[:, e], se_h[:, e], co_h[:, e], so_h[:, e])
            for e in odd_e:
                ts[e], ts[e + 1] = self._apply_2q_tebd_brick(ts[e], ts[e + 1], ce_f[:, e], se_f[:, e], co_f[:, e], so_f[:, e])
            for e in even_e:
                ts[e], ts[e + 1] = self._apply_2q_tebd_brick(ts[e], ts[e + 1], ce_h[:, e], se_h[:, e], co_h[:, e], so_h[:, e])
        else:
            for e in even_e:
                ts[e], ts[e + 1] = self._apply_2q_tebd_brick(ts[e], ts[e + 1], ce_f[:, e], se_f[:, e], co_f[:, e], so_f[:, e])
        ts = [torch.einsum("bqp,blpkr->blqkr", g1[:, i], ts[i]) for i in range(N)]

        obs_u = self.extract_local_observables(ts)
        p_sys = (0.5 * (1.0 - obs_u[:, 2 * N : 3 * N])).clamp(0.0, 1.0)

        g_relax = 0.72 * torch.sigmoid(pd[:, :, 0])
        g_deph = 0.72 * torch.sigmoid(pd[:, :, 1])
        p_th_eff = bath_params[:, 2:3].clamp(0.005, 0.40)
        eta = torch.exp(-bath_params[:, 1:2].clamp(min=0.0) * dt)
        p_anc = n_bath.clamp(0.005, 0.995)
        g_down = g_relax * (1.0 - p_anc)
        g_up = g_relax * p_anc

        for i in range(N):
            K_i = _exact_stinespring_kraus_4(g_down[:, i], g_up[:, i], g_deph[:, i])
            ts[i] = self._apply_local_kraus_and_compress(ts[i], K_i)
        ts = self._normalize_lpdo(ts)

        flux_s_to_b = g_relax * (p_sys - p_anc)
        c_cap = 1.5 * torch.sigmoid(self.bath_wm.log_bath_cap)
        n_mid = (p_anc + c_cap * flux_s_to_b).clamp(0.0, 1.0)
        if N >= 4:
            mix = torch.sigmoid(self.bath_wm.logit_domain_mix)
            half = N // 2
            left_m = n_mid[:, :half].mean(dim=-1, keepdim=True).expand(B, half)
            right_m = n_mid[:, half:].mean(dim=-1, keepdim=True).expand(B, N - half)
            n_mid = (1.0 - mix) * n_mid + mix * torch.cat([left_m, right_m], dim=-1)
        n_bath_next = (eta * n_mid + (1.0 - eta) * p_th_eff).clamp(0.005, 0.995)
        return ts, n_bath_next

    def forward(
        self,
        init_angles: torch.Tensor,
        sys_params: torch.Tensor,
        bath_params: torch.Tensor,
        controls: torch.Tensor,
        dt: float = 0.25,
    ) -> dict[str, torch.Tensor]:
        B, T, _ = controls.shape
        n_sys = init_angles.shape[1]
        bath_feat = encode_bath_features(bath_params, dt=dt)
        lam_eta_scale = bath_feat[:, 0:1].clamp(0.0, 2.0) * bath_feat[:, 1:2] * (dt / 0.25)

        mk_node, mk_edge, h = self.bath_wm.init_trajectory_state(n_sys, sys_params, bath_feat)
        tensors = self.init_lpdo_from_angles(init_angles)
        n_bath = bath_params[:, 2:3].clamp(0.005, 0.40).expand(B, n_sys).clone()
        obs_t = self.extract_local_observables(tensors)

        preds = [obs_t]
        delta_reg_acc = torch.zeros((), device=init_angles.device)

        for t in range(T):
            c_t = controls[:, t, :]
            offsets = torch.linspace(0.6, -0.6, n_sys, device=init_angles.device)
            stark_om = (0.5 * sys_params[:, 0:1] + 1.25 * c_t[:, 0:1]) * offsets.unsqueeze(0)
            node_out, edge_out, h, reg_t = self.bath_wm.step_world_model(
                obs_t, n_bath, sys_params, bath_feat, mk_node, mk_edge, h, lam_eta_scale, n_sys, stark_omega=stark_om
            )
            delta_reg_acc = delta_reg_acc + reg_t
            tensors, n_bath = self._lpdo_step(tensors, node_out, edge_out, sys_params, bath_params, c_t, n_bath, dt=dt)
            obs_t = self.extract_local_observables(tensors)
            preds.append(obs_t)

        return {"obs": torch.stack(preds, dim=1), "delta_mem_reg": delta_reg_acc / max(1, T)}

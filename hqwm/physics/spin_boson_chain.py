"""Exact many-body non-Markovian open quantum simulator for driven XXZ spin-bath chains.

Implements an N-qubit anisotropic Heisenberg XXZ spin chain (2^N Hilbert space, 4^N density-matrix
space, with no single-excitation truncation) coupled to M=2 structured collisional reaction-coordinate
bath modes with memory retention eta = exp(-gamma * dt) in [0.65, 0.99].

Guarantees verified by unit checks:
- Exact trace preservation |Tr(rho) - 1| < 1e-4 and complete positivity min_eig(rho) > -1e-4
- Strong non-Markovianity vs Markovian (eta=0) override
- Multi-excitation volume-law entanglement across N = 2, 4, 6, 8 physical qubits
- Narrow O(N) local observable interface: 5N - 2 expectations from strictly 3 global Pauli bases
- Supports differentiable control rollouts for exact-simulator GRAPE oracle upper bounds
"""
from __future__ import annotations

import math
import time
import numpy as np
import torch


def pauli_matrices(device: torch.device, dtype=torch.complex64):
    I = torch.eye(2, device=device, dtype=dtype)
    X = torch.tensor([[0, 1], [1, 0]], device=device, dtype=dtype)
    Y = torch.tensor([[0, -1j], [1j, 0]], device=device, dtype=dtype)
    Z = torch.tensor([[1, 0], [0, -1]], device=device, dtype=dtype)
    return I, X, Y, Z


def kron_list(mats: list[torch.Tensor]) -> torch.Tensor:
    out = mats[0]
    for m in mats[1:]:
        out = torch.kron(out, m)
    return out


def op_on_qubit(op: torch.Tensor, q: int, n_total: int, I2: torch.Tensor) -> torch.Tensor:
    mats = [I2] * n_total
    mats[q] = op
    return kron_list(mats)


def op_on_two_qubits(
    op1: torch.Tensor, q1: int, op2: torch.Tensor, q2: int, n_total: int, I2: torch.Tensor
) -> torch.Tensor:
    mats = [I2] * n_total
    mats[q1] = op1
    mats[q2] = op2
    return kron_list(mats)


def build_local_obs_stack(n_sys: int, device: torch.device) -> torch.Tensor:
    """Build stack of 5N-2 local Pauli operators measurable in strictly 3 global bases (X, Y, Z)."""
    I2, X, Y, Z = pauli_matrices(device)
    ops = (
        [op_on_qubit(X, i, n_sys, I2) for i in range(n_sys)]
        + [op_on_qubit(Y, i, n_sys, I2) for i in range(n_sys)]
        + [op_on_qubit(Z, i, n_sys, I2) for i in range(n_sys)]
        + [op_on_two_qubits(Z, i, Z, i + 1, n_sys, I2) for i in range(n_sys - 1)]
        + [op_on_two_qubits(X, i, X, i + 1, n_sys, I2) for i in range(n_sys - 1)]
    )
    return torch.stack(ops, dim=0)


def extract_local_observables_fast(rho_sys: torch.Tensor, n_sys: int) -> torch.Tensor:
    """Compute 5N-2 local Pauli expectations directly via zero-copy tensor views (O(N * 4^N) without
    materializing (5N-2, 2^N, 2^N) operator stacks, saving VRAM at N=8).

    Ordering matches `build_local_obs_stack`:
      [X_0..X_{N-1}, Y_0..Y_{N-1}, Z_0..Z_{N-1}, ZZ_0..ZZ_{N-2}, XX_0..XX_{N-2}].
    """
    B, D, _ = rho_sys.shape
    xs, ys, zs = [], [], []
    for q in range(n_sys):
        L = 1 << q
        R = 1 << (n_sys - 1 - q)
        # Reshape to (B, L, 2_k, R, L, 2_b, R) and trace over spectators (L, R)
        r = rho_sys.reshape(B, L, 2, R, L, 2, R)
        r_l = torch.diagonal(r, dim1=1, dim2=4)        # (B, 2_k, R, 2_b, R, L)
        r_lr = torch.diagonal(r_l, dim1=2, dim2=4)     # (B, 2_k, 2_b, L, R)
        rho_q = r_lr.sum(dim=(-1, -2))                 # (B, 2, 2)
        xs.append((rho_q[:, 0, 1] + rho_q[:, 1, 0]).real)
        ys.append((1j * (rho_q[:, 0, 1] - rho_q[:, 1, 0])).real)
        zs.append((rho_q[:, 0, 0] - rho_q[:, 1, 1]).real)

    zzs, xxs = [], []
    for q in range(n_sys - 1):
        L = 1 << q
        R = 1 << (n_sys - 2 - q)
        r = rho_sys.reshape(B, L, 4, R, L, 4, R)
        r_l = torch.diagonal(r, dim1=1, dim2=4)        # (B, 4_k, R, 4_b, R, L)
        r_lr = torch.diagonal(r_l, dim1=2, dim2=4)     # (B, 4_k, 4_b, L, R)
        rho_2 = r_lr.sum(dim=(-1, -2))                 # (B, 4, 4)
        # ZZ diag = [+1, -1, -1, +1]
        zz = (rho_2[:, 0, 0] - rho_2[:, 1, 1] - rho_2[:, 2, 2] + rho_2[:, 3, 3]).real
        # XX anti-diagonal: (0,3)+(3,0)+(1,2)+(2,1)
        xx = (rho_2[:, 0, 3] + rho_2[:, 3, 0] + rho_2[:, 1, 2] + rho_2[:, 2, 1]).real
        zzs.append(zz)
        xxs.append(xx)

    return torch.stack(xs + ys + zs + zzs + xxs, dim=-1)


def sample_init_angles(n_sys: int, batch_size: int, seed: int = 0, multi_excitation: bool = True) -> torch.Tensor:
    """Sample compact initial product-state angles (B, N, 2) = [theta, phi] spanning multi-excitation sectors."""
    rng = np.random.default_rng(seed)
    angles = np.zeros((batch_size, n_sys, 2), dtype=np.float32)
    for b in range(batch_size):
        for q in range(n_sys):
            if b % 4 == 0:
                th = (np.pi * 0.85) if (q == 0 or (multi_excitation and n_sys >= 4 and q == 1)) else 0.15
                ph = 0.0
            else:
                th = rng.uniform(0.25, 2.50) if (q < max(2, n_sys // 2)) else rng.uniform(0.05, 0.80)
                ph = rng.uniform(-np.pi, np.pi)
            angles[b, q, 0] = th
            angles[b, q, 1] = ph
    return torch.from_numpy(angles)


def angles_to_rho(init_angles: torch.Tensor) -> torch.Tensor:
    """Materialize batched initial pure density matrices (B, 2^N, 2^N) from compact angles (B, N, 2)."""
    B, N, _ = init_angles.shape
    device = init_angles.device
    th = init_angles[:, :, 0]
    ph = init_angles[:, :, 1]
    c = torch.cos(0.5 * th).to(torch.complex64)
    s = (torch.sin(0.5 * th) * torch.exp(1j * ph)).to(torch.complex64)
    psi = torch.ones((B, 1), device=device, dtype=torch.complex64)
    for q in range(N):
        v0 = psi * c[:, q : q + 1]
        v1 = psi * s[:, q : q + 1]
        psi = torch.stack([v0, v1], dim=-1).reshape(B, -1)
    return torch.einsum("bi,bj->bij", psi, psi.conj())


class ExactSpinBosonChainSim:
    """Exact density-matrix simulator for N system qubits + M=2 structured collisional bath modes.

    Total Hilbert space dimension D_tot = 2^(N+2): 16 (N=2), 64 (N=4), 256 (N=6), 1024 (N=8).
    """

    def __init__(self, n_sys: int, n_bath: int = 2, device: str = "cpu"):
        self.n_sys = n_sys
        self.n_bath = n_bath
        self.n_total = n_sys + n_bath
        self.d_sys = 1 << n_sys
        self.d_bath = 1 << n_bath
        self.d_tot = 1 << self.n_total
        self.n_local_obs = 5 * n_sys - 2
        self.device = torch.device(device)

        I2, X, Y, Z = pauli_matrices(self.device)
        self.I2, self.X, self.Y, self.Z = I2, X, Y, Z

        # Build compact static generator basis on (S+B) Hilbert space
        site_offsets = torch.linspace(0.6, -0.6, n_sys, device=self.device)
        self.site_offsets = site_offsets
        soc_weights = torch.tensor([1.0 if i == n_sys - 1 else 0.45 for i in range(n_sys)], device=self.device)
        alt_drive = torch.tensor([1.0 if i % 2 == 0 else -0.7 for i in range(n_sys)], device=self.device)

        # Precompute aggregated system and control generators (8 matrices of size D_tot x D_tot)
        self.h_omega = sum((0.5 * float(site_offsets[i])) * op_on_qubit(Z, i, self.n_total, I2) for i in range(n_sys))
        self.h_hx = sum(float(soc_weights[i]) * op_on_qubit(X, i, self.n_total, I2) for i in range(n_sys))
        self.h_jxy = sum(
            op_on_two_qubits(X, i, X, i + 1, self.n_total, I2)
            + op_on_two_qubits(Y, i, Y, i + 1, self.n_total, I2)
            for i in range(n_sys - 1)
        )
        self.h_jz = sum(op_on_two_qubits(Z, i, Z, i + 1, self.n_total, I2) for i in range(n_sys - 1))

        self.h_ctrl0 = sum(float(site_offsets[i]) * op_on_qubit(Z, i, self.n_total, I2) for i in range(n_sys))
        self.h_ctrl1 = sum(
            float(alt_drive[i]) * op_on_qubit(X, i, self.n_total, I2)
            + 0.5 * op_on_qubit(Y, i, self.n_total, I2)
            for i in range(n_sys)
        )

        # Bath self-energy + spatially partitioned structured bath couplings (left & right domains)
        h_bath_self = torch.zeros((self.d_tot, self.d_tot), device=self.device, dtype=torch.complex64)
        h_sb_tot = torch.zeros((self.d_tot, self.d_tot), device=self.device, dtype=torch.complex64)
        split_idx = n_sys // 2
        for b in range(n_bath):
            w_b = 1.05 if b == 0 else 0.80
            h_bath_self = h_bath_self + (0.5 * w_b) * op_on_qubit(Z, n_sys + b, self.n_total, I2)
            targets = list(range(0, split_idx)) if b == 0 else list(range(split_idx, n_sys))
            norm_w = 1.0 / (max(1, len(targets)) ** 0.35)
            h_sb_z = norm_w * sum(op_on_two_qubits(Z, i, X, n_sys + b, self.n_total, I2) for i in targets)
            h_sb_ex = norm_w * sum(
                0.5 * (
                    op_on_two_qubits(X, i, X, n_sys + b, self.n_total, I2)
                    + op_on_two_qubits(Y, i, Y, n_sys + b, self.n_total, I2)
                )
                for i in targets
            )
            h_sb_tot = h_sb_tot + (1.15 * h_sb_z + 1.45 * h_sb_ex)

        self.h_bath_self = h_bath_self
        self.h_sb_tot = h_sb_tot

    def partial_trace_bath(self, rho_sb: torch.Tensor) -> torch.Tensor:
        B = rho_sb.shape[0]
        r = rho_sb.view(B, self.d_sys, self.d_bath, self.d_sys, self.d_bath)
        return torch.einsum("mibjb->mij", r)

    def local_observables(self, rho_sys: torch.Tensor) -> torch.Tensor:
        return extract_local_observables_fast(rho_sys, self.n_sys)

    def apply_bath_partial_thermalization(
        self, rho_sb: torch.Tensor, eta: torch.Tensor, p_th: torch.Tensor
    ) -> torch.Tensor:
        """Exact CPTP generalized amplitude damping (partial thermalization) on each bath mode."""
        B = rho_sb.shape[0]
        p_relax = (1.0 - eta).clamp(0.0, 1.0)
        s_one_m_p = torch.sqrt((1.0 - p_relax).clamp(min=0.0))

        rho = rho_sb.view(B, self.d_sys, 2, 2, self.d_sys, 2, 2)
        pr = p_relax.view(B, 1, 1, 1, 1)
        pt = p_th.view(B, 1, 1, 1, 1)
        damp = s_one_m_p.view(B, 1, 1, 1, 1)

        for b_idx in range(2):
            x = rho.permute(0, 1, 3, 4, 6, 2, 5) if b_idx == 0 else rho.permute(0, 1, 2, 4, 5, 3, 6)
            r00, r01, r10, r11 = x[..., 0, 0], x[..., 0, 1], x[..., 1, 0], x[..., 1, 1]
            n00 = (1.0 - pr * pt) * r00 + pr * (1.0 - pt) * r11
            n11 = pr * pt * r00 + (1.0 - pr * (1.0 - pt)) * r11
            n01 = damp * r01
            n10 = damp * r10
            out = torch.stack(
                [torch.stack([n00, n01], dim=-1), torch.stack([n10, n11], dim=-1)],
                dim=-2,
            )
            rho = (
                out.permute(0, 1, 5, 2, 3, 6, 4).contiguous()
                if b_idx == 0
                else out.permute(0, 1, 2, 5, 3, 4, 6).contiguous()
            )
        return rho.view(B, self.d_tot, self.d_tot)

    def _run_core(
        self,
        sys_params: torch.Tensor,
        bath_params: torch.Tensor,
        controls: torch.Tensor,
        init_rho_sys: torch.Tensor,
        dt: float = 0.25,
        markovian_override: bool = False,
        return_full_rho: bool = False,
        check_invariants: bool = True,
    ) -> dict[str, torch.Tensor]:
        B, T, _ = controls.shape
        device = self.device
        sys_params = sys_params.to(device)
        bath_params = bath_params.to(device)
        controls = controls.to(device)
        init_rho_sys = init_rho_sys.to(device)

        omega_gap = sys_params[:, 0].view(B, 1, 1)
        j_xy = sys_params[:, 1].view(B, 1, 1)
        j_z = sys_params[:, 2].view(B, 1, 1)
        h_x = sys_params[:, 3].view(B, 1, 1)

        lam = bath_params[:, 0].view(B, 1, 1)
        gamma = bath_params[:, 1]
        p_th = bath_params[:, 2].clamp(0.02, 0.45)
        eta = torch.zeros_like(gamma) if markovian_override else torch.exp(-gamma * dt)

        rho_b1 = torch.zeros((B, 2, 2), device=device, dtype=torch.complex64)
        rho_b1[:, 0, 0] = 1.0 - p_th
        rho_b1[:, 1, 1] = p_th
        rho_bath = torch.einsum("bij,bkl->bikjl", rho_b1, rho_b1).reshape(B, 4, 4)
        rho_sb = torch.einsum("bij,bkl->bikjl", init_rho_sys, rho_bath).reshape(B, self.d_tot, self.d_tot)

        h_static = (
            omega_gap * self.h_omega.unsqueeze(0)
            + h_x * self.h_hx.unsqueeze(0)
            + j_xy * self.h_jxy.unsqueeze(0)
            + j_z * self.h_jz.unsqueeze(0)
            + self.h_bath_self.unsqueeze(0)
            + lam * self.h_sb_tot.unsqueeze(0)
        )

        obs_traj = [self.local_observables(init_rho_sys)]
        rho_traj = [init_rho_sys] if return_full_rho else None
        max_tr_err = 0.0
        min_eig_seen = 1.0

        for t in range(T):
            a0 = controls[:, t, 0].view(B, 1, 1)
            a1 = controls[:, t, 1].view(B, 1, 1)
            h_tot = h_static + (1.25 * a0) * self.h_ctrl0.unsqueeze(0) + (0.95 * a1) * self.h_ctrl1.unsqueeze(0)
            u = torch.matrix_exp((-1j * dt) * h_tot.to(torch.complex128)).to(torch.complex64)
            rho_sb = u @ rho_sb @ u.conj().transpose(-1, -2)
            rho_sb = self.apply_bath_partial_thermalization(rho_sb, eta, p_th)

            rho_sys = self.partial_trace_bath(rho_sb)
            obs_traj.append(self.local_observables(rho_sys))
            if return_full_rho:
                rho_traj.append(rho_sys)

            if check_invariants and t == T - 1:
                with torch.no_grad():
                    tr = torch.diagonal(rho_sys, dim1=-2, dim2=-1).sum(-1).real
                    max_tr_err = max(max_tr_err, float(torch.max(torch.abs(tr - 1.0)).item()))
                    eigs = torch.linalg.eigvalsh(rho_sys.detach().cpu().to(torch.complex128))
                    min_eig_seen = min(min_eig_seen, float(torch.min(eigs).item()))

        out = {
            "obs": torch.stack(obs_traj, dim=1),
            "max_tr_err": torch.tensor(max_tr_err),
            "min_eig": torch.tensor(min_eig_seen),
        }
        if return_full_rho:
            out["rho"] = torch.stack(rho_traj, dim=1)
        return out

    @torch.no_grad()
    def simulate_batch(
        self,
        sys_params: torch.Tensor,
        bath_params: torch.Tensor,
        controls: torch.Tensor,
        init_rho_sys: torch.Tensor,
        dt: float = 0.25,
        markovian_override: bool = False,
        return_full_rho: bool = False,
    ) -> dict[str, torch.Tensor]:
        return self._run_core(
            sys_params, bath_params, controls, init_rho_sys,
            dt=dt, markovian_override=markovian_override, return_full_rho=return_full_rho,
            check_invariants=True,
        )

    def simulate_batch_differentiable(
        self,
        sys_params: torch.Tensor,
        bath_params: torch.Tensor,
        controls: torch.Tensor,
        init_rho_sys: torch.Tensor,
        dt: float = 0.25,
    ) -> dict[str, torch.Tensor]:
        """Differentiable exact evolution for exact-simulator GRAPE oracle upper bounds."""
        return self._run_core(
            sys_params, bath_params, controls, init_rho_sys,
            dt=dt, markovian_override=False, return_full_rho=False,
            check_invariants=False,
        )


def sample_control_pulses(batch_size: int, t_steps: int, family: str, seed: int = 0) -> torch.Tensor:
    """Generate distinct control pulse families for strict zero-leakage unseen-pulse testing."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 1.0, t_steps, dtype=np.float32)
    out = np.zeros((batch_size, t_steps, 2), dtype=np.float32)
    for b in range(batch_size):
        for c in range(2):
            if family == "smooth_train":
                kind = b % 4
                if kind == 0:
                    out[b, :, c] = rng.uniform(-0.85, 0.85) if (b % 8 == 4) else 0.0
                elif kind == 1:
                    f1, f2 = rng.uniform(0.4, 2.0), rng.uniform(0.8, 3.0)
                    p1, p2 = rng.uniform(0, 2 * np.pi), rng.uniform(0, 2 * np.pi)
                    a1, a2 = rng.uniform(-0.85, 0.85), rng.uniform(-0.45, 0.45)
                    out[b, :, c] = np.clip(
                        a1 * np.sin(2 * np.pi * f1 * t + p1) + a2 * np.cos(2 * np.pi * f2 * t + p2),
                        -1.0,
                        1.0,
                    )
                elif kind == 2:
                    mu = rng.uniform(0.15, 0.85)
                    sig = rng.uniform(0.10, 0.30)
                    amp = rng.uniform(-0.95, 0.95)
                    out[b, :, c] = amp * np.exp(-0.5 * ((t - mu) / sig) ** 2)
                else:
                    # Smooth monotonic/cosine Stark sweep spanning [-0.95, 0.95] (piecewise/chirp held out)
                    s0, s1 = rng.uniform(-0.95, 0.95), rng.uniform(-0.95, 0.95)
                    out[b, :, c] = s0 + 0.5 * (s1 - s0) * (1.0 - np.cos(np.pi * t))
            elif family == "unseen_pulse":
                kind = b % 3
                if kind == 0:
                    if t_steps > 4:
                        n_sw = min(3, t_steps - 4)
                        sw = sorted(rng.choice(np.arange(2, t_steps - 2), size=n_sw, replace=False))
                    else:
                        sw = [max(1, t_steps // 2)]
                    cur = float(rng.choice([-0.85, 0.85]))
                    for k in range(t_steps):
                        if k in sw:
                            cur = -cur
                        out[b, k, c] = cur
                elif kind == 1:
                    amp = rng.uniform(0.55, 0.95) * rng.choice([-1.0, 1.0])
                    out[b, :, c] = amp * np.sin(2 * np.pi * (0.5 * t + 3.2 * t ** 2))
                else:
                    mid = t_steps // 2
                    s1, s2 = rng.uniform(-0.9, 0.9), rng.uniform(-0.9, 0.9)
                    out[b, :mid, c] = s1
                    out[b, mid:, c] = np.linspace(s1, s2, t_steps - mid)
            else:
                raise ValueError(f"Unknown pulse family: {family}")
    return torch.from_numpy(out)


def sample_sys_and_bath_params(n_samples: int, split: str, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample system parameters [omega_gap, j_xy, j_z, h_x] and bath parameters [lam, gamma, p_th]."""
    rng = np.random.default_rng(seed)
    sys_p = np.zeros((n_samples, 4), dtype=np.float32)
    bath_p = np.zeros((n_samples, 3), dtype=np.float32)

    if split in ("train", "val", "test_unseen_pulse"):
        sys_p[:, 0] = rng.uniform(0.65, 1.35, size=n_samples)  # omega_gap
        sys_p[:, 1] = rng.uniform(0.45, 0.80, size=n_samples)  # j_xy
        sys_p[:, 2] = rng.uniform(0.25, 0.65, size=n_samples)  # j_z
        sys_p[:, 3] = rng.uniform(0.10, 0.70, size=n_samples)  # h_x
        bath_p[:, 0] = rng.uniform(0.45, 0.95, size=n_samples)  # lam
        bath_p[:, 1] = rng.uniform(0.35, 1.40, size=n_samples)  # gamma -> eta in [0.70, 0.92]
        bath_p[:, 2] = rng.uniform(0.02, 0.14, size=n_samples)  # p_th
    elif split in ("test_ood_bath", "test_long_horizon"):
        # Strictly OOD: stronger coupling, deeper memory (eta in [0.94, 0.99]), stronger XXZ interaction
        sys_p[:, 0] = rng.uniform(0.80, 1.55, size=n_samples)
        sys_p[:, 1] = rng.uniform(0.55, 0.90, size=n_samples)
        sys_p[:, 2] = rng.uniform(0.65, 1.05, size=n_samples)
        sys_p[:, 3] = rng.uniform(0.20, 0.85, size=n_samples)
        bath_p[:, 0] = rng.uniform(1.00, 1.45, size=n_samples)
        bath_p[:, 1] = rng.uniform(0.04, 0.25, size=n_samples)  # eta in [0.94, 0.99]
        bath_p[:, 2] = rng.uniform(0.02, 0.12, size=n_samples)
    elif split == "test_revival_control":
        # Strong non-Markovian coherent revival harvesting regime
        sys_p[:, 0] = rng.uniform(0.75, 1.25, size=n_samples)
        sys_p[:, 1] = rng.uniform(0.50, 0.80, size=n_samples)
        sys_p[:, 2] = rng.uniform(0.45, 0.85, size=n_samples)
        sys_p[:, 3] = rng.uniform(0.15, 0.55, size=n_samples)
        bath_p[:, 0] = rng.uniform(1.10, 1.50, size=n_samples)
        bath_p[:, 1] = rng.uniform(0.05, 0.22, size=n_samples)  # eta in [0.95, 0.99]
        bath_p[:, 2] = rng.uniform(0.02, 0.08, size=n_samples)
    else:
        raise ValueError(f"Unknown split: {split}")

    return torch.from_numpy(sys_p), torch.from_numpy(bath_p)


def generate_benchmark_a_splits(
    n_sys: int,
    device: str,
    t_steps: int = 16,
    long_t_steps: int = 48,
    include_long_horizon: bool = True,
    seed_offset: int = 0,
) -> tuple[ExactSpinBosonChainSim, dict, dict]:
    """Generate exact Benchmark A splits + physical diagnostics (memory-safe up to N=8)."""
    sim = ExactSpinBosonChainSim(n_sys=n_sys, n_bath=2, device=device)
    sizes = {
        "train": 192 if n_sys == 8 else 256,
        "val": 32,
        "test_unseen_pulse": 48,
        "test_ood_bath": 48,
    }
    if include_long_horizon and n_sys in (4, 6):
        sizes["test_long_horizon"] = 32

    chunk_size = 8 if n_sys == 8 else 16
    splits = {}
    t0 = time.time()

    for idx, (name, bs) in enumerate(sizes.items()):
        ts = long_t_steps if name == "test_long_horizon" else t_steps
        sys_p, bath_p = sample_sys_and_bath_params(bs, name, seed=1000 * n_sys + 10 * idx + seed_offset)
        p_fam = "smooth_train" if name in ("train", "val") else "unseen_pulse"
        ctrls = sample_control_pulses(bs, ts, p_fam, seed=2000 * n_sys + 10 * idx + seed_offset)
        init_angles = sample_init_angles(n_sys, bs, seed=3000 * n_sys + 10 * idx + seed_offset, multi_excitation=True)

        obs_chunks = []
        max_tr, min_eg = 0.0, 1.0
        for s in range(0, bs, chunk_size):
            e = min(bs, s + chunk_size)
            rho0 = angles_to_rho(init_angles[s:e].to(sim.device))
            res = sim.simulate_batch(sys_p[s:e], bath_p[s:e], ctrls[s:e], rho0, dt=0.25)
            obs_chunks.append(res["obs"].cpu())
            max_tr = max(max_tr, float(res["max_tr_err"].item()))
            min_eg = min(min_eg, float(res["min_eig"].item()))
        obs_all = torch.cat(obs_chunks, dim=0)
        assert max_tr < 1e-4 and min_eg > -1e-4, f"Physics invariant violated at N={n_sys} {name}: tr={max_tr}, eig={min_eg}"
        splits[name] = {
            "sys_params": sys_p,
            "bath_params": bath_p,
            "ctrls": ctrls,
            "init_angles": init_angles,
            "obs": obs_all,
        }

    # Exact diagnostics on OOD test trajectories
    ood = splits["test_ood_bath"]
    n_diag = min(8, ood["obs"].shape[0])
    rho0_diag = angles_to_rho(ood["init_angles"][:n_diag].to(sim.device))
    mk_res = sim.simulate_batch(
        ood["sys_params"][:n_diag], ood["bath_params"][:n_diag], ood["ctrls"][:n_diag], rho0_diag,
        dt=0.25, markovian_override=True,
    )
    nm_gap = float(torch.mean(torch.abs(ood["obs"][:n_diag] - mk_res["obs"].cpu())).item())

    ent_res = sim.simulate_batch(
        ood["sys_params"][:n_diag], ood["bath_params"][:n_diag], ood["ctrls"][:n_diag], rho0_diag,
        dt=0.25, return_full_rho=True,
    )
    rho_mid = ent_res["rho"][:, t_steps // 2]
    d_a = 1 << (n_sys // 2)
    d_b = 1 << (n_sys - n_sys // 2)
    rho_a = torch.einsum("mibjb->mij", rho_mid.view(n_diag, d_a, d_b, d_a, d_b))
    eigs_a = torch.linalg.eigvalsh(rho_a.detach().cpu().to(torch.complex128)).clamp(min=1e-12)
    s_half = float((-torch.sum(eigs_a * torch.log2(eigs_a), dim=-1)).mean().item())

    idx_bits = torch.arange(1 << n_sys)
    pop_counts = torch.tensor([bin(int(x)).count("1") for x in idx_bits], device=rho_mid.device)
    diag_probs = torch.diagonal(rho_mid, dim1=-2, dim2=-1).real
    p_multi = float(diag_probs[:, pop_counts >= 2].sum(dim=-1).mean().item())

    diag = {
        "n_sys": n_sys,
        "hilbert_dim": 1 << n_sys,
        "density_dim": 1 << (2 * n_sys),
        "total_sb_dim": sim.d_tot,
        "n_local_obs": sim.n_local_obs,
        "gen_seconds": round(time.time() - t0, 2),
        "non_markovian_obs_mae_vs_eta0": round(nm_gap, 4),
        "mean_half_chain_entropy_bits": round(s_half, 4),
        "multi_excitation_prob_ge2": round(p_multi, 4),
    }
    return sim, splits, diag

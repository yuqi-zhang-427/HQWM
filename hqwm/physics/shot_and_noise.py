"""Exact 3-basis finite-shot Pauli measurement sampler and calibrated Heron r2 noise channels.

Implements:
1. Exact multinomial bitstring sampling in the three global Pauli bases (X^N, Y^N, Z^N) from
   any N-qubit density matrix, simultaneously estimating all 5N-2 local expectations
   (single-qubit X, Y, Z and nearest-neighbor ZZ, XX) from 3 * shots_per_basis total shots.
2. Calibrated superconducting Heron r2 depolarizing + readout confusion channels, plus
   Readout Error Mitigation (REM) and Zero-Noise Extrapolation (ZNE) baselines.
"""
from __future__ import annotations

import numpy as np
import torch


def _apply_1q_all(rho: torch.Tensor, gate_2x2: torch.Tensor, n_sys: int) -> torch.Tensor:
    """Apply identical 2x2 unitary to every qubit of rho (B, 2^N, 2^N)."""
    B, D, _ = rho.shape
    r = rho
    for q in range(n_sys):
        t = r.reshape(B, 1 << q, 2, -1)
        r = torch.einsum("ij,bljr->blir", gate_2x2, t).reshape(B, D, D)
    r = r.transpose(1, 2).conj()
    for q in range(n_sys):
        t = r.reshape(B, 1 << q, 2, -1)
        r = torch.einsum("ij,bljr->blir", gate_2x2, t).reshape(B, D, D)
    return r.conj().transpose(1, 2)


def _bitstring_parities(n_sys: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute single-qubit (+1/-1) eigenvalues (N, 2^N) and nearest-neighbor ZZ/XX parities (N-1, 2^N)."""
    d = 1 << n_sys
    idx = torch.arange(d, device=device)
    s1 = []
    for q in range(n_sys):
        shift = n_sys - 1 - q
        bits = (idx >> shift) & 1
        s1.append(1.0 - 2.0 * bits.float())
    s1_mat = torch.stack(s1, dim=0)  # (N, d)
    s2_mat = torch.stack([s1_mat[q] * s1_mat[q + 1] for q in range(n_sys - 1)], dim=0)  # (N-1, d)
    return s1_mat, s2_mat


def _apply_local_readout_noise_probs(probs: torch.Tensor, p_ro: float, n_sys: int) -> torch.Tensor:
    """Apply symmetric/slightly asymmetric per-qubit readout confusion matrix to outcome probabilities (B, 2^N)."""
    if p_ro <= 0.0:
        return probs
    p01 = 0.85 * p_ro   # P(meas 1 | true 0)
    p10 = 1.15 * p_ro   # P(meas 0 | true 1) (T1 relaxation asymmetry on superconducting qubits)
    M = torch.tensor([[1.0 - p01, p10], [p01, 1.0 - p10]], device=probs.device, dtype=probs.dtype)
    B, D = probs.shape
    p = probs
    for q in range(n_sys):
        t = p.reshape(B, 1 << q, 2, -1)
        p = torch.einsum("ij,bljr->blir", M, t).reshape(B, D)
    return p.clamp(min=0.0)


def _apply_local_rem_probs(probs_noisy: torch.Tensor, p_ro: float, n_sys: int) -> torch.Tensor:
    """Invert local readout confusion matrix (exact 1-qubit M3/REM baseline) on empirical probabilities."""
    if p_ro <= 0.0:
        return probs_noisy
    p01 = 0.85 * p_ro
    p10 = 1.15 * p_ro
    M = torch.tensor([[1.0 - p01, p10], [p01, 1.0 - p10]], device=probs_noisy.device, dtype=probs_noisy.dtype)
    Minv = torch.linalg.inv(M)
    B, D = probs_noisy.shape
    p = probs_noisy
    for q in range(n_sys):
        t = p.reshape(B, 1 << q, 2, -1)
        p = torch.einsum("ij,bljr->blir", Minv, t).reshape(B, D)
    return p


@torch.no_grad()
def sample_3basis_observables_from_rho(
    rho_sys: torch.Tensor,
    n_sys: int,
    shots_per_basis: int | None = 4096,
    p_ro: float = 0.0,
    apply_rem: bool = False,
    seed: int = 0,
) -> torch.Tensor:
    """Estimate all 5N-2 local observables from 3 global Pauli basis measurements (X^N, Y^N, Z^N).

    If `shots_per_basis is None`, returns exact expectations (with optional readout bias / REM).
    Otherwise draws multinomial bitstring counts in each of the 3 bases so within-basis estimator
    covariances match real superconducting hardware measurements.
    """
    device = rho_sys.device
    B = rho_sys.shape[0]
    inv_s2 = 1.0 / float(np.sqrt(2.0))
    H_gate = torch.tensor([[inv_s2, inv_s2], [inv_s2, -inv_s2]], device=device, dtype=torch.complex64)
    # Basis rotation to map Y eigenstates to computational Z basis: H @ S^dag
    Sdag = torch.tensor([[1.0, 0.0], [0.0, -1j]], device=device, dtype=torch.complex64)
    HSdag = H_gate @ Sdag

    p_z = torch.diagonal(rho_sys, dim1=-2, dim2=-1).real.clamp(min=0.0)
    p_z = p_z / p_z.sum(dim=-1, keepdim=True).clamp(min=1e-12)

    rho_x = _apply_1q_all(rho_sys, H_gate, n_sys)
    p_x = torch.diagonal(rho_x, dim1=-2, dim2=-1).real.clamp(min=0.0)
    p_x = p_x / p_x.sum(dim=-1, keepdim=True).clamp(min=1e-12)

    rho_y = _apply_1q_all(rho_sys, HSdag, n_sys)
    p_y = torch.diagonal(rho_y, dim1=-2, dim2=-1).real.clamp(min=0.0)
    p_y = p_y / p_y.sum(dim=-1, keepdim=True).clamp(min=1e-12)

    p_x = _apply_local_readout_noise_probs(p_x, p_ro, n_sys)
    p_y = _apply_local_readout_noise_probs(p_y, p_ro, n_sys)
    p_z = _apply_local_readout_noise_probs(p_z, p_ro, n_sys)

    if shots_per_basis is not None:
        rng = np.random.default_rng(seed)

        def sample_probs(p_t: torch.Tensor) -> torch.Tensor:
            p_np = p_t.detach().cpu().numpy().astype(np.float64)
            p_np = np.clip(p_np, 0.0, 1.0)
            p_np = p_np / np.maximum(p_np.sum(axis=-1, keepdims=True), 1e-12)
            out = np.zeros_like(p_np, dtype=np.float32)
            for b in range(B):
                out[b] = rng.multinomial(shots_per_basis, p_np[b]) / float(shots_per_basis)
            return torch.from_numpy(out).to(device)

        p_x = sample_probs(p_x)
        p_y = sample_probs(p_y)
        p_z = sample_probs(p_z)

    if apply_rem and p_ro > 0.0:
        p_x = _apply_local_rem_probs(p_x, p_ro, n_sys)
        p_y = _apply_local_rem_probs(p_y, p_ro, n_sys)
        p_z = _apply_local_rem_probs(p_z, p_ro, n_sys)

    s1, s2 = _bitstring_parities(n_sys, device)
    exp_x = p_x @ s1.T     # (B, N)
    exp_y = p_y @ s1.T     # (B, N)
    exp_z = p_z @ s1.T     # (B, N)
    exp_zz = p_z @ s2.T    # (B, N-1)
    exp_xx = p_x @ s2.T    # (B, N-1)
    return torch.cat([exp_x, exp_y, exp_z, exp_zz, exp_xx], dim=-1).clamp(-1.0, 1.0)


def apply_2q_depolarizing_channel(rho: torch.Tensor, q1: int, n_sys: int, p_2q: float) -> torch.Tensor:
    """Apply exact 2-qubit depolarizing channel on adjacent qubits (q1, q1+1):
       E(rho) = (1 - p) rho + (p / 4) (Tr_{q1,q2}(rho) kron I_4)
    via zero-copy tensor views (strictly CPTP).
    """
    if p_2q <= 0.0:
        return rho
    B, D, _ = rho.shape
    L = 1 << q1
    R = 1 << (n_sys - 2 - q1)
    r = rho.reshape(B, L, 4, R, L, 4, R)
    # Trace over the 2-qubit block (dim=2 and dim=5)
    tr_block = torch.diagonal(r, dim1=2, dim2=5).sum(dim=-1)  # (B, L, R, L, R)
    eye4 = torch.eye(4, device=rho.device, dtype=rho.dtype).view(1, 1, 4, 1, 1, 4, 1)
    dep = (0.25 * tr_block.unsqueeze(2).unsqueeze(5)) * eye4
    out = (1.0 - p_2q) * r + p_2q * dep
    return out.reshape(B, D, D)


def apply_1q_idle_thermal_noise(
    rho: torch.Tensor, n_sys: int, p_1q_dep: float, p_t1: float, p_t2: float
) -> torch.Tensor:
    """Apply calibrated 1-qubit depolarizing + T1 amplitude damping + T2 dephasing per step."""
    if p_1q_dep <= 0.0 and p_t1 <= 0.0 and p_t2 <= 0.0:
        return rho
    B, D, _ = rho.shape
    M = 1 << (n_sys - 1)
    # Combined CPTP 1-qubit damping rates
    p_down = min(0.90, p_t1 + 0.5 * p_1q_dep)
    p_up = min(0.90 - p_down, 0.5 * p_1q_dep)
    coh_keep = float(np.sqrt(max(1e-6, (1.0 - p_down) * (1.0 - p_up)))) * (1.0 - min(0.9, p_t2 + 0.5 * p_1q_dep))

    r = rho
    for q in range(n_sys):
        L = 1 << q
        R = 1 << (n_sys - 1 - q)
        x = r.reshape(B, L, 2, M, 2, R)
        r00 = x[:, :, 0, :, 0, :]
        r01 = x[:, :, 0, :, 1, :]
        r10 = x[:, :, 1, :, 0, :]
        r11 = x[:, :, 1, :, 1, :]
        n00 = (1.0 - p_up) * r00 + p_down * r11
        n11 = p_up * r00 + (1.0 - p_down) * r11
        n01 = coh_keep * r01
        n10 = coh_keep * r10
        row0 = torch.stack([n00, n01], dim=3)
        row1 = torch.stack([n10, n11], dim=3)
        r = torch.stack([row0, row1], dim=2).reshape(B, D, D)
    return r

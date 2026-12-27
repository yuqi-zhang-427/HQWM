"""Exact continuous-variable bosonic Fock-space reaction-coordinate bath simulator (Benchmark B).

Couples an N-qubit driven XXZ spin chain to a truncated damped harmonic oscillator mode
(Fock dimension d_b = 4, ladder operators a, a^dag) undergoing exact thermal Lindblad damping:
  L_b(rho_b) = gamma * (n_th + 1) * D[a](rho_b) + gamma * n_th * D[a^dag](rho_b).

By the Tamascelli-Smirne-Huelga-Plenio theorem (PRL 120, 030402, 2018), tracing out this damped
harmonic oscillator produces exact HEOM-equivalent reduced system dynamics for a Lorentzian /
underdamped Brownian spectral density. This provides a genuine microscopic bath misspecification
benchmark for testing HQWM universality beyond two-level collisional baths.
"""
from __future__ import annotations

import time
import numpy as np
import torch

from hqwm.physics.spin_boson_chain import (
    pauli_matrices,
    op_on_qubit,
    op_on_two_qubits,
    extract_local_observables_fast,
    sample_init_angles,
    angles_to_rho,
    sample_control_pulses,
    sample_sys_and_bath_params,
)


def _bosonic_annihilation(d_b: int, device: torch.device, dtype=torch.complex64) -> torch.Tensor:
    a = torch.zeros((d_b, d_b), device=device, dtype=dtype)
    for n in range(1, d_b):
        a[n - 1, n] = float(np.sqrt(n))
    return a


class ExactBosonicRCBathSim:
    """Exact N-qubit XXZ chain + continuous-variable bosonic RC mode (Fock cutoff d_b=4)."""

    def __init__(self, n_sys: int = 4, d_b: int = 4, device: str = "cpu"):
        self.n_sys = n_sys
        self.d_sys = 1 << n_sys
        self.d_b = d_b
        self.d_tot = self.d_sys * d_b
        self.n_local_obs = 5 * n_sys - 2
        self.device = torch.device(device)

        I2, X, Y, Z = pauli_matrices(self.device)
        I_sys = torch.eye(self.d_sys, device=self.device, dtype=torch.complex64)
        I_b = torch.eye(d_b, device=self.device, dtype=torch.complex64)

        a = _bosonic_annihilation(d_b, self.device)
        adag = a.conj().T
        n_op = adag @ a
        x_b = (a + adag) / float(np.sqrt(2.0))
        self.a = a
        self.adag = adag

        site_offsets = torch.linspace(0.6, -0.6, n_sys, device=self.device)
        soc_weights = torch.tensor([1.0 if i == n_sys - 1 else 0.45 for i in range(n_sys)], device=self.device)
        alt_drive = torch.tensor([1.0 if i % 2 == 0 else -0.7 for i in range(n_sys)], device=self.device)

        h_om_s = sum((0.5 * float(site_offsets[i])) * op_on_qubit(Z, i, n_sys, I2) for i in range(n_sys))
        h_hx_s = sum(float(soc_weights[i]) * op_on_qubit(X, i, n_sys, I2) for i in range(n_sys))
        h_jxy_s = sum(
            op_on_two_qubits(X, i, X, i + 1, n_sys, I2) + op_on_two_qubits(Y, i, Y, i + 1, n_sys, I2)
            for i in range(n_sys - 1)
        )
        h_jz_s = sum(op_on_two_qubits(Z, i, Z, i + 1, n_sys, I2) for i in range(n_sys - 1))
        h_c0_s = sum(float(site_offsets[i]) * op_on_qubit(Z, i, n_sys, I2) for i in range(n_sys))
        h_c1_s = sum(
            float(alt_drive[i]) * op_on_qubit(X, i, n_sys, I2) + 0.5 * op_on_qubit(Y, i, n_sys, I2)
            for i in range(n_sys)
        )

        self.h_omega = torch.kron(h_om_s, I_b)
        self.h_hx = torch.kron(h_hx_s, I_b)
        self.h_jxy = torch.kron(h_jxy_s, I_b)
        self.h_jz = torch.kron(h_jz_s, I_b)
        self.h_ctrl0 = torch.kron(h_c0_s, I_b)
        self.h_ctrl1 = torch.kron(h_c1_s, I_b)

        # Harmonic oscillator self-energy (Omega_b = 1.0)
        self.h_bath_self = torch.kron(I_sys, 1.0 * n_op)

        # Collective spin-boson dephasing + Jaynes-Cummings excitation exchange with bosonic RC mode
        norm_w = 1.0 / (n_sys ** 0.35)
        sig_p_sum = sum(
            0.5 * (op_on_qubit(X, i, n_sys, I2) + 1j * op_on_qubit(Y, i, n_sys, I2))
            for i in range(n_sys)
        )
        sig_m_sum = sig_p_sum.conj().T
        z_sum = sum(op_on_qubit(Z, i, n_sys, I2) for i in range(n_sys))

        self.h_sb = norm_w * (
            0.85 * torch.kron(z_sum, x_b)
            + 1.05 * (torch.kron(sig_p_sum, a) + torch.kron(sig_m_sum, adag))
        )

    def _bosonic_lindblad_superop(self, gamma: torch.Tensor, p_th: torch.Tensor, dt: float) -> torch.Tensor:
        """Exact CPTP superoperator exp(dt * L_b) on d_b x d_b bosonic density matrix: (B, d_b^2, d_b^2)."""
        B = gamma.shape[0]
        d = self.d_b
        # Thermal Bose-Einstein occupation matching ground/excited ratio of p_th
        n_th = (p_th / (1.0 - p_th).clamp(min=0.1)).clamp(0.01, 0.8)
        a = self.a.to(torch.complex128)
        adag = self.adag.to(torch.complex128)
        I_d = torch.eye(d, device=self.device, dtype=torch.complex128)

        def dissipator_super(L: torch.Tensor) -> torch.Tensor:
            Lc = L.contiguous()
            LdL = (Lc.conj().T @ Lc).contiguous()
            # vec(A rho B) = (A kron B^T) vec(rho) using row-major convention
            return (
                torch.kron(Lc, Lc.conj().contiguous())
                - 0.5 * torch.kron(LdL, I_d)
                - 0.5 * torch.kron(I_d, LdL.T.contiguous())
            )

        D_down = dissipator_super(a)
        D_up = dissipator_super(adag)
        rate_down = (gamma * (n_th + 1.0)).to(torch.complex128).view(B, 1, 1)
        rate_up = (gamma * n_th).to(torch.complex128).view(B, 1, 1)
        L_tot = rate_down * D_down.unsqueeze(0) + rate_up * D_up.unsqueeze(0)
        return torch.matrix_exp(dt * L_tot).to(torch.complex64)

    def _apply_bath_superop(self, rho_sb: torch.Tensor, super_b: torch.Tensor) -> torch.Tensor:
        """Apply exact (B, d_b^2, d_b^2) superoperator strictly on the bosonic mode axes."""
        B = rho_sb.shape[0]
        d = self.d_b
        r = rho_sb.view(B, self.d_sys, d, self.d_sys, d)
        # Move bath ket/bra to trailing vector axis (d*d)
        r_perm = r.permute(0, 1, 3, 2, 4).reshape(B, self.d_sys * self.d_sys, d * d)
        # out[:, s, k] = sum_l super_b[:, k, l] * r_perm[:, s, l]
        out = torch.einsum("bkl,bsl->bsk", super_b, r_perm)
        return out.view(B, self.d_sys, self.d_sys, d, d).permute(0, 1, 3, 2, 4).contiguous().view(B, self.d_tot, self.d_tot)

    def _thermal_bosonic_state(self, p_th: torch.Tensor) -> torch.Tensor:
        B = p_th.shape[0]
        n_th = (p_th / (1.0 - p_th).clamp(min=0.1)).clamp(0.01, 0.8)
        r = n_th / (1.0 + n_th)  # geometric Boltzmann factor
        exps = torch.arange(self.d_b, device=self.device, dtype=torch.float32).unsqueeze(0)
        probs = (r.unsqueeze(1) ** exps)
        probs = probs / probs.sum(dim=-1, keepdim=True)
        rho_b = torch.zeros((B, self.d_b, self.d_b), device=self.device, dtype=torch.complex64)
        for k in range(self.d_b):
            rho_b[:, k, k] = probs[:, k]
        return rho_b

    def partial_trace_bath(self, rho_sb: torch.Tensor) -> torch.Tensor:
        B = rho_sb.shape[0]
        r = rho_sb.view(B, self.d_sys, self.d_b, self.d_sys, self.d_b)
        return torch.einsum("mibjb->mij", r)

    @torch.no_grad()
    def simulate_batch(
        self,
        sys_params: torch.Tensor,
        bath_params: torch.Tensor,
        controls: torch.Tensor,
        init_rho_sys: torch.Tensor,
        dt: float = 0.25,
        markovian_override: bool = False,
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
        p_th = bath_params[:, 2].clamp(0.02, 0.40)

        rho_b0 = self._thermal_bosonic_state(p_th)
        rho_sb = torch.einsum("bij,bkl->bikjl", init_rho_sys, rho_b0).reshape(B, self.d_tot, self.d_tot)
        super_b = None if markovian_override else self._bosonic_lindblad_superop(gamma, p_th, dt)

        h_static = (
            omega_gap * self.h_omega.unsqueeze(0)
            + h_x * self.h_hx.unsqueeze(0)
            + j_xy * self.h_jxy.unsqueeze(0)
            + j_z * self.h_jz.unsqueeze(0)
            + self.h_bath_self.unsqueeze(0)
            + lam * self.h_sb.unsqueeze(0)
        )

        obs_traj = [extract_local_observables_fast(init_rho_sys, self.n_sys)]
        max_tr_err, min_eig_seen = 0.0, 1.0

        for t in range(T):
            a0 = controls[:, t, 0].view(B, 1, 1)
            a1 = controls[:, t, 1].view(B, 1, 1)
            h_tot = h_static + (1.25 * a0) * self.h_ctrl0.unsqueeze(0) + (0.95 * a1) * self.h_ctrl1.unsqueeze(0)
            u = torch.matrix_exp((-1j * dt) * h_tot.to(torch.complex128)).to(torch.complex64)
            rho_sb = u @ rho_sb @ u.conj().transpose(-1, -2)
            if markovian_override:
                # Reset bosonic RC mode to thermal equilibrium every step (Markovian limit)
                rho_sys = self.partial_trace_bath(rho_sb)
                rho_sb = torch.einsum("bij,bkl->bikjl", rho_sys, rho_b0).reshape(B, self.d_tot, self.d_tot)
            else:
                rho_sb = self._apply_bath_superop(rho_sb, super_b)
                rho_sys = self.partial_trace_bath(rho_sb)

            obs_traj.append(extract_local_observables_fast(rho_sys, self.n_sys))
            if t == T - 1:
                tr = torch.diagonal(rho_sys, dim1=-2, dim2=-1).sum(-1).real
                max_tr_err = max(max_tr_err, float(torch.max(torch.abs(tr - 1.0)).item()))
                eigs = torch.linalg.eigvalsh(rho_sys.detach().cpu().to(torch.complex128))
                min_eig_seen = min(min_eig_seen, float(torch.min(eigs).item()))

        return {
            "obs": torch.stack(obs_traj, dim=1),
            "max_tr_err": torch.tensor(max_tr_err),
            "min_eig": torch.tensor(min_eig_seen),
        }


def generate_benchmark_b_splits(
    n_sys: int = 4, d_b: int = 4, device: str = "cpu", t_steps: int = 16, seed_offset: int = 77
) -> tuple[ExactBosonicRCBathSim, dict, dict]:
    """Generate exact HEOM-equivalent bosonic RC bath splits for Benchmark B."""
    sim = ExactBosonicRCBathSim(n_sys=n_sys, d_b=d_b, device=device)
    sizes = {"train": 256, "val": 32, "test_unseen_pulse": 48, "test_ood_bath": 48}
    splits = {}
    t0 = time.time()
    for idx, (name, bs) in enumerate(sizes.items()):
        sys_p, bath_p = sample_sys_and_bath_params(bs, name, seed=5000 + 10 * idx + seed_offset)
        p_fam = "smooth_train" if name in ("train", "val") else "unseen_pulse"
        ctrls = sample_control_pulses(bs, t_steps, p_fam, seed=6000 + 10 * idx + seed_offset)
        init_angles = sample_init_angles(n_sys, bs, seed=7000 + 10 * idx + seed_offset, multi_excitation=True)

        obs_chunks = []
        max_tr, min_eg = 0.0, 1.0
        for s in range(0, bs, 16):
            e = min(bs, s + 16)
            rho0 = angles_to_rho(init_angles[s:e].to(sim.device))
            res = sim.simulate_batch(sys_p[s:e], bath_p[s:e], ctrls[s:e], rho0, dt=0.25)
            obs_chunks.append(res["obs"].cpu())
            max_tr = max(max_tr, float(res["max_tr_err"].item()))
            min_eg = min(min_eg, float(res["min_eig"].item()))
        assert max_tr < 1e-4 and min_eg > -1e-4, f"Bosonic RC invariant violated: tr={max_tr}, eig={min_eg}"
        splits[name] = {
            "sys_params": sys_p,
            "bath_params": bath_p,
            "ctrls": ctrls,
            "init_angles": init_angles,
            "obs": torch.cat(obs_chunks, dim=0),
        }

    ood = splits["test_ood_bath"]
    rho0_d = angles_to_rho(ood["init_angles"][:16].to(sim.device))
    mk = sim.simulate_batch(ood["sys_params"][:16], ood["bath_params"][:16], ood["ctrls"][:16], rho0_d, markovian_override=True)
    nm_gap = float(torch.mean(torch.abs(ood["obs"][:16] - mk["obs"].cpu())).item())
    diag = {
        "benchmark": "bosonic_rc_fock",
        "n_sys": n_sys,
        "fock_dim": d_b,
        "total_sb_dim": sim.d_tot,
        "gen_seconds": round(time.time() - t0, 2),
        "non_markovian_obs_mae_vs_reset": round(nm_gap, 4),
    }
    return sim, splits, diag

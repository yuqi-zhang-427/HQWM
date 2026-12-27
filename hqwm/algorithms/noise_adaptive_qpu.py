"""Bidirectional WM -> QC hardware-noise adaptation algorithm.

Given noisy 3-basis observations measured from a noisy superconducting quantum processor
(simulated Heron r2 noise in Exp 4A or live 156-qubit Heron r2 hardware in Exp 4B), the classical
bath world model assimilates effective hardware decoherence and readout bias, then dynamically
reduces nominal Stinespring damping rates (`hw_damp_comp = [relax_comp, deph_comp]`) and
corrects readout scaling so intrinsic hardware dissipation acts as part of the target open channel
at zero additional circuit depth.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from hqwm.models.hqwm import HQWM
from hqwm.physics.spin_boson_chain import angles_to_rho
from hqwm.physics.shot_and_noise import sample_3basis_observables_from_rho


@torch.no_grad()
def rollout_noisy_hw_hqwm(
    model: HQWM,
    init_angles: torch.Tensor,
    sys_params: torch.Tensor,
    bath_params: torch.Tensor,
    controls: torch.Tensor,
    hw_noise_cfg: dict,
    shots_per_basis: int | None = 4096,
    apply_rem: bool = False,
    hw_damp_comp: torch.Tensor | None = None,
    dt: float = 0.25,
    seed: int = 0,
) -> torch.Tensor:
    """Execute noisy quantum core + 3-basis finite-shot measurement (with optional REM & WM->QC compensation)."""
    init_rho = angles_to_rho(init_angles)
    out = model(
        init_rho, sys_params, bath_params, controls,
        dt=dt, return_rhos=True, hw_noise_cfg=hw_noise_cfg, hw_damp_comp=hw_damp_comp,
    )
    rhos = out["rhos"]  # (B, T+1, D, D)
    B, Tp1, _, _ = rhos.shape
    n_sys = init_angles.shape[1]
    n_local_obs = 5 * n_sys - 2
    p_ro = float(hw_noise_cfg.get("p_ro", 0.0))
    obs_meas = torch.zeros((B, Tp1, n_local_obs), device=init_angles.device)
    for t in range(Tp1):
        obs_meas[:, t, :] = sample_3basis_observables_from_rho(
            rhos[:, t], n_sys,
            shots_per_basis=shots_per_basis, p_ro=p_ro, apply_rem=apply_rem, seed=seed + 37 * t,
        )
    return obs_meas


def calibrate_wm_to_qc_compensation(
    model: HQWM,
    cal_init_angles: torch.Tensor,
    cal_sys_params: torch.Tensor,
    cal_bath_params: torch.Tensor,
    cal_controls: torch.Tensor,
    cal_noisy_obs: torch.Tensor,
    hw_noise_cfg_est: dict | None = None,
    n_steps: int = 45,
    lr: float = 0.08,
    dt: float = 0.25,
) -> dict[str, torch.Tensor]:
    """Assimilate live/simulated noisy 3-basis observations into WM -> QC hardware compensation.

    Infers:
    - `hw_damp_comp` = (relax_comp, deph_comp) in [0, 0.45]: excess hardware dissipation per step
      to subtract from nominal Stinespring damping rates before compiling new hardware circuits!
    - `ro_scale` in [0.7, 1.3] and `ro_shift` in [-0.15, 0.15]: physical readout attenuation/asymmetry
      parameters matching measured vs ideal expectations.
    """
    device = cal_sys_params.device
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    init_rho = angles_to_rho(cal_init_angles)
    # Ideal clean target trajectory predicted by trained HQWM (or noiseless simulator reference)
    with torch.no_grad():
        clean_obs = model(init_rho, cal_sys_params, cal_bath_params, cal_controls, dt=dt)["obs"]

    # Optimize effective excess hardware damping parameters explaining cal_noisy_obs.
    # If hardware adds extra (r_hw, d_hw) damping, adding (+r_hw, +d_hw) in simulation reproduces cal_noisy_obs;
    # commanding (-r_hw, -d_hw) on hardware offsets that excess dissipation.
    u_hw = nn.Parameter(torch.tensor([-2.5, -2.5], device=device))
    u_ro = nn.Parameter(torch.tensor([0.0, 0.0], device=device))
    opt = torch.optim.Adam([u_hw, u_ro], lr=lr)

    for _ in range(n_steps):
        opt.zero_grad()
        # Extra positive hardware damping added inside clean model to match noisy measurements
        excess = 0.45 * torch.sigmoid(u_hw)
        ro_scale = 1.0 - 0.25 * torch.sigmoid(u_ro[0])  # readout visibility factor in (0.75, 1.0)
        ro_bias = 0.12 * torch.tanh(u_ro[1])            # T1 readout shift toward |0> (+Z)

        # Passing negative compensation adds +excess damping inside HQWM._quantum_step.
        out_sim = model(
            init_rho, cal_sys_params, cal_bath_params, cal_controls,
            dt=dt, hw_damp_comp=-excess,
        )["obs"]
        # Readout attenuation affects 1Q terms linearly and 2Q terms quadratically
        N = cal_init_angles.shape[1]
        pred_noisy = out_sim.clone()
        pred_noisy[:, :, : 3 * N] = ro_scale * out_sim[:, :, : 3 * N]
        pred_noisy[:, :, 2 * N : 3 * N] = pred_noisy[:, :, 2 * N : 3 * N] + ro_bias
        pred_noisy[:, :, 3 * N :] = (ro_scale * ro_scale) * out_sim[:, :, 3 * N :]

        loss = torch.mean((pred_noisy[:, 1:, :] - cal_noisy_obs[:, 1:, :]) ** 2) + 1e-4 * (excess ** 2).sum()
        loss.backward()
        opt.step()

    with torch.no_grad():
        hw_damp_comp = (0.45 * torch.sigmoid(u_hw)).detach()
        ro_scale = (1.0 - 0.25 * torch.sigmoid(u_ro[0])).detach()
        ro_bias = (0.12 * torch.tanh(u_ro[1])).detach()

    for p in model.parameters():
        p.requires_grad_(True)

    return {
        "hw_damp_comp": hw_damp_comp,   # subtract from nominal Stinespring damping on hardware
        "ro_scale": ro_scale,
        "ro_bias": ro_bias,
        "clean_ref_obs": clean_obs,
    }


def apply_ro_calibration_correction(
    obs_meas: torch.Tensor, n_sys: int, ro_scale: torch.Tensor, ro_bias: torch.Tensor
) -> torch.Tensor:
    """Apply inferred readout visibility & bias inversion cleanly to 3-basis observables."""
    out = obs_meas.clone()
    rs = ro_scale.clamp(min=0.65)
    out[:, :, : 2 * n_sys] = obs_meas[:, :, : 2 * n_sys] / rs
    out[:, :, 2 * n_sys : 3 * n_sys] = (obs_meas[:, :, 2 * n_sys : 3 * n_sys] - ro_bias) / rs
    out[:, :, 3 * n_sys :] = obs_meas[:, :, 3 * n_sys :] / (rs * rs)
    return out.clamp(-1.0, 1.0)

"""Thermodynamically constrained quantum control planners and unknown-bath MPC:
1. Multi-Start Ensemble LCB Gradient Planner (full-trajectory epistemic uncertainty + smooth pulse trust region)
2. Zero-Order Cross-Entropy Method (CEM) Ensemble Planner (immune to neural gradient exploitation)
3. Exact-Simulator GRAPE Oracle Upper Bound (true physical ceiling via differentiable matrix_exp)
4. End-to-End Closed-Loop Unknown-Bath Digital-Twin MPC (4D-Var from finite-shot obs -> replan -> execute)
"""
from __future__ import annotations

import torch
import torch.nn as nn

from hqwm.physics.spin_boson_chain import ExactSpinBosonChainSim, angles_to_rho
from hqwm.physics.shot_and_noise import sample_3basis_observables_from_rho
from hqwm.algorithms.training import model_forward_dispatch
from hqwm.algorithms.assimilate_4dvar import assimilate_4dvar_batch


def compute_target_yield(obs: torch.Tensor, n_sys: int, window: int = 1) -> torch.Tensor:
    """Compute target-site excited population yield Y = 0.5 * (1 - <Z_{N-1}>), averaged over final `window` steps."""
    sink_z_idx = 2 * n_sys + (n_sys - 1)
    z_tail = obs[:, -window:, sink_z_idx]
    return (0.5 * (1.0 - z_tail)).mean(dim=-1)


def optimize_pulses_lcb_grad(
    models: list[nn.Module],
    model_kind: str,
    init_angles: torch.Tensor,
    init_obs: torch.Tensor,
    sys_params: torch.Tensor,
    bath_params: torch.Tensor,
    n_sys: int,
    t_steps: int,
    yield_window: int = 1,
    beta_unc: float = 0.35,
    beta_traj_unc: float = 0.10,
    beta_smooth: float = 0.04,
    beta_amp: float = 0.015,
    n_restarts: int = 1,
    steps: int = 80,
    lr: float = 0.14,
    dt: float = 0.25,
    seed: int = 99,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched multi-start ensemble LCB pulse optimizer. Returns `(ctrl_opt, pred_yield_mean, pred_yield_std)`."""
    device = sys_params.device
    B = sys_params.shape[0]
    R = max(1, int(n_restarts))
    BR = B * R
    torch.manual_seed(seed)
    raw_u = nn.Parameter(0.25 * torch.randn((B, R, t_steps, 2), device=device))
    opt = torch.optim.Adam([raw_u], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.02)

    ang_r = init_angles.unsqueeze(1).expand(B, R, -1, -1).reshape(BR, n_sys, 2)
    obs0_r = init_obs.unsqueeze(1).expand(B, R, -1).reshape(BR, -1)
    sys_r = sys_params.unsqueeze(1).expand(B, R, -1).reshape(BR, -1)
    bath_r = bath_params.unsqueeze(1).expand(B, R, -1).reshape(BR, -1)

    for m in models:
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)

    for _ in range(steps):
        opt.zero_grad()
        ctrl = torch.tanh(raw_u).reshape(BR, t_steps, 2)
        yields, obs_list = [], []
        for m in models:
            out = model_forward_dispatch(m, model_kind, ang_r, obs0_r, sys_r, bath_r, ctrl, dt=dt)
            yields.append(compute_target_yield(out["obs"], n_sys, window=yield_window))
            obs_list.append(out["obs"][:, 1:, :])
        y_stack = torch.stack(yields, dim=0)
        obs_stack = torch.stack(obs_list, dim=0)
        y_mean = y_stack.mean(dim=0)
        y_std = y_stack.std(dim=0) if len(models) > 1 else torch.zeros_like(y_mean)
        traj_unc = obs_stack.std(dim=0).mean(dim=(1, 2)) if len(models) > 1 else torch.zeros_like(y_mean)
        smooth_pen = ((ctrl[:, 1:, :] - ctrl[:, :-1, :]) ** 2).mean(dim=(1, 2))
        amp_pen = (ctrl ** 2).mean(dim=(1, 2))
        score = (
            y_mean
            - beta_unc * y_std
            - beta_traj_unc * traj_unc
            - beta_smooth * smooth_pen
            - beta_amp * amp_pen
        )
        (-score.mean()).backward()
        opt.step()
        sched.step()

    with torch.no_grad():
        ctrl = torch.tanh(raw_u).reshape(BR, t_steps, 2)
        yields, obs_list = [], []
        for m in models:
            out = model_forward_dispatch(m, model_kind, ang_r, obs0_r, sys_r, bath_r, ctrl, dt=dt)
            yields.append(compute_target_yield(out["obs"], n_sys, window=yield_window))
            obs_list.append(out["obs"][:, 1:, :])
        y_stack = torch.stack(yields, dim=0)
        obs_stack = torch.stack(obs_list, dim=0)
        y_mean = y_stack.mean(dim=0)
        y_std = y_stack.std(dim=0) if len(models) > 1 else torch.zeros_like(y_mean)
        traj_unc = obs_stack.std(dim=0).mean(dim=(1, 2)) if len(models) > 1 else torch.zeros_like(y_mean)
        smooth_pen = ((ctrl[:, 1:, :] - ctrl[:, :-1, :]) ** 2).mean(dim=(1, 2))
        amp_pen = (ctrl ** 2).mean(dim=(1, 2))
        score = (
            y_mean
            - beta_unc * y_std
            - beta_traj_unc * traj_unc
            - beta_smooth * smooth_pen
            - beta_amp * amp_pen
        ).reshape(B, R)
        best_r = score.argmax(dim=1)
        b_idx = torch.arange(B, device=device)
        final_ctrl = torch.tanh(raw_u).detach()[b_idx, best_r]
        pred_mean = y_mean.reshape(B, R)[b_idx, best_r]
        pred_std = y_std.reshape(B, R)[b_idx, best_r]

    for m in models:
        for p in m.parameters():
            p.requires_grad_(True)
    return final_ctrl, pred_mean, pred_std


@torch.no_grad()
def optimize_pulses_cem(
    models: list[nn.Module],
    model_kind: str,
    init_angles: torch.Tensor,
    init_obs: torch.Tensor,
    sys_params: torch.Tensor,
    bath_params: torch.Tensor,
    n_sys: int,
    t_steps: int,
    yield_window: int = 1,
    beta_unc: float = 0.35,
    beta_smooth: float = 0.04,
    beta_amp: float = 0.015,
    n_iters: int = 16,
    pop_size: int = 48,
    n_elite: int = 8,
    dt: float = 0.25,
    seed: int = 199,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fully batched zero-order Cross-Entropy Method (CEM) ensemble planner."""
    device = sys_params.device
    B = sys_params.shape[0]
    g = torch.Generator(device=device)
    g.manual_seed(seed)

    mu = torch.zeros((B, t_steps, 2), device=device)
    std = torch.full((B, t_steps, 2), 0.75, device=device)
    for m in models:
        m.eval()

    ang_rep = init_angles.unsqueeze(1).expand(B, pop_size, -1, -1).reshape(B * pop_size, n_sys, 2)
    obs0_rep = init_obs.unsqueeze(1).expand(B, pop_size, -1).reshape(B * pop_size, -1)
    sys_rep = sys_params.unsqueeze(1).expand(B, pop_size, -1).reshape(B * pop_size, -1)
    bath_rep = bath_params.unsqueeze(1).expand(B, pop_size, -1).reshape(B * pop_size, -1)

    for _ in range(n_iters):
        eps = torch.randn((B, pop_size, t_steps, 2), device=device, generator=g)
        cand = torch.clamp(mu.unsqueeze(1) + std.unsqueeze(1) * eps, -1.0, 1.0)
        cand[:, 0] = mu.clamp(-1.0, 1.0)
        cand_flat = cand.reshape(B * pop_size, t_steps, 2)

        ys = []
        for m in models:
            out = model_forward_dispatch(m, model_kind, ang_rep, obs0_rep, sys_rep, bath_rep, cand_flat, dt=dt)
            ys.append(compute_target_yield(out["obs"], n_sys, window=yield_window))
        y_stack = torch.stack(ys, dim=0)
        y_mean = y_stack.mean(dim=0).view(B, pop_size)
        y_std = (y_stack.std(dim=0) if len(models) > 1 else torch.zeros_like(y_stack[0])).view(B, pop_size)
        sm = ((cand[:, :, 1:, :] - cand[:, :, :-1, :]) ** 2).mean(dim=(-1, -2))
        am = (cand ** 2).mean(dim=(-1, -2))
        scores = y_mean - beta_unc * y_std - beta_smooth * sm - beta_amp * am

        elite_idx = torch.topk(scores, k=n_elite, dim=1).indices
        elites = torch.gather(
            cand, 1, elite_idx.unsqueeze(-1).unsqueeze(-1).expand(B, n_elite, t_steps, 2)
        )
        mu = 0.7 * elites.mean(dim=1) + 0.3 * mu
        std = (0.7 * elites.std(dim=1) + 0.3 * std).clamp(0.08, 0.85)

    final_ctrl = mu.clamp(-1.0, 1.0)
    preds = [
        compute_target_yield(
            model_forward_dispatch(
                m, model_kind, init_angles, init_obs, sys_params, bath_params, final_ctrl, dt=dt
            )["obs"],
            n_sys,
            window=yield_window,
        )
        for m in models
    ]
    p_stack = torch.stack(preds, dim=0)
    pred_mean = p_stack.mean(dim=0)
    pred_std = p_stack.std(dim=0) if len(models) > 1 else torch.zeros_like(pred_mean)
    return final_ctrl, pred_mean, pred_std


def optimize_pulses_exact_grape_oracle(
    sim: ExactSpinBosonChainSim,
    init_angles: torch.Tensor,
    sys_params: torch.Tensor,
    bath_params: torch.Tensor,
    t_steps: int,
    yield_window: int = 1,
    beta_smooth: float = 0.04,
    beta_amp: float = 0.015,
    steps: int = 80,
    lr: float = 0.14,
    dt: float = 0.25,
    seed: int = 99,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact-simulator differentiable GRAPE oracle upper bound (matching pulse smoothness penalty)."""
    device = sim.device
    B = sys_params.shape[0]
    torch.manual_seed(seed)
    raw_u = nn.Parameter(0.15 * torch.randn((B, t_steps, 2), device=device))
    opt = torch.optim.Adam([raw_u], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.02)
    init_rho = angles_to_rho(init_angles.to(device))
    sys_d = sys_params.to(device)
    bath_d = bath_params.to(device)

    for _ in range(steps):
        opt.zero_grad()
        ctrl = torch.tanh(raw_u)
        out = sim.simulate_batch_differentiable(sys_d, bath_d, ctrl, init_rho, dt=dt)
        y = compute_target_yield(out["obs"], sim.n_sys, window=yield_window)
        smooth_pen = torch.mean((ctrl[:, 1:, :] - ctrl[:, :-1, :]) ** 2)
        amp_pen = torch.mean(ctrl ** 2)
        obj = y.mean() - beta_smooth * smooth_pen - beta_amp * amp_pen
        (-obj).backward()
        opt.step()
        sched.step()

    with torch.no_grad():
        final_ctrl = torch.tanh(raw_u).detach()
        true_y = compute_target_yield(
            sim.simulate_batch(sys_d, bath_d, final_ctrl, init_rho, dt=dt)["obs"],
            sim.n_sys,
            window=yield_window,
        )
    return final_ctrl, true_y


def run_unknown_bath_mpc(
    sim: ExactSpinBosonChainSim,
    models: list[nn.Module],
    model_kind: str,
    init_angles: torch.Tensor,
    sys_params: torch.Tensor,
    baths_true: torch.Tensor,
    k_probe: int = 6,
    t_total: int = 20,
    shots_per_basis: int | None = 4096,
    yield_window: int = 3,
    n_restarts: int = 1,
    beta_unc: float = 0.35,
    beta_traj_unc: float = 0.10,
    beta_smooth: float = 0.04,
    beta_amp: float = 0.015,
    dt: float = 0.25,
    seed: int = 2026,
) -> dict:
    """End-to-end closed-loop unknown-bath MPC:
    1) Apply brief probe pulse over t = 0..k_probe-1 on the exact simulator and measure noisy 3-basis shots.
    2) Assimilate hidden bath parameters b_hat = (lam, gamma, p_th) via 3-start eta-space 4D-Var.
    3) Optimize remaining control pulses a_{k_probe : t_total} via multi-start ensemble LCB.
    4) Execute the full probe + replanned trajectory on the exact simulator and report true yield.
    """
    device = sim.device
    B = sys_params.shape[0]
    R = max(1, int(n_restarts))
    BR = B * R
    sys_d = sys_params.to(device)
    bath_d = baths_true.to(device)
    ang_d = init_angles.to(device)
    rho0 = angles_to_rho(ang_d)

    # 1) Probe window (k_probe transitions exciting the bath response cleanly)
    t_grid = torch.linspace(0.0, 1.0, k_probe, device=device)
    probe_ctrl = torch.zeros((B, k_probe, 2), device=device)
    probe_ctrl[:, :, 0] = 0.55 * torch.sin(2.0 * 3.14159 * t_grid).unsqueeze(0)
    probe_ctrl[:, :, 1] = 0.45 * torch.cos(2.0 * 3.14159 * t_grid).unsqueeze(0)

    probe_sim = sim.simulate_batch(sys_d, bath_d, probe_ctrl, rho0, dt=dt, return_full_rho=True)
    obs_probe_true = probe_sim["obs"]  # (B, k_probe+1, 5N-2)
    obs_probe_meas = torch.zeros_like(obs_probe_true)
    for t in range(k_probe + 1):
        obs_probe_meas[:, t, :] = sample_3basis_observables_from_rho(
            probe_sim["rho"][:, t], sim.n_sys, shots_per_basis=shots_per_basis, seed=seed + 100 * t
        )

    # 2) Online 4D-Var assimilation of hidden bath parameters from noisy 3-basis probe shots
    pad_c = torch.zeros((B, t_total - k_probe, 2), device=device)
    full_dummy_c = torch.cat([probe_ctrl, pad_c], dim=1)
    pad_o = torch.zeros((B, t_total - k_probe, sim.n_local_obs), device=device)
    obs_meas_pad = torch.cat([obs_probe_meas, pad_o], dim=1)
    obs_true_pad = torch.cat([obs_probe_true, pad_o], dim=1)

    b_hats = []
    for m in models[: min(3, len(models))]:
        da = assimilate_4dvar_batch(
            m, model_kind, ang_d, obs_meas_pad, obs_true_pad, sys_d, bath_d, full_dummy_c,
            k_assim=k_probe, eval_start=k_probe, n_opt_steps=80, dt=dt,
        )
        b_hats.append(da["b_hat"].to(device))
    b_hat = torch.stack(b_hats, dim=0).mean(dim=0)

    # 3) Multi-start LCB optimization of remaining horizon a_{k_probe : t_total} holding probe_ctrl fixed
    t_rem = t_total - k_probe
    torch.manual_seed(seed + 7)
    raw_rem = nn.Parameter(0.25 * torch.randn((B, R, t_rem, 2), device=device))
    opt = torch.optim.Adam([raw_rem], lr=0.15)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=90, eta_min=0.02)

    ang_r = ang_d.unsqueeze(1).expand(B, R, -1, -1).reshape(BR, sim.n_sys, 2)
    obs0_r = obs_probe_meas[:, 0, :].unsqueeze(1).expand(B, R, -1).reshape(BR, -1)
    sys_r = sys_d.unsqueeze(1).expand(B, R, -1).reshape(BR, -1)
    bhat_r = b_hat.unsqueeze(1).expand(B, R, -1).reshape(BR, -1)
    probe_r = probe_ctrl.unsqueeze(1).expand(B, R, -1, -1).reshape(BR, k_probe, 2)

    for m in models:
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)

    for _ in range(90):
        opt.zero_grad()
        ctrl_rem = torch.tanh(raw_rem).reshape(BR, t_rem, 2)
        ctrl_full = torch.cat([probe_r, ctrl_rem], dim=1)
        yields, obs_list = [], []
        for m in models:
            out = model_forward_dispatch(m, model_kind, ang_r, obs0_r, sys_r, bhat_r, ctrl_full, dt=dt)
            yields.append(compute_target_yield(out["obs"], sim.n_sys, window=yield_window))
            obs_list.append(out["obs"][:, k_probe:, :])
        y_stack = torch.stack(yields, dim=0)
        obs_stack = torch.stack(obs_list, dim=0)
        y_mean = y_stack.mean(dim=0)
        y_std = y_stack.std(dim=0) if len(models) > 1 else torch.zeros_like(y_mean)
        traj_unc = obs_stack.std(dim=0).mean(dim=(1, 2)) if len(models) > 1 else torch.zeros_like(y_mean)
        smooth_pen = ((ctrl_rem[:, 1:, :] - ctrl_rem[:, :-1, :]) ** 2).mean(dim=(1, 2))
        amp_pen = (ctrl_rem ** 2).mean(dim=(1, 2))
        score = (
            y_mean
            - beta_unc * y_std
            - beta_traj_unc * traj_unc
            - beta_smooth * smooth_pen
            - beta_amp * amp_pen
        )
        (-score.mean()).backward()
        opt.step()
        sched.step()

    with torch.no_grad():
        ctrl_rem = torch.tanh(raw_rem).reshape(BR, t_rem, 2)
        ctrl_full = torch.cat([probe_r, ctrl_rem], dim=1)
        yields, obs_list = [], []
        for m in models:
            out = model_forward_dispatch(m, model_kind, ang_r, obs0_r, sys_r, bhat_r, ctrl_full, dt=dt)
            yields.append(compute_target_yield(out["obs"], sim.n_sys, window=yield_window))
            obs_list.append(out["obs"][:, k_probe:, :])
        y_stack = torch.stack(yields, dim=0)
        obs_stack = torch.stack(obs_list, dim=0)
        y_mean = y_stack.mean(dim=0)
        y_std = y_stack.std(dim=0) if len(models) > 1 else torch.zeros_like(y_mean)
        traj_unc = obs_stack.std(dim=0).mean(dim=(1, 2)) if len(models) > 1 else torch.zeros_like(y_mean)
        smooth_pen = ((ctrl_rem[:, 1:, :] - ctrl_rem[:, :-1, :]) ** 2).mean(dim=(1, 2))
        amp_pen = (ctrl_rem ** 2).mean(dim=(1, 2))
        score = (
            y_mean
            - beta_unc * y_std
            - beta_traj_unc * traj_unc
            - beta_smooth * smooth_pen
            - beta_amp * amp_pen
        ).reshape(B, R)
        best_r = score.argmax(dim=1)
        best_rem = torch.tanh(raw_rem).detach()[torch.arange(B, device=device), best_r]
        ctrl_final = torch.cat([probe_ctrl, best_rem], dim=1)
        true_y = compute_target_yield(
            sim.simulate_batch(sys_d, bath_d, ctrl_final, rho0, dt=dt)["obs"],
            sim.n_sys,
            window=yield_window,
        )
        eta_mae = float(torch.abs(torch.exp(-b_hat[:, 1] * dt) - torch.exp(-bath_d[:, 1] * dt)).mean().item())
        lam_mae = float(torch.abs(b_hat[:, 0] - bath_d[:, 0]).mean().item())

    for m in models:
        for p in m.parameters():
            p.requires_grad_(True)

    return {
        "true_yield_mean": float(true_y.mean().item()),
        "per_case_true_yield": true_y.cpu().numpy().tolist(),
        "assimilated_lam_mae": round(lam_mae, 4),
        "assimilated_eta_mae": round(eta_mae, 4),
    }

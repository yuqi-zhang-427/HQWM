"""Online 4D-Var bath parameter assimilation from noiseless or finite-shot 3-basis observations."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from hqwm.algorithms.training import model_forward_dispatch


def assimilate_4dvar_batch(
    model: nn.Module,
    model_kind: str,
    init_angles: torch.Tensor,      # (B, N, 2)
    obs_measured: torch.Tensor,     # (B, T+1, 5N-2): noiseless or finite-shot 3-basis measurements
    obs_true: torch.Tensor,         # (B, T+1, 5N-2): ground truth for future-window scoring
    sys_params: torch.Tensor,       # (B, 4)
    baths_true: torch.Tensor,       # (B, 3) (used ONLY for post-hoc inversion MAE, never seen by 4D-Var)
    controls: torch.Tensor,         # (B, T, 2)
    k_assim: int,
    eval_start: int = 8,
    n_opt_steps: int = 80,
    lr: float = 0.18,
    dt: float = 0.25,
) -> dict:
    """Infer hidden physical bath parameters b_hat = (lam, gamma, p_th) from `k_assim` transitions
    of narrow 3-basis measurements via batched 3-start optimization in physical (lam, eta, p_th) space,
    then forecast the identical future horizon t = eval_start..T.
    """
    device = sys_params.device
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    B = sys_params.shape[0]
    # Physical box in (lam, eta, p_th) space for uniform sensitivity across short- and long-memory baths
    lo = torch.tensor([0.20, 0.55, 0.01], device=device)
    hi = torch.tensor([1.80, 0.995, 0.35], device=device)
    prior = torch.tensor([0.70, 0.72, 0.08], device=device)  # fixed weak-coupling Markovian prior
    inits = torch.tensor(
        [
            [0.65, 0.72, 0.06],
            [0.95, 0.85, 0.07],
            [1.25, 0.96, 0.05],
        ],
        device=device,
    )
    R = inits.shape[0]

    def u_to_bath(u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        lep = lo + (hi - lo) * torch.sigmoid(u)
        lam = lep[..., 0]
        eta = lep[..., 1].clamp(0.55, 0.995)
        gamma = -torch.log(eta) / dt
        pth = lep[..., 2]
        return torch.stack([lam, gamma, pth], dim=-1), lep

    if k_assim == 0:
        p_frac = ((prior - lo) / (hi - lo)).clamp(1e-3, 1.0 - 1e-3)
        u0 = torch.log(p_frac / (1.0 - p_frac)).unsqueeze(0).expand(B, 3)
        b_hat, _ = u_to_bath(u0)
    else:
        p_frac = ((inits - lo) / (hi - lo)).clamp(1e-3, 1.0 - 1e-3)
        u0 = torch.log(p_frac / (1.0 - p_frac)).unsqueeze(0).expand(B, R, 3).clone()
        u_b = nn.Parameter(u0)
        opt = torch.optim.Adam([u_b], lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_opt_steps, eta_min=0.02)

        BR = B * R
        ang_r = init_angles.unsqueeze(1).expand(B, R, -1, -1).reshape(BR, init_angles.shape[1], 2)
        obs0_r = obs_measured[:, 0, :].unsqueeze(1).expand(B, R, -1).reshape(BR, -1)
        sys_r = sys_params.unsqueeze(1).expand(B, R, -1).reshape(BR, -1)
        ctrls_r = controls[:, :k_assim, :].unsqueeze(1).expand(B, R, -1, -1).reshape(BR, k_assim, 2)
        obs_w_r = obs_measured[:, 1 : k_assim + 1, :].unsqueeze(1).expand(B, R, -1, -1).reshape(BR, k_assim, -1)

        for _ in range(n_opt_steps):
            opt.zero_grad()
            bh_r, lep_r = u_to_bath(u_b.reshape(BR, 3))
            out = model_forward_dispatch(model, model_kind, ang_r, obs0_r, sys_r, bh_r, ctrls_r, dt=dt)
            mse_r = ((out["obs"][:, 1:, :] - obs_w_r) ** 2).mean(dim=(1, 2))
            reg_r = 5e-5 * ((lep_r - prior) ** 2).mean(dim=-1)
            (mse_r + reg_r).mean().backward()
            opt.step()
            sched.step()

        # Select the restart with the lowest observed-window data-fit MSE (blind to ground truth)
        with torch.no_grad():
            bh_r, _ = u_to_bath(u_b.reshape(BR, 3))
            out = model_forward_dispatch(model, model_kind, ang_r, obs0_r, sys_r, bh_r, ctrls_r, dt=dt)
            mse_r = ((out["obs"][:, 1:, :] - obs_w_r) ** 2).mean(dim=(1, 2)).reshape(B, R)
            best_r = mse_r.argmin(dim=1)
            b_hat = bh_r.reshape(B, R, 3)[torch.arange(B, device=device), best_r]

    with torch.no_grad():
        # Pure parameter 4D-Var forecast: all models roll out open-loop from t=0 using only b_hat
        out_full = model_forward_dispatch(
            model, model_kind, init_angles, obs_measured[:, 0, :], sys_params, b_hat, controls, dt=dt
        )
        preds = out_full["obs"]
        diff_fut = torch.abs(preds[:, eval_start:, :] - obs_true[:, eval_start:, :])
        future_mae = float(diff_fut.mean().item())
        per_traj_future_mae = diff_fut.mean(dim=(1, 2)).cpu().numpy().tolist()

        lam_err = torch.abs(b_hat[:, 0] - baths_true[:, 0])
        eta_hat = torch.exp(-b_hat[:, 1] * dt)
        eta_true = torch.exp(-baths_true[:, 1] * dt)
        eta_err = torch.abs(eta_hat - eta_true)
        pth_err = torch.abs(b_hat[:, 2] - baths_true[:, 2])

        def _safe_corr(a: torch.Tensor, b: torch.Tensor) -> float:
            an, bn = a.cpu().numpy(), b.cpu().numpy()
            if np.std(an) < 1e-8 or np.std(bn) < 1e-8:
                return 0.0
            return float(np.corrcoef(an, bn)[0, 1])

        lam_r = _safe_corr(baths_true[:, 0], b_hat[:, 0]) if k_assim > 0 else 0.0
        eta_r = _safe_corr(eta_true, eta_hat) if k_assim > 0 else 0.0

    for p in model.parameters():
        p.requires_grad_(True)

    return {
        "future_mae": future_mae,
        "lam_mae": float(lam_err.mean().item()),
        "eta_mae": float(eta_err.mean().item()),
        "pth_mae": float(pth_err.mean().item()),
        "lam_corr_r": lam_r,
        "eta_corr_r": eta_r,
        "per_traj_future_mae": per_traj_future_mae,
        "per_traj_lam_err": lam_err.cpu().numpy().tolist(),
        "per_traj_eta_err": eta_err.cpu().numpy().tolist(),
        "b_hat": b_hat.detach().cpu(),
    }

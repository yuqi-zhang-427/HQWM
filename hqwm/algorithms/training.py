"""Unified training, evaluation, and statistical summary utilities for all model classes.

Pre-stages training/validation tensors and initial density matrices once in device memory
to minimize host-to-device transfer overhead during batched rollouts.
"""
from __future__ import annotations

import time
import numpy as np
import torch
import torch.nn as nn
from scipy import stats

from hqwm.physics.spin_boson_chain import angles_to_rho


def model_forward_dispatch(
    model: nn.Module,
    model_kind: str,  # "rho" | "lpdo" | "local"
    init_angles: torch.Tensor,
    init_obs: torch.Tensor,
    sys_params: torch.Tensor,
    bath_params: torch.Tensor,
    controls: torch.Tensor,
    dt: float = 0.25,
    init_rho_cached: torch.Tensor | None = None,
    **kwargs,
) -> dict[str, torch.Tensor]:
    if model_kind == "rho":
        init_rho = init_rho_cached if init_rho_cached is not None else angles_to_rho(init_angles)
        return model(init_rho, sys_params, bath_params, controls, dt=dt, **kwargs)
    if model_kind == "lpdo":
        return model(init_angles, sys_params, bath_params, controls, dt=dt, **kwargs)
    if model_kind == "local":
        return model(init_obs, sys_params, bath_params, controls, dt=dt, **kwargs)
    raise ValueError(f"Unknown model_kind: {model_kind}")


def train_world_model(
    model: nn.Module,
    model_kind: str,
    splits: dict,
    device: torch.device,
    epochs: int = 80,
    batch_size: int = 128,
    lr: float = 8e-3,
    reg_delta_mem: float = 2e-3,
    seed: int = 0,
    dt: float = 0.25,
) -> tuple[nn.Module, dict]:
    """Train any world model class cleanly with GPU-resident batching and best-val checkpointing."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    tr = splits["train"]
    va = splits["val"]
    n_tr = tr["obs"].shape[0]
    n_sys = tr["init_angles"].shape[1]

    # Pre-stage training split in device memory to avoid per-epoch transfers.
    tr_sys = tr["sys_params"].to(device)
    tr_bath = tr["bath_params"].to(device)
    tr_ctrl = tr["ctrls"].to(device)
    tr_obs = tr["obs"].to(device)
    tr_ang = tr["init_angles"].to(device)
    tr_rho0 = angles_to_rho(tr_ang) if (model_kind == "rho" and n_sys <= 6) else None

    best_val = float("inf")
    best_state = None
    ep_times = []

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        t0 = time.time()
        for s in range(0, n_tr, batch_size):
            idx = perm[s : s + batch_size]
            opt.zero_grad(set_to_none=True)
            out = model_forward_dispatch(
                model, model_kind, tr_ang[idx], tr_obs[idx, 0, :],
                tr_sys[idx], tr_bath[idx], tr_ctrl[idx], dt=dt,
                init_rho_cached=(tr_rho0[idx] if tr_rho0 is not None else None),
            )
            loss = torch.mean((out["obs"][:, 1:, :] - tr_obs[idx, 1:, :]) ** 2)
            if reg_delta_mem > 0.0 and "delta_mem_reg" in out:
                loss = loss + reg_delta_mem * out["delta_mem_reg"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        if ep < 6:
            ep_times.append(time.time() - t0)

        if (ep + 1) % 8 == 0 or ep == epochs - 1:
            v_mae = evaluate_world_model(model, model_kind, va, device, batch_size=batch_size, dt=dt)["obs_mae"]
            if v_mae < best_val:
                best_val = v_mae
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    return model, {
        "n_params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "sec_per_epoch": round(float(np.mean(ep_times)), 4),
        "best_val_mae": round(best_val, 5),
    }


@torch.no_grad()
def evaluate_world_model(
    model: nn.Module,
    model_kind: str,
    split: dict,
    device: torch.device,
    batch_size: int = 128,
    dt: float = 0.25,
    check_cptp: bool = False,
) -> dict:
    """Evaluate trajectory MAE, RMSE, and 2Q correlation MAE (plus optional exact CPTP invariants)."""
    model.eval()
    N = split["obs"].shape[0]
    preds_all = []
    max_tr_err, min_eig_seen = 0.0, 1.0
    t0 = time.time()

    for s in range(0, N, batch_size):
        e = min(N, s + batch_size)
        sys_p = split["sys_params"][s:e].to(device)
        bath_p = split["bath_params"][s:e].to(device)
        ctrls = split["ctrls"][s:e].to(device)
        obs_true = split["obs"][s:e].to(device)
        init_ang = split["init_angles"][s:e].to(device)
        kw = {"return_rhos": True} if (check_cptp and model_kind == "rho" and hasattr(model, "reservoir_mode")) else {}
        out = model_forward_dispatch(
            model, model_kind, init_ang, obs_true[:, 0, :], sys_p, bath_p, ctrls, dt=dt, **kw
        )
        preds_all.append(out["obs"].cpu())
        if kw and "rhos" in out:
            rho_end = out["rhos"][:, -1]
            tr = torch.diagonal(rho_end, dim1=-2, dim2=-1).sum(-1).real
            max_tr_err = max(max_tr_err, float(torch.max(torch.abs(tr - 1.0)).item()))
            eigs = torch.linalg.eigvalsh(rho_end.detach().cpu().to(torch.complex128))
            min_eig_seen = min(min_eig_seen, float(torch.min(eigs).item()))

    eval_sec = time.time() - t0
    preds = torch.cat(preds_all, dim=0)
    diff = preds[:, 1:, :] - split["obs"][:, 1:, :]
    abs_diff = torch.abs(diff)
    n_obs = split["obs"].shape[-1]
    n_sys = (n_obs + 2) // 5
    corr_start = 3 * n_sys
    per_traj_mae = abs_diff.mean(dim=(1, 2)).numpy().tolist()

    res = {
        "obs_mae": float(abs_diff.mean().item()),
        "obs_rmse": float(torch.sqrt(torch.mean(diff ** 2)).item()),
        "corr2q_mae": float(abs_diff[:, :, corr_start:].mean().item()),
        "infer_ms_per_traj": round(1000.0 * eval_sec / max(1, N), 3),
        "per_traj_mae": per_traj_mae,
    }
    if check_cptp:
        res["max_tr_err"] = float(max_tr_err)
        res["min_eig"] = float(min_eig_seen)
    return res


def paired_stat_summary(
    a_vals: list[float] | np.ndarray,
    b_vals: list[float] | np.ndarray,
    higher_is_better: bool = False,
    n_boot: int = 10000,
    seed: int = 2026,
) -> dict:
    """Compute paired mean diff, 95% bootstrap CI, Wilcoxon p-value, paired t-test, and Cliff's delta."""
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    diff = (a - b) if higher_is_better else (b - a)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot_means = diff[idx].mean(axis=1)
    ci_lo, ci_hi = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))

    if np.allclose(diff, 0.0):
        w_p, t_p = 1.0, 1.0
    else:
        try:
            _, w_p = stats.wilcoxon(diff, alternative="two-sided")
        except Exception:
            w_p = 1.0
        try:
            _, t_p = stats.ttest_1samp(diff, 0.0)
        except Exception:
            t_p = 1.0

    gt = np.sum(a[:, None] > b[None, :]) if higher_is_better else np.sum(a[:, None] < b[None, :])
    lt = np.sum(a[:, None] < b[None, :]) if higher_is_better else np.sum(a[:, None] > b[None, :])
    cliffs_d = float((gt - lt) / max(1, len(a) * len(b)))

    return {
        "mean_gain_a_over_b": round(float(diff.mean()), 5),
        "ci95_lo": round(ci_lo, 5),
        "ci95_hi": round(ci_hi, 5),
        "wilcoxon_p": float(w_p),
        "ttest_p": float(t_p),
        "cliffs_delta": round(cliffs_d, 4),
    }

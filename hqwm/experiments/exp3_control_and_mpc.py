"""Experiment 3 (Fig. 4): Thermodynamically Constrained Quantum Control & Unknown-Bath MPC.

Evaluates open-loop and closed-loop control across N = 4 and N = 6 (32 OOD instances x 5 seeds):
- Exp 3A (Open-Loop Known-Bath Control):
  Evaluates causal, control-free-GRU HQWM (with dynamic Second-Law reservoir n_b(t)) using both
  Ensemble LCB Gradient and Zero-Order CEM planners against Exact GRAPE Oracle,
  MarkovianQWM, SeparableQWM, HQWM_StaticKMS, HQWM_UnconstrainedDamp, LocalClassicalGRU, Zero,
  and Constant CW on BOTH:
    (i)  OOD target-site excitation transport (T = 16, terminal yield)
    (ii) Strong non-Markovian coherent revival harvesting at the first revival peak
         (T = 10, t = 2.5 ~= pi / lam, matching live IBM Heron r2 hardware control)
- Exp 3B (End-to-End Closed-Loop Unknown-Bath MPC at N = 4 and N = 6, T = 20, 4096 shots/basis):
  6-step noisy 3-basis probe -> 3-start eta-space 4D-Var assimilation -> ensemble LCB
  replanning -> exact simulator actuation, vs Zero, CW, Prior Open-Loop, Known-Bath HQWM,
  Markovian MPC, and LocalClassicalGRU MPC.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
import numpy as np
import torch

from hqwm.physics.spin_boson_chain import (
    generate_benchmark_a_splits,
    sample_sys_and_bath_params,
    sample_init_angles,
    angles_to_rho,
)
from hqwm.models.hqwm import HQWM
from hqwm.models.classical_wms import LocalClassicalGRU
from hqwm.algorithms.training import train_world_model, paired_stat_summary
from hqwm.algorithms.planners import (
    compute_target_yield,
    optimize_pulses_lcb_grad,
    optimize_pulses_cem,
    optimize_pulses_exact_grape_oracle,
    run_unknown_bath_mpc,
)


def run_exp3_for_n(
    n_sys: int,
    device: torch.device,
    n_seeds: int = 5,
    n_cases: int = 32,
    run_mpc: bool = True,
) -> dict:
    print(f"\n=== EXP 3: CONTROL CLOSURE & MPC (N={n_sys}, seeds={n_seeds}, cases={n_cases}) ===", flush=True)
    sim, splits, diag = generate_benchmark_a_splits(
        n_sys=n_sys, device=str(device), t_steps=16, include_long_horizon=False
    )

    epochs = 200 if n_sys == 4 else 160
    bs = 256
    model_specs = [
        ("HQWM", "rho", lambda: HQWM(n_sys, hidden_dim=80, entangled=True, use_bath_wm=True, reservoir_mode="dynamic_nb")),
        ("MarkovianQWM", "rho", lambda: HQWM(n_sys, hidden_dim=80, entangled=True, use_bath_wm=False, reservoir_mode="static_kms")),
        ("SeparableQWM", "rho", lambda: HQWM(n_sys, hidden_dim=80, entangled=False, use_bath_wm=True, reservoir_mode="dynamic_nb")),
        ("HQWM_StaticKMS", "rho", lambda: HQWM(n_sys, hidden_dim=80, entangled=True, use_bath_wm=True, reservoir_mode="static_kms")),
        ("HQWM_UnconstrainedDamp", "rho", lambda: HQWM(n_sys, hidden_dim=80, entangled=True, use_bath_wm=True, reservoir_mode="unconstrained")),
        ("LocalClassicalGRU", "local", lambda: LocalClassicalGRU(sim.n_local_obs, hidden_dim=84)),
    ]

    ensembles: dict[str, tuple[str, list[torch.nn.Module]]] = {}
    train_summary = {}
    for name, mkind, ctor in model_specs:
        mdls, val_maes = [], []
        for sd in range(n_seeds):
            m = ctor()
            reg_w = 2e-3 if name != "HQWM_UnconstrainedDamp" else 0.0
            m, info = train_world_model(
                m, mkind, splits, device, epochs=epochs, batch_size=bs, lr=7e-3, reg_delta_mem=reg_w, seed=sd
            )
            mdls.append(m)
            val_maes.append(info["best_val_mae"])
        ensembles[name] = (mkind, mdls)
        train_summary[name] = {
            "n_params": info["n_params"],
            "val_mae_mean": round(float(np.mean(val_maes)), 5),
            "val_mae_std": round(float(np.std(val_maes)), 5),
        }
        print(f"  Trained {name:24s} ({n_seeds} seeds) | val_MAE={np.mean(val_maes):.4f}+-{np.std(val_maes):.4f}", flush=True)

    if n_sys == 4:
        out_dir = Path("results")
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save([m.state_dict() for m in ensembles["HQWM"][1]], out_dir / "exp3_n4_hqwm_seeds.pt")
        torch.save([m.state_dict() for m in ensembles["MarkovianQWM"][1]], out_dir / "exp3_n4_mk_seeds.pt")

    # Two OOD control regimes:
    # (1) OOD excitation transport (T = 16, terminal yield)
    # (2) Strong non-Markovian revival harvesting at the first revival peak (T = 10, t = 2.5 ~= pi / lam)
    regimes = {
        "ood_transport": (
            splits["test_ood_bath"]["sys_params"][:n_cases].to(device),
            splits["test_ood_bath"]["bath_params"][:n_cases].to(device),
            splits["test_ood_bath"]["init_angles"][:n_cases].to(device),
            16,
            1,
        ),
        "revival_harvesting": (
            *tuple(x.to(device) for x in sample_sys_and_bath_params(n_cases, "test_revival_control", seed=900 + n_sys)),
            sample_init_angles(n_sys, n_cases, seed=950 + n_sys, multi_excitation=True).to(device),
            10,
            1,
        ),
    }

    regime_results = {}
    for rname, (sys_p, bath_p, ang, t_steps, y_win) in regimes.items():
        rho0 = angles_to_rho(ang)
        obs0 = sim.local_observables(rho0)

        def eval_true(ctrl_seq: torch.Tensor) -> np.ndarray:
            out = sim.simulate_batch(sys_p, bath_p, ctrl_seq, rho0, dt=0.25)
            return compute_target_yield(out["obs"], n_sys, window=y_win).cpu().numpy()

        y_zero = eval_true(torch.zeros((n_cases, t_steps, 2), device=device))
        y_cw = eval_true(torch.full((n_cases, t_steps, 2), 0.6, device=device))
        _, y_oracle_t = optimize_pulses_exact_grape_oracle(
            sim, ang, sys_p, bath_p, t_steps=t_steps, yield_window=y_win,
            beta_smooth=0.04, beta_amp=0.015, steps=80, lr=0.14,
        )
        y_oracle = y_oracle_t.cpu().numpy()

        r_out = {
            "t_steps": t_steps,
            "yield_window": y_win,
            "n_cases": n_cases,
            "zero_control_mean": round(float(y_zero.mean()), 4),
            "constant_cw_mean": round(float(y_cw.mean()), 4),
            "exact_grape_oracle_mean": round(float(y_oracle.mean()), 4),
            "planners": {},
            "paired_stats_vs_hqwm": {},
        }
        print(
            f"\n  [{rname}, N={n_sys}, T={t_steps}] Zero={y_zero.mean():.4f} | CW={y_cw.mean():.4f} | ExactGRAPE={y_oracle.mean():.4f}",
            flush=True,
        )

        per_case_true: dict[str, np.ndarray] = {}

        # 1) Unregularized single-model HQWM (isolates epistemic ensemble effect)
        mk_h, mdls_h = ensembles["HQWM"]
        c_u, p_u, _ = optimize_pulses_lcb_grad(
            [mdls_h[0]], mk_h, ang, obs0, sys_p, bath_p, n_sys, t_steps,
            yield_window=y_win, beta_unc=0.0, beta_traj_unc=0.0, beta_smooth=0.0, beta_amp=0.0, n_restarts=1,
        )
        ty_u = eval_true(c_u)
        gap_u = np.abs(p_u.cpu().numpy() - ty_u)
        r_out["planners"]["HQWM_Unreg_Single"] = {
            "pred_yield": round(float(p_u.mean().item()), 4),
            "true_yield": round(float(ty_u.mean()), 4),
            "gain_vs_zero": round(float(ty_u.mean() - y_zero.mean()), 4),
            "imagination_gap": round(float(gap_u.mean()), 4),
            "oracle_capture_pct": round(100.0 * float((ty_u.mean() - y_zero.mean()) / max(1e-6, y_oracle.mean() - y_zero.mean())), 1),
        }

        # 2) Ensemble LCB Gradient for every model class (identical calibrated regularization)
        for mname, (mkind, mdls) in ensembles.items():
            c_opt, p_mean, p_std = optimize_pulses_lcb_grad(
                mdls, mkind, ang, obs0, sys_p, bath_p, n_sys, t_steps,
                yield_window=y_win, beta_unc=0.35, beta_traj_unc=0.10, beta_smooth=0.04, beta_amp=0.015, n_restarts=1,
            )
            ty = eval_true(c_opt)
            gap = np.abs(p_mean.cpu().numpy() - ty)
            per_case_true[f"{mname}_LCB"] = ty
            r_out["planners"][f"{mname}_LCB"] = {
                "pred_yield": round(float(p_mean.mean().item()), 4),
                "pred_std": round(float(p_std.mean().item()), 4),
                "true_yield": round(float(ty.mean()), 4),
                "gain_vs_zero": round(float(ty.mean() - y_zero.mean()), 4),
                "imagination_gap": round(float(gap.mean()), 4),
                "oracle_capture_pct": round(100.0 * float((ty.mean() - y_zero.mean()) / max(1e-6, y_oracle.mean() - y_zero.mean())), 1),
                "per_case_true": [round(float(x), 5) for x in ty],
            }
            print(
                f"    {mname + '_LCB':28s} | Pred={p_mean.mean().item():.4f} | TRUE={ty.mean():.4f} "
                f"(Gain={ty.mean() - y_zero.mean():+.4f}) | Gap={gap.mean():.4f}",
                flush=True,
            )

        # 3) Zero-order CEM Ensemble comparison on HQWM and MarkovianQWM
        for mname in ("HQWM", "MarkovianQWM"):
            mkind, mdls = ensembles[mname]
            c_cem, p_cem, p_std_c = optimize_pulses_cem(
                mdls, mkind, ang, obs0, sys_p, bath_p, n_sys, t_steps,
                yield_window=y_win, beta_unc=0.35, beta_smooth=0.04, beta_amp=0.015,
            )
            ty_c = eval_true(c_cem)
            gap_c = np.abs(p_cem.cpu().numpy() - ty_c)
            per_case_true[f"{mname}_CEM"] = ty_c
            r_out["planners"][f"{mname}_CEM"] = {
                "pred_yield": round(float(p_cem.mean().item()), 4),
                "pred_std": round(float(p_std_c.mean().item()), 4),
                "true_yield": round(float(ty_c.mean()), 4),
                "gain_vs_zero": round(float(ty_c.mean() - y_zero.mean()), 4),
                "imagination_gap": round(float(gap_c.mean()), 4),
                "oracle_capture_pct": round(100.0 * float((ty_c.mean() - y_zero.mean()) / max(1e-6, y_oracle.mean() - y_zero.mean())), 1),
                "per_case_true": [round(float(x), 5) for x in ty_c],
            }
            print(
                f"    {mname + '_CEM':28s} | Pred={p_cem.mean().item():.4f} | TRUE={ty_c.mean():.4f} "
                f"(Gain={ty_c.mean() - y_zero.mean():+.4f}) | Gap={gap_c.mean():.4f}",
                flush=True,
            )

        hq_y = per_case_true["HQWM_LCB"]
        for bkey, by in per_case_true.items():
            if bkey != "HQWM_LCB":
                r_out["paired_stats_vs_hqwm"][bkey] = paired_stat_summary(hq_y, by, higher_is_better=True)

        regime_results[rname] = r_out

    res = {
        "n_sys": n_sys,
        "diagnostics": diag,
        "training": train_summary,
        "control_regimes": regime_results,
    }

    # Exp 3B: End-to-End Unknown-Bath Digital-Twin MPC (4096 shots/basis, T=20, k_probe=6)
    if run_mpc:
        t_mpc = 20
        y_win = 3
        print(f"\n  --- EXP 3B: End-to-End Unknown-Bath MPC (N={n_sys}, 4096 shots/basis, T={t_mpc}, cases={n_cases}) ---", flush=True)
        sys_p, bath_p, ang, _, _ = regimes["revival_harvesting"]
        rho0 = angles_to_rho(ang)
        obs0 = sim.local_observables(rho0)

        y_zero_m = compute_target_yield(
            sim.simulate_batch(sys_p, bath_p, torch.zeros((n_cases, t_mpc, 2), device=device), rho0, dt=0.25)["obs"],
            n_sys, window=y_win,
        ).cpu().numpy()
        y_cw_m = compute_target_yield(
            sim.simulate_batch(sys_p, bath_p, torch.full((n_cases, t_mpc, 2), 0.6, device=device), rho0, dt=0.25)["obs"],
            n_sys, window=y_win,
        ).cpu().numpy()

        # Fixed Markovian prior (lam=0.70, eta=0.72 -> gamma=1.314, p_th=0.08)
        b_prior = torch.tensor([0.70, 1.314, 0.08], device=device).unsqueeze(0).expand(n_cases, 3)
        c_known, _, _ = optimize_pulses_lcb_grad(
            ensembles["HQWM"][1], "rho", ang, obs0, sys_p, bath_p, n_sys, t_mpc, yield_window=y_win, n_restarts=1,
        )
        y_known = compute_target_yield(
            sim.simulate_batch(sys_p, bath_p, c_known, rho0, dt=0.25)["obs"], n_sys, window=y_win
        ).cpu().numpy()

        c_prior, _, _ = optimize_pulses_lcb_grad(
            ensembles["HQWM"][1], "rho", ang, obs0, sys_p, b_prior, n_sys, t_mpc, yield_window=y_win, n_restarts=1,
        )
        y_prior = compute_target_yield(
            sim.simulate_batch(sys_p, bath_p, c_prior, rho0, dt=0.25)["obs"], n_sys, window=y_win
        ).cpu().numpy()

        mpc_hq = run_unknown_bath_mpc(
            sim, ensembles["HQWM"][1], "rho", ang, sys_p, bath_p,
            k_probe=6, t_total=t_mpc, shots_per_basis=4096, yield_window=y_win, n_restarts=1,
        )
        mpc_mk = run_unknown_bath_mpc(
            sim, ensembles["MarkovianQWM"][1], "rho", ang, sys_p, bath_p,
            k_probe=6, t_total=t_mpc, shots_per_basis=4096, yield_window=y_win, n_restarts=1,
        )
        mpc_gru = run_unknown_bath_mpc(
            sim, ensembles["LocalClassicalGRU"][1], "local", ang, sys_p, bath_p,
            k_probe=6, t_total=t_mpc, shots_per_basis=4096, yield_window=y_win, n_restarts=1,
        )

        known_gain = max(1e-6, float(y_known.mean() - y_zero_m.mean()))
        hq_gain = float(mpc_hq["true_yield_mean"] - y_zero_m.mean())
        res["unknown_bath_mpc_4096shots"] = {
            "t_total": t_mpc,
            "k_probe": 6,
            "yield_window": y_win,
            "n_cases": n_cases,
            "zero_control_mean": round(float(y_zero_m.mean()), 4),
            "constant_cw_mean": round(float(y_cw_m.mean()), 4),
            "known_bath_hqwm_ceiling": round(float(y_known.mean()), 4),
            "open_loop_prior_hqwm": round(float(y_prior.mean()), 4),
            "HQWM_MPC": mpc_hq,
            "MarkovianQWM_MPC": mpc_mk,
            "LocalClassicalGRU_MPC": mpc_gru,
            "known_gain_recovery_pct": round(100.0 * hq_gain / known_gain, 1),
            "paired_hqwm_vs_markovian_mpc": paired_stat_summary(
                mpc_hq["per_case_true_yield"], mpc_mk["per_case_true_yield"], higher_is_better=True
            ),
            "paired_hqwm_vs_gru_mpc": paired_stat_summary(
                mpc_hq["per_case_true_yield"], mpc_gru["per_case_true_yield"], higher_is_better=True
            ),
            "paired_hqwm_vs_prior": paired_stat_summary(
                mpc_hq["per_case_true_yield"], y_prior, higher_is_better=True
            ),
        }
        print(
            f"    Zero={y_zero_m.mean():.4f} | PriorOL={y_prior.mean():.4f} | KnownBath={y_known.mean():.4f}\n"
            f"    HQWM_MPC={mpc_hq['true_yield_mean']:.4f} (eta_mae={mpc_hq['assimilated_eta_mae']:.3f}, rec={100.0*hq_gain/known_gain:.1f}%) | "
            f"Markovian_MPC={mpc_mk['true_yield_mean']:.4f} | GRU_MPC={mpc_gru['true_yield_mean']:.4f}",
            flush=True,
        )

    return res


def main():
    os.environ["OMP_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    t0 = time.time()
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Running Experiment 3 on {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)

    all_out = {"device": str(device), "results": {}}
    all_out["results"]["N=4"] = run_exp3_for_n(4, device, n_seeds=5, n_cases=32, run_mpc=True)
    (out_dir / "exp3_control_and_mpc.json").write_text(json.dumps(all_out, indent=2) + "\n")

    all_out["results"]["N=6"] = run_exp3_for_n(6, device, n_seeds=5, n_cases=32, run_mpc=True)
    all_out["total_wall_seconds"] = round(time.time() - t0, 2)
    out_path = out_dir / "exp3_control_and_mpc.json"
    out_path.write_text(json.dumps(all_out, indent=2) + "\n")
    print(f"\nExperiment 3 finished in {all_out['total_wall_seconds']:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()

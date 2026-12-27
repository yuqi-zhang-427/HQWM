"""Experiment 2 (Fig. 3): Narrow 3-Basis Interface and Finite-Shot 4D-Var Environment Assimilation.

- Exp 2A (N = 2 and N = 4, 5 seeds):
  Narrow 3-basis HQWM (5N-2 obs from 3 global Pauli bases) vs Full 3^N-basis tomography HQWM_FullTomo.
- Exp 2B (N = 4 and N = 6, 5 seeds):
  Online 4D-Var assimilation of 48 unknown baths spanning weak-to-strong memory (lam in [0.55, 1.45],
  eta in [0.65, 0.99], p_th in [0.02, 0.12]) from a fixed Markovian prior across k = 0, 2, 4, 6, 8
  observed steps under noiseless (inf) and realistic finite-shot 3-basis sampling (1024 and 4096
  shots/basis; total 3*S shots/step independent of N), scored on identical future horizon t = 8..16
  and hidden bath parameter recovery MAE & correlation (lam, eta).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
import numpy as np
import torch

from hqwm.physics.spin_boson_chain import (
    generate_benchmark_a_splits,
    sample_sys_and_bath_params,
    sample_control_pulses,
    sample_init_angles,
    angles_to_rho,
)
from hqwm.physics.shot_and_noise import sample_3basis_observables_from_rho
from hqwm.models.hqwm import HQWM
from hqwm.models.classical_wms import LocalClassicalGRU
from hqwm.algorithms.training import train_world_model, evaluate_world_model, paired_stat_summary
from hqwm.algorithms.assimilate_4dvar import assimilate_4dvar_batch


def run_exp2a_interface(device: torch.device, n_seeds: int = 5) -> dict:
    print("\n==================== EXP 2A: NARROW 3-BASIS vs FULL TOMOGRAPHY (N = 2, 4) ====================", flush=True)
    out = {}
    for n_sys in (2, 4):
        sim, splits, _ = generate_benchmark_a_splits(n_sys=n_sys, device=str(device), t_steps=16, include_long_horizon=False)
        res_n = {"n_local_obs": sim.n_local_obs, "narrow_bases": 3, "full_tomo_bases": 3 ** n_sys}
        for label, full_t in [("HQWM_Narrow3Basis", False), ("HQWM_FullTomo", True)]:
            up_m, ood_m = [], []
            for sd in range(n_seeds):
                mdl = HQWM(n_sys, hidden_dim=80, entangled=True, use_bath_wm=True, reservoir_mode="dynamic_nb", full_tomo_input=full_t)
                mdl, info = train_world_model(mdl, "rho", splits, device, epochs=200, batch_size=256, lr=7e-3, reg_delta_mem=2e-3, seed=sd)
                up_m.append(evaluate_world_model(mdl, "rho", splits["test_unseen_pulse"], device, batch_size=64)["obs_mae"])
                ood_m.append(evaluate_world_model(mdl, "rho", splits["test_ood_bath"], device, batch_size=64)["obs_mae"])
            res_n[label] = {
                "n_params": info["n_params"],
                "unseen_pulse_mae_mean": round(float(np.mean(up_m)), 4),
                "unseen_pulse_mae_std": round(float(np.std(up_m)), 4),
                "ood_bath_mae_mean": round(float(np.mean(ood_m)), 4),
                "ood_bath_mae_std": round(float(np.std(ood_m)), 4),
            }
            print(
                f"  [N={n_sys}] {label:20s} | params={info['n_params']:6d} | "
                f"UP={np.mean(up_m):.4f}+-{np.std(up_m):.4f} | OOD={np.mean(ood_m):.4f}+-{np.std(ood_m):.4f}",
                flush=True,
            )
        out[f"N={n_sys}"] = res_n
    return out


def sample_diverse_unknown_baths(n_sys: int, n_trajs: int = 48, t_steps: int = 16, dt: float = 0.25, seed: int = 7700):
    """Sample diverse unknown baths spanning Markovian-to-strongly-non-Markovian regimes."""
    rng = np.random.default_rng(seed + n_sys)
    lam = rng.uniform(0.55, 1.45, n_trajs).astype(np.float32)
    eta = rng.uniform(0.65, 0.99, n_trajs).astype(np.float32)
    gamma = (-np.log(eta) / dt).astype(np.float32)
    p_th = rng.uniform(0.02, 0.12, n_trajs).astype(np.float32)
    baths = torch.from_numpy(np.stack([lam, gamma, p_th], axis=-1))
    sys_p, _ = sample_sys_and_bath_params(n_trajs, "test_ood_bath", seed=seed + 100 + n_sys)
    ctrls = sample_control_pulses(n_trajs, t_steps, "unseen_pulse", seed=seed + 200 + n_sys)
    angles = sample_init_angles(n_sys, n_trajs, seed=seed + 300 + n_sys, multi_excitation=True)
    return sys_p, baths, ctrls, angles


def run_exp2b_4dvar(n_sys: int, device: torch.device, n_seeds: int = 5) -> dict:
    print(f"\n==================== EXP 2B: FINITE-SHOT 4D-VAR ASSIMILATION (N = {n_sys}) ====================", flush=True)
    sim, splits, _ = generate_benchmark_a_splits(n_sys=n_sys, device=str(device), t_steps=16, include_long_horizon=False)
    n_trajs = 48
    sys_cpu, bath_cpu, ctrl_cpu, ang_cpu = sample_diverse_unknown_baths(n_sys, n_trajs=n_trajs, t_steps=16, dt=0.25)

    # Simulate exact full rho on the 48 diverse unknown baths so we can draw genuine multinomial 3-basis bitstrings
    rhos_chunks, obs_chunks = [], []
    for s in range(0, n_trajs, 16):
        e = min(n_trajs, s + 16)
        rho0 = angles_to_rho(ang_cpu[s:e].to(device))
        r = sim.simulate_batch(sys_cpu[s:e], bath_cpu[s:e], ctrl_cpu[s:e], rho0, dt=0.25, return_full_rho=True)
        rhos_chunks.append(r["rho"].cpu())
        obs_chunks.append(r["obs"].cpu())
    rhos_eval = torch.cat(rhos_chunks, dim=0)
    obs_true_cpu = torch.cat(obs_chunks, dim=0)

    shot_budgets = [None, 4096, 1024]
    obs_by_shots = {}
    for sh in shot_budgets:
        key = "inf" if sh is None else str(sh)
        if sh is None:
            obs_by_shots[key] = obs_true_cpu.to(device)
        else:
            meas = torch.zeros_like(obs_true_cpu)
            for t in range(rhos_eval.shape[1]):
                meas[:, t, :] = sample_3basis_observables_from_rho(
                    rhos_eval[:, t].to(device), n_sys, shots_per_basis=sh, seed=4200 + 100 * n_sys + sh + t
                ).cpu()
            obs_by_shots[key] = meas.to(device)

    epochs = 200 if n_sys == 4 else 160
    bs = 256
    model_specs = [
        ("HQWM", "rho", lambda: HQWM(n_sys, hidden_dim=80, entangled=True, use_bath_wm=True, reservoir_mode="dynamic_nb")),
        ("MarkovianQWM", "rho", lambda: HQWM(n_sys, hidden_dim=80, entangled=True, use_bath_wm=False, reservoir_mode="static_kms")),
        ("SeparableQWM", "rho", lambda: HQWM(n_sys, hidden_dim=80, entangled=False, use_bath_wm=True, reservoir_mode="dynamic_nb")),
        ("LocalClassicalGRU", "local", lambda: LocalClassicalGRU(sim.n_local_obs, hidden_dim=84)),
    ]

    trained = {}
    for name, mkind, ctor in model_specs:
        mdls = []
        for sd in range(n_seeds):
            m = ctor()
            reg_w = 2e-3 if name in ("HQWM", "SeparableQWM") else 0.0
            m, _ = train_world_model(m, mkind, splits, device, epochs=epochs, batch_size=bs, lr=7e-3, reg_delta_mem=reg_w, seed=sd)
            mdls.append(m)
        trained[name] = (mkind, mdls)
        print(f"  Trained {name:20s} ({n_seeds} seeds) for N={n_sys} 4D-Var", flush=True)

    sys_d = sys_cpu.to(device)
    bath_d = bath_cpu.to(device)
    ctrl_d = ctrl_cpu.to(device)
    ang_d = ang_cpu.to(device)
    obs_true_d = obs_true_cpu.to(device)

    ks = (0, 2, 4, 6, 8)
    eval_start = 8
    res = {
        "n_sys": n_sys,
        "n_unknown_baths": n_trajs,
        "bath_range": {"lam": [0.55, 1.45], "eta": [0.65, 0.99], "p_th": [0.02, 0.12]},
        "eval_future_window": f"t={eval_start}..16",
        "by_shots": {},
    }

    for skey, obs_m in obs_by_shots.items():
        s_out = {
            "models": {},
            "paired_stats_k8_vs_hqwm": {"future_mae": {}, "lam_err": {}, "eta_err": {}},
        }
        k8_fut_store, k8_lam_store, k8_eta_store = {}, {}, {}
        print(f"\n  --- Shots/basis = {skey} (total shots/step = {skey if skey == 'inf' else 3 * int(skey)}) ---", flush=True)
        for name, (mkind, mdls) in trained.items():
            m_out = {}
            for k in ks:
                runs = [
                    assimilate_4dvar_batch(
                        m, mkind, ang_d, obs_m, obs_true_d, sys_d, bath_d, ctrl_d,
                        k_assim=k, eval_start=eval_start, n_opt_steps=80,
                    )
                    for m in mdls
                ]
                b_ens = torch.stack([r["b_hat"] for r in runs], dim=0).mean(dim=0)
                eta_ens = torch.exp(-b_ens[:, 1] * 0.25)
                eta_true = torch.exp(-bath_cpu[:, 1] * 0.25)
                ens_lam_mae = float(torch.abs(b_ens[:, 0] - bath_cpu[:, 0]).mean().item())
                ens_eta_mae = float(torch.abs(eta_ens - eta_true).mean().item())
                ens_lam_r = float(np.corrcoef(bath_cpu[:, 0].numpy(), b_ens[:, 0].numpy())[0, 1]) if k > 0 else 0.0
                ens_eta_r = float(np.corrcoef(eta_true.numpy(), eta_ens.numpy())[0, 1]) if k > 0 else 0.0

                m_out[f"k={k}"] = {
                    "future_mae_mean": round(float(np.mean([r["future_mae"] for r in runs])), 4),
                    "future_mae_std": round(float(np.std([r["future_mae"] for r in runs])), 4),
                    "lam_mae_mean": round(float(np.mean([r["lam_mae"] for r in runs])), 4),
                    "eta_mae_mean": round(float(np.mean([r["eta_mae"] for r in runs])), 4),
                    "pth_mae_mean": round(float(np.mean([r["pth_mae"] for r in runs])), 4),
                    "lam_corr_r_mean": round(float(np.mean([r["lam_corr_r"] for r in runs])), 4),
                    "eta_corr_r_mean": round(float(np.mean([r["eta_corr_r"] for r in runs])), 4),
                    "ens_lam_mae": round(ens_lam_mae, 4),
                    "ens_eta_mae": round(ens_eta_mae, 4),
                    "ens_lam_r": round(ens_lam_r, 4),
                    "ens_eta_r": round(ens_eta_r, 4),
                }
                if k == 8:
                    k8_fut_store[name] = np.mean([r["per_traj_future_mae"] for r in runs], axis=0).tolist()
                    k8_lam_store[name] = np.mean([r["per_traj_lam_err"] for r in runs], axis=0).tolist()
                    k8_eta_store[name] = np.mean([r["per_traj_eta_err"] for r in runs], axis=0).tolist()
                    if n_sys == 4 and skey == "4096" and name in ("HQWM", "MarkovianQWM"):
                        res.setdefault("calibration_scatter_4096_k8", {})[name] = {
                            "lam_true": [round(float(x), 5) for x in bath_cpu[:, 0].numpy()],
                            "lam_hat_ens": [round(float(x), 5) for x in b_ens[:, 0].numpy()],
                            "eta_true": [round(float(x), 5) for x in eta_true.numpy()],
                            "eta_hat_ens": [round(float(x), 5) for x in eta_ens.numpy()],
                            "ens_lam_mae": round(ens_lam_mae, 4),
                            "ens_lam_r": round(ens_lam_r, 4),
                            "ens_eta_mae": round(ens_eta_mae, 4),
                            "ens_eta_r": round(ens_eta_r, 4),
                        }

            k0 = m_out["k=0"]["future_mae_mean"]
            k8 = m_out["k=8"]["future_mae_mean"]
            m_out["drop_pct_k0_to_k8"] = round(100.0 * (k0 - k8) / max(1e-6, k0), 2)
            s_out["models"][name] = m_out
            curve = {f"k={k}": m_out[f"k={k}"]["future_mae_mean"] for k in ks}
            print(
                f"    {name:20s} | {curve} (drop={m_out['drop_pct_k0_to_k8']:+.1f}%) | "
                f"k=8 lam={m_out['k=8']['lam_mae_mean']:.3f} (r={m_out['k=8']['ens_lam_r']:.2f}), "
                f"eta={m_out['k=8']['eta_mae_mean']:.3f} (r={m_out['k=8']['ens_eta_r']:.2f})",
                flush=True,
            )

        for bname in k8_fut_store:
            if bname != "HQWM":
                s_out["paired_stats_k8_vs_hqwm"]["future_mae"][bname] = paired_stat_summary(
                    k8_fut_store["HQWM"], k8_fut_store[bname], higher_is_better=False
                )
                s_out["paired_stats_k8_vs_hqwm"]["lam_err"][bname] = paired_stat_summary(
                    k8_lam_store["HQWM"], k8_lam_store[bname], higher_is_better=False
                )
                s_out["paired_stats_k8_vs_hqwm"]["eta_err"][bname] = paired_stat_summary(
                    k8_eta_store["HQWM"], k8_eta_store[bname], higher_is_better=False
                )
        res["by_shots"][skey] = s_out
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse-exp2a", action="store_true", help="Reuse archived exp2a_interface_compression if present.")
    args = parser.parse_args()

    os.environ["OMP_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    t0 = time.time()
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Running Experiment 2 on {device}", flush=True)

    out_path = out_dir / "exp2_interface_and_4dvar.json"
    all_out = {"device": str(device), "exp2a_interface_compression": {}, "exp2b_finite_shot_4dvar": {}}

    if args.reuse_exp2a and out_path.exists():
        prev = json.loads(out_path.read_text())
        if prev.get("exp2a_interface_compression"):
            all_out["exp2a_interface_compression"] = prev["exp2a_interface_compression"]
            print("Reused archived exp2a_interface_compression.", flush=True)
    if not all_out["exp2a_interface_compression"]:
        all_out["exp2a_interface_compression"] = run_exp2a_interface(device, n_seeds=5)
        out_path.write_text(json.dumps(all_out, indent=2) + "\n")

    for n_sys in (4, 6):
        all_out["exp2b_finite_shot_4dvar"][f"N={n_sys}"] = run_exp2b_4dvar(n_sys, device, n_seeds=5)
        out_path.write_text(json.dumps(all_out, indent=2) + "\n")

    all_out["total_wall_seconds"] = round(time.time() - t0, 2)
    out_path.write_text(json.dumps(all_out, indent=2) + "\n")
    print(f"\nExperiment 2 finished in {all_out['total_wall_seconds']:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()

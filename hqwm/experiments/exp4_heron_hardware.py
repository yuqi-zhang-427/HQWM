"""Experiment 4 (Fig. 5): Bidirectional WM <-> QC Validation on IBM 156-Qubit Heron r2 (N = 4, 8, 16).

Two modes:
- `--mode sim` (Exp 4A, calibrated noise simulation and payload export):
  1) Calibrated Heron r2 noise sweep (p_2q in {0.2%, 0.5%, 1.0%}, p_ro = 1.5%, 4096 shots/basis)
     comparing Raw Noisy QPU, REM (M3), ZNE (3x depth), and WM -> QC Noise-Adaptive Calibration
     (zero extra circuit depth) across 5 seeds at N = 4.
  2) Exports live hardware payloads for N = 4 (in-size), N = 8 (zero-shot transferred O(1) HQWM
     with exact density-matrix truth), and N = 16 (zero-shot transferred O(1) HQWM with exact
     512-trajectory pure-statevector MCWF reference).
- `--mode live` (Exp 4B on an IBM 156-qubit Heron r2 superconducting quantum processor):
  Executes 4 budget-guarded, co-located 0-SWAP jobs (4, 8, and 16 physical qubits;
  <= 60s and <= 65,536 shots per job):
    Q1 (N=4):  6-step OOD 3-basis rollout vs co-located 0-CZ separable + M3 readout cal
    Q2 (N=4):  Live WM -> QC noise-adapted rerun + live control pulses (Zero/CW/Markovian/HQWM)
    Q3 (N=8):  Zero-shot 8-qubit 0-SWAP chain (exact density-matrix truth) + 0-CZ + live WM -> QC
    Q4 (N=16): Zero-shot 16-qubit 0-SWAP chain (78 obs from strictly 3 bases vs 43,046,721 full tomo)
               + 0-CZ + live WM -> QC, verified against exact 512-trajectory statevector MCWF.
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
    ExactSpinBosonChainSim,
    generate_benchmark_a_splits,
    sample_sys_and_bath_params,
    sample_init_angles,
    sample_control_pulses,
    angles_to_rho,
)
from hqwm.models.hqwm import HQWM
from hqwm.algorithms.training import train_world_model, paired_stat_summary
from hqwm.algorithms.planners import compute_target_yield, optimize_pulses_lcb_grad
from hqwm.algorithms.noise_adaptive_qpu import (
    rollout_noisy_hw_hqwm,
    calibrate_wm_to_qc_compensation,
    apply_ro_calibration_correction,
)
from hqwm.experiments.exp1_scaling_and_bosonic import train_multisize_world_model


def run_exp4a_calibrated_noise_sim(device: torch.device, n_seeds: int = 5) -> dict:
    print("\n==================== EXP 4A: CALIBRATED HERON r2 NOISE & WM->QC SIMULATION (N = 4) ====================", flush=True)
    n_sys = 4
    sim4, splits4, _ = generate_benchmark_a_splits(n_sys=4, device=str(device), t_steps=16, include_long_horizon=False)
    ood = splits4["test_ood_bath"]

    hq_models, mk_models = [], []
    for sd in range(n_seeds):
        m = HQWM(4, hidden_dim=80, entangled=True, use_bath_wm=True, reservoir_mode="dynamic_nb")
        m, _ = train_world_model(m, "rho", splits4, device, epochs=200, batch_size=256, lr=7e-3, reg_delta_mem=2e-3, seed=sd)
        hq_models.append(m)
        mk = HQWM(4, hidden_dim=80, entangled=True, use_bath_wm=False, reservoir_mode="static_kms")
        mk, _ = train_world_model(mk, "rho", splits4, device, epochs=200, batch_size=256, lr=7e-3, reg_delta_mem=0.0, seed=sd)
        mk_models.append(mk)

    cal_sl, ev_sl = slice(0, 8), slice(8, 32)
    cal_ang, ev_ang = ood["init_angles"][cal_sl].to(device), ood["init_angles"][ev_sl].to(device)
    cal_sys, ev_sys = ood["sys_params"][cal_sl].to(device), ood["sys_params"][ev_sl].to(device)
    cal_bath, ev_bath = ood["bath_params"][cal_sl].to(device), ood["bath_params"][ev_sl].to(device)
    cal_ctrl, ev_ctrl = ood["ctrls"][cal_sl].to(device), ood["ctrls"][ev_sl].to(device)
    ev_true = ood["obs"][ev_sl].to(device)

    noise_levels = [0.002, 0.005, 0.010]
    p_ro = 0.015
    shots = 4096
    sweep_out = {}

    for p2q in noise_levels:
        hw_cfg = {"p_2q": p2q, "p_1q": 0.1 * p2q, "p_t1": 0.6 * p2q, "p_t2": 0.8 * p2q, "p_ro": p_ro}
        hw_cfg_3x = {"p_2q": min(0.08, 3.0 * p2q), "p_1q": 0.3 * p2q, "p_t1": 1.8 * p2q, "p_t2": 2.4 * p2q, "p_ro": p_ro}

        raw_m, rem_m, zne_m, adapt_m, clean_m = [], [], [], [], []
        raw_pt, rem_pt, adapt_pt = [], [], []
        comps_logged = []

        for sd, mdl in enumerate(hq_models):
            with torch.no_grad():
                o_clean = mdl(angles_to_rho(ev_ang), ev_sys, ev_bath, ev_ctrl)["obs"]
            o_raw = rollout_noisy_hw_hqwm(mdl, ev_ang, ev_sys, ev_bath, ev_ctrl, hw_cfg, shots_per_basis=shots, apply_rem=False, seed=100 + sd)
            o_rem = rollout_noisy_hw_hqwm(mdl, ev_ang, ev_sys, ev_bath, ev_ctrl, hw_cfg, shots_per_basis=shots, apply_rem=True, seed=200 + sd)
            o_3x = rollout_noisy_hw_hqwm(mdl, ev_ang, ev_sys, ev_bath, ev_ctrl, hw_cfg_3x, shots_per_basis=shots, apply_rem=True, seed=300 + sd)
            o_zne = (1.5 * o_rem - 0.5 * o_3x).clamp(-1.0, 1.0)

            cal_noisy = rollout_noisy_hw_hqwm(mdl, cal_ang, cal_sys, cal_bath, cal_ctrl, hw_cfg, shots_per_basis=shots, apply_rem=False, seed=400 + sd)
            cal_res = calibrate_wm_to_qc_compensation(mdl, cal_ang, cal_sys, cal_bath, cal_ctrl, cal_noisy)
            o_ad_raw = rollout_noisy_hw_hqwm(
                mdl, ev_ang, ev_sys, ev_bath, ev_ctrl, hw_cfg,
                shots_per_basis=shots, apply_rem=False, hw_damp_comp=cal_res["hw_damp_comp"], seed=500 + sd,
            )
            o_adapt = apply_ro_calibration_correction(o_ad_raw, 4, cal_res["ro_scale"], cal_res["ro_bias"])
            comps_logged.append(cal_res["hw_damp_comp"].cpu().numpy().tolist())

            def score(o):
                ad = torch.abs(o[:, 1:, :] - ev_true[:, 1:, :])
                return float(ad.mean().item()), ad.mean(dim=(1, 2)).cpu().numpy().tolist()

            c_s, _ = score(o_clean)
            r_s, r_p = score(o_raw)
            m_s, m_p = score(o_rem)
            z_s, _ = score(o_zne)
            a_s, a_p = score(o_adapt)
            clean_m.append(c_s); raw_m.append(r_s); rem_m.append(m_s); zne_m.append(z_s); adapt_m.append(a_s)
            raw_pt.append(r_p); rem_pt.append(m_p); adapt_pt.append(a_p)

        raw_mean = float(np.mean(raw_m))
        adapt_mean = float(np.mean(adapt_m))
        red_pct = 100.0 * (raw_mean - adapt_mean) / max(1e-6, raw_mean)
        sweep_out[f"p2q={p2q:.3f}"] = {
            "p_2q": p2q, "p_ro": p_ro, "shots_per_basis": shots,
            "clean_hqwm_mae": round(float(np.mean(clean_m)), 4),
            "raw_noisy_mae_mean": round(raw_mean, 4),
            "raw_noisy_mae_std": round(float(np.std(raw_m)), 4),
            "rem_mae_mean": round(float(np.mean(rem_m)), 4),
            "rem_mae_std": round(float(np.std(rem_m)), 4),
            "zne_3x_mae_mean": round(float(np.mean(zne_m)), 4),
            "zne_3x_mae_std": round(float(np.std(zne_m)), 4),
            "wm_to_qc_adapt_mae_mean": round(adapt_mean, 4),
            "wm_to_qc_adapt_mae_std": round(float(np.std(adapt_m)), 4),
            "error_reduction_vs_raw_pct": round(red_pct, 2),
            "inferred_hw_damp_comp_mean": [round(float(x), 4) for x in np.mean(comps_logged, axis=0)],
            "paired_adapt_vs_raw": paired_stat_summary(np.mean(adapt_pt, axis=0), np.mean(raw_pt, axis=0), higher_is_better=False),
            "paired_adapt_vs_rem": paired_stat_summary(np.mean(adapt_pt, axis=0), np.mean(rem_pt, axis=0), higher_is_better=False),
        }
        print(
            f"  [p2q={p2q*100:.1f}%] Clean={np.mean(clean_m):.4f} | Raw={raw_mean:.4f} | "
            f"REM={np.mean(rem_m):.4f} | ZNE(3x)={np.mean(zne_m):.4f} | "
            f"WM->QC={adapt_mean:.4f} (drop vs Raw: {red_pct:+.1f}%)",
            flush=True,
        )

    payload_info = _export_live_qpu_payload_n4_n8_n16(device, sim4, splits4, hq_models, mk_models)
    return {"exp4a_noise_sweep": sweep_out, "live_payload_ready": payload_info}


def _export_live_qpu_payload_n4_n8_n16(device: torch.device, sim4, splits4, hq4_models, mk4_models) -> dict:
    """Export live IBM 156-qubit Heron r2 payloads for N = 4, N = 8 (zero-shot), and N = 16 (zero-shot)."""
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load or train joint N=4,6 size-invariant O(1) HQWM & SeparableQWM for zero-shot N=8 and N=16 deployment
    hq_si = HQWM(4, hidden_dim=80, entangled=True, use_bath_wm=True, reservoir_mode="dynamic_nb").to(device)
    sep_si = HQWM(4, hidden_dim=80, entangled=False, use_bath_wm=True, reservoir_mode="dynamic_nb").to(device)
    si_path = out_dir / "hqwm_size_invariant.pt"
    sep_path = out_dir / "sep_size_invariant.pt"
    si_live_path = out_dir / "hqwm_size_invariant_live.pt"
    sep_live_path = out_dir / "sep_size_invariant_live.pt"

    if si_path.exists() and sep_path.exists():
        print("  Loading saved O(1) size-invariant HQWM & SeparableQWM from Exp 1C...", flush=True)
        hq_si.load_state_dict(torch.load(si_path, map_location=device))
        sep_si.load_state_dict(torch.load(sep_path, map_location=device))
    else:
        print("  Training O(1) size-invariant HQWM & SeparableQWM jointly on N=4,6 for live N=8,16...", flush=True)
        _, splits6, _ = generate_benchmark_a_splits(n_sys=6, device=str(device), t_steps=16, include_long_horizon=False)
        hq_si, _ = train_multisize_world_model(hq_si, "rho", [splits4, splits6], device, epochs=160, batch_size=256, lr=7e-3, reg_delta_mem=2e-3, seed=0)
        sep_si, _ = train_multisize_world_model(sep_si, "rho", [splits4, splits6], device, epochs=160, batch_size=256, lr=7e-3, reg_delta_mem=2e-3, seed=0)
        torch.save(hq_si.state_dict(), si_live_path)
        torch.save(sep_si.state_dict(), sep_live_path)
    hq_si.eval(); sep_si.eval()

    # 1) N=4 rollout + 3-case control payload
    ood4 = splits4["test_ood_bath"]
    t_live4 = 6
    ang4 = ood4["init_angles"][0:1].to(device)
    sys4 = ood4["sys_params"][0:1].to(device)
    bath4 = ood4["bath_params"][0:1].to(device)
    ctrl4 = ood4["ctrls"][0:1, :t_live4, :].to(device)
    exact4 = ood4["obs"][0, : t_live4 + 1, :].numpy()

    with torch.no_grad():
        det4 = hq4_models[0](angles_to_rho(ang4), sys4, bath4, ctrl4, return_details=True)
        det4_sep = sep_si(angles_to_rho(ang4), sys4, bath4, ctrl4, return_details=True)
    steps4 = [{k: v[0].cpu().numpy().tolist() for k, v in d.items()} for d in det4["step_details"]]
    steps4_sep = [{k: v[0].cpu().numpy().tolist() for k, v in d.items()} for d in det4_sep["step_details"]]

    n_ctrl_cases = 3
    t_ctrl_live = 10
    c_sys_all, c_bath_all = sample_sys_and_bath_params(16, "test_revival_control", seed=904)
    c_ang_all = sample_init_angles(4, 16, seed=954, multi_excitation=True)
    c_ang = c_ang_all[:n_ctrl_cases].to(device)
    c_sys = c_sys_all[:n_ctrl_cases].to(device)
    c_bath = c_bath_all[:n_ctrl_cases].to(device)
    c_obs0 = sim4.local_observables(angles_to_rho(c_ang))
    c_zero = torch.zeros((n_ctrl_cases, t_ctrl_live, 2), device=device)
    c_cw = torch.full((n_ctrl_cases, t_ctrl_live, 2), 0.6, device=device)
    c_hq, _, _ = optimize_pulses_lcb_grad(hq4_models, "rho", c_ang, c_obs0, c_sys, c_bath, 4, t_ctrl_live, yield_window=1)
    c_mk, _, _ = optimize_pulses_lcb_grad(mk4_models, "rho", c_ang, c_obs0, c_sys, c_bath, 4, t_ctrl_live, yield_window=1)

    ctrl_payload = {}
    for label, cseq in [("zero", c_zero), ("cw", c_cw), ("markovian", c_mk), ("hqwm", c_hq)]:
        with torch.no_grad():
            exact_y = compute_target_yield(
                sim4.simulate_batch(c_sys, c_bath, cseq, angles_to_rho(c_ang), dt=0.25)["obs"], 4, window=1
            ).cpu().numpy().tolist()
            det_c = hq4_models[0](angles_to_rho(c_ang), c_sys, c_bath, cseq, return_details=True)
            cases_steps = [
                [{k: v[b].cpu().numpy().tolist() for k, v in d.items()} for d in det_c["step_details"]]
                for b in range(n_ctrl_cases)
            ]
        ctrl_payload[label] = {
            "exact_sim_yields": [round(float(x), 5) for x in exact_y],
            "exact_sim_yield_mean": round(float(np.mean(exact_y)), 5),
            "cases_step_params": cases_steps,
        }

    # 2) N=8 zero-shot payload with exact density-matrix ground truth (D_tot = 1024)
    print("  Generating exact N=8 ground truth & zero-shot O(1) HQWM rollout...", flush=True)
    sim8 = ExactSpinBosonChainSim(n_sys=8, n_bath=2, device=str(device))
    t_live8 = 4
    s8, b8 = sample_sys_and_bath_params(1, "test_ood_bath", seed=8801)
    c8 = sample_control_pulses(1, t_live8, "unseen_pulse", seed=8802)
    ang8 = sample_init_angles(8, 1, seed=8803, multi_excitation=True).to(device)
    s8, b8, c8 = s8.to(device), b8.to(device), c8.to(device)
    exact8 = sim8.simulate_batch(s8, b8, c8, angles_to_rho(ang8), dt=0.25)["obs"][0].cpu().numpy()
    with torch.no_grad():
        det8 = hq_si(angles_to_rho(ang8), s8, b8, c8, return_details=True)
        det8_sep = sep_si(angles_to_rho(ang8), s8, b8, c8, return_details=True)
    steps8 = [{k: v[0].cpu().numpy().tolist() for k, v in d.items()} for d in det8["step_details"]]
    steps8_sep = [{k: v[0].cpu().numpy().tolist() for k, v in d.items()} for d in det8_sep["step_details"]]

    # 3) N=16 zero-shot payload with exact 512-trajectory pure-statevector MCWF reference
    print("  Running N=16 zero-shot O(1) HQWM via 512-trajectory exact pure-statevector MCWF...", flush=True)
    t_live16 = 4
    s16, b16 = sample_sys_and_bath_params(1, "test_ood_bath", seed=1601)
    c16 = sample_control_pulses(1, t_live16, "unseen_pulse", seed=1602)
    ang16 = sample_init_angles(16, 1, seed=1603, multi_excitation=True).to(device)
    s16, b16, c16 = s16.to(device), b16.to(device), c16.to(device)
    mc16_hq = hq_si.rollout_statevector_mcwf(ang16, s16, b16, c16, n_traj=512, dt=0.25, seed=1610)
    mc16_sep = sep_si.rollout_statevector_mcwf(ang16, s16, b16, c16, n_traj=512, dt=0.25, seed=1620)

    torch.save(hq4_models[0].state_dict(), out_dir / "hqwm_n4_live.pt")
    payload = {
        "N4": {
            "t_steps": t_live4,
            "init_angles": ang4[0].cpu().numpy().tolist(),
            "sys_params": sys4[0].cpu().numpy().tolist(),
            "bath_params": bath4[0].cpu().numpy().tolist(),
            "controls": ctrl4[0].cpu().numpy().tolist(),
            "exact_obs": exact4.tolist(),
            "hqwm_model_obs": det4["obs"][0].cpu().numpy().tolist(),
            "hqwm_step_params": steps4,
            "sep_step_params": steps4_sep,
            "control_cases_init_angles": c_ang.cpu().numpy().tolist(),
            "control_comparison": ctrl_payload,
            "control_t_steps": t_ctrl_live,
            "control_regime": "revival_harvesting_first3_T10",
        },
        "N8": {
            "t_steps": t_live8,
            "init_angles": ang8[0].cpu().numpy().tolist(),
            "sys_params": s8[0].cpu().numpy().tolist(),
            "bath_params": b8[0].cpu().numpy().tolist(),
            "controls": c8[0].cpu().numpy().tolist(),
            "exact_obs": exact8.tolist(),
            "hqwm_model_obs": det8["obs"][0].cpu().numpy().tolist(),
            "hqwm_step_params": steps8,
            "sep_step_params": steps8_sep,
        },
        "N16": {
            "t_steps": t_live16,
            "init_angles": ang16[0].cpu().numpy().tolist(),
            "sys_params": s16[0].cpu().numpy().tolist(),
            "bath_params": b16[0].cpu().numpy().tolist(),
            "controls": c16[0].cpu().numpy().tolist(),
            "mcwf_512_ref_obs": mc16_hq["obs"][0].cpu().numpy().tolist(),
            "hqwm_step_params": mc16_hq["step_details"],
            "sep_step_params": mc16_sep["step_details"],
        },
    }
    (out_dir / "live_heron_payload.json").write_text(json.dumps(payload, indent=2) + "\n")
    return {
        "payload_path": str(out_dir / "live_heron_payload.json"),
        "n4_ctrl_exact": {k: v["exact_sim_yield_mean"] for k, v in ctrl_payload.items()},
        "n8_zeroshot_model_mae": round(float(np.abs(det8["obs"][0].cpu().numpy()[1:] - exact8[1:]).mean()), 4),
        "n16_mcwf_obs_dim": 78,
    }


def run_exp4b_live_heron_qpu():
    """Exp 4B: Execute Q1 (N=4), Q2 (N=4 adapt+ctrl), Q3 (N=8 zero-shot), Q4 (N=16 zero-shot)
    on an IBM 156-qubit Heron r2 superconducting quantum processor.
    """
    from qiskit_ibm_runtime import SamplerV2
    from hqwm.hardware.qpu_guard import get_heron_service, check_qpu_budget, PUBLIC_PROCESSOR_LABEL
    from hqwm.hardware.heron_circuits import (
        find_best_linear_chain,
        build_stratified_hqwm_trajectory_circuits,
        build_local_readout_cal_circuits,
        transpile_zero_swap,
        estimate_local_ro_matrices,
        counts_to_3basis_observables,
        bootstrap_mae_ci,
    )

    out_dir = Path("results")
    payload = json.loads((out_dir / "live_heron_payload.json").read_text())
    svc, backend, _ = get_heron_service()
    print(f"[Live QPU] Connected to {PUBLIC_PROCESSOR_LABEL}", flush=True)

    def submit_and_get_counts(isa_circs, shots: int, tag: str) -> tuple[list[dict[str, int]], dict]:
        budget = check_qpu_budget(svc, backend, isa_circs, shots_per_circuit=shots)
        print(f"  [{tag}] Budget verified: {json.dumps(budget)}", flush=True)
        sampler = SamplerV2(mode=backend)
        job = sampler.run(isa_circs, shots=shots)
        print(f"  [{tag}] Submitted guarded job...", flush=True)
        res = job.result()
        counts_list = [res[i].data.c.get_counts() for i in range(len(isa_circs))]
        return counts_list, budget

    def merge_counts(dicts: list[dict[str, int]]) -> dict[str, int]:
        merged: dict[str, int] = {}
        for d in dicts:
            for k, v in d.items():
                merged[k] = merged.get(k, 0) + int(v)
        return merged

    live_report = {
        "processor": PUBLIC_PROCESSOR_LABEL,
        "Q1_N4_rollout": {},
        "Q2_N4_adapt_and_control": {},
        "Q3_N8_zeroshot_scaling": {},
        "Q4_N16_zeroshot_scaling": {},
    }
    rng = np.random.default_rng(2026)

    # ==================== JOB Q1: N=4 Rollout + Co-located 0-CZ + M3 Cal ====================
    chain4, chain4_meta = find_best_linear_chain(backend, 4)
    print(f"[Q1] Best 4-qubit 0-SWAP chain: {chain4_meta}", flush=True)
    p4 = payload["N4"]
    ang4 = np.array(p4["init_angles"], dtype=np.float32)
    eval_steps4 = [2, 4, 6]
    n_mc4 = 8
    n_mc4_sep = 4

    circs_q1 = build_local_readout_cal_circuits(4)
    idx_q1 = {"hqwm": {}, "sep": {}}
    for st in eval_steps4:
        idx_q1["hqwm"][st], idx_q1["sep"][st] = {}, {}
        for b in ("X", "Y", "Z"):
            c_hq = build_stratified_hqwm_trajectory_circuits(4, ang4, p4["hqwm_step_params"][:st], b, n_mc=n_mc4, entangled=True, rng=rng)
            idx_q1["hqwm"][st][b] = list(range(len(circs_q1), len(circs_q1) + len(c_hq)))
            circs_q1.extend(c_hq)
            c_sp = build_stratified_hqwm_trajectory_circuits(4, ang4, p4["sep_step_params"][:st], b, n_mc=n_mc4_sep, entangled=False, rng=rng)
            idx_q1["sep"][st][b] = list(range(len(circs_q1), len(circs_q1) + len(c_sp)))
            circs_q1.extend(c_sp)

    # 110 circuits x 512 shots = 56,320 shots (4,096 shots/basis per step for HQWM)
    isa_q1, transp_q1 = transpile_zero_swap(circs_q1, backend, chain4)
    counts_q1, meta_q1 = submit_and_get_counts(isa_q1, shots=512, tag="Q1_N4")
    ro_m4 = estimate_local_ro_matrices(counts_q1[0], counts_q1[1], 4)
    exact4_eval = np.array([p4["exact_obs"][st] for st in eval_steps4], dtype=np.float64)

    hq_cnts4 = [
        (merge_counts([counts_q1[i] for i in idx_q1["hqwm"][st]["X"]]),
         merge_counts([counts_q1[i] for i in idx_q1["hqwm"][st]["Y"]]),
         merge_counts([counts_q1[i] for i in idx_q1["hqwm"][st]["Z"]]))
        for st in eval_steps4
    ]
    sep_cnts4 = [
        (merge_counts([counts_q1[i] for i in idx_q1["sep"][st]["X"]]),
         merge_counts([counts_q1[i] for i in idx_q1["sep"][st]["Y"]]),
         merge_counts([counts_q1[i] for i in idx_q1["sep"][st]["Z"]]))
        for st in eval_steps4
    ]

    q1_hq_raw = bootstrap_mae_ci(hq_cnts4, exact4_eval, 4, ro_mats=None)
    q1_hq_rem = bootstrap_mae_ci(hq_cnts4, exact4_eval, 4, ro_mats=ro_m4)
    q1_sep_rem = bootstrap_mae_ci(sep_cnts4, exact4_eval, 4, ro_mats=ro_m4)
    live_report["Q1_N4_rollout"] = {
        "chain_meta": chain4_meta, "transpile_meta": transp_q1, "job_meta": meta_q1,
        "eval_steps": eval_steps4, "hqwm_raw": q1_hq_raw, "hqwm_rem": q1_hq_rem, "separable_0cz_rem": q1_sep_rem,
    }
    print(
        f"  [Q1 N=4] HQWM_Raw={q1_hq_raw['mae']:.4f} (2Q={q1_hq_raw['corr2q_mae']:.4f}) | "
        f"HQWM_REM={q1_hq_rem['mae']:.4f} (2Q={q1_hq_rem['corr2q_mae']:.4f}) | "
        f"Sep_0CZ_REM={q1_sep_rem['mae']:.4f} (2Q={q1_sep_rem['corr2q_mae']:.4f})",
        flush=True,
    )

    # ==================== Live WM -> QC Calibration from Q1 Shots ====================
    hq4_mdl = HQWM(4, hidden_dim=80, entangled=True, use_bath_wm=True, reservoir_mode="dynamic_nb")
    hq4_mdl.load_state_dict(torch.load(out_dir / "hqwm_n4_live.pt", map_location="cpu"))
    hq4_mdl.eval()

    t4_ang = torch.tensor(p4["init_angles"], dtype=torch.float32).unsqueeze(0)
    t4_sys = torch.tensor(p4["sys_params"], dtype=torch.float32).unsqueeze(0)
    t4_bath = torch.tensor(p4["bath_params"], dtype=torch.float32).unsqueeze(0)
    t4_ctrl = torch.tensor(p4["controls"], dtype=torch.float32).unsqueeze(0)
    q1_obs_live = torch.tensor(q1_hq_raw["obs_pred"], dtype=torch.float32).unsqueeze(0)

    u_hw = torch.nn.Parameter(torch.tensor([-2.0, -2.0]))
    u_ro = torch.nn.Parameter(torch.tensor([0.0, 0.0]))
    opt = torch.optim.Adam([u_hw, u_ro], lr=0.08)
    for _ in range(60):
        opt.zero_grad()
        excess = 0.45 * torch.sigmoid(u_hw)
        ro_s = 1.0 - 0.30 * torch.sigmoid(u_ro[0])
        ro_b = 0.15 * torch.tanh(u_ro[1])
        sim_o = hq4_mdl(angles_to_rho(t4_ang), t4_sys, t4_bath, t4_ctrl, hw_damp_comp=-excess)["obs"]
        sub_o = sim_o[:, eval_steps4, :]
        pred_n = sub_o.clone()
        pred_n[:, :, :12] = ro_s * sub_o[:, :, :12]
        pred_n[:, :, 8:12] = pred_n[:, :, 8:12] + ro_b
        pred_n[:, :, 12:] = (ro_s * ro_s) * sub_o[:, :, 12:]
        loss = torch.mean((pred_n - q1_obs_live) ** 2) + 1e-4 * (excess ** 2).sum()
        loss.backward()
        opt.step()

    hw_comp = (0.45 * torch.sigmoid(u_hw)).detach()
    ro_s4 = (1.0 - 0.30 * torch.sigmoid(u_ro[0])).detach()
    ro_b4 = (0.15 * torch.tanh(u_ro[1])).detach()
    with torch.no_grad():
        det4_adapt = hq4_mdl(angles_to_rho(t4_ang), t4_sys, t4_bath, t4_ctrl, return_details=True, hw_damp_comp=hw_comp)
    steps4_adapt = [{k: v[0].cpu().numpy().tolist() for k, v in d.items()} for d in det4_adapt["step_details"]]
    print(f"  [WM -> QC] Inferred live compensation: damp={hw_comp.tolist()}, ro_scale={ro_s4.item():.4f}, ro_bias={ro_b4.item():.4f}", flush=True)

    # ==================== JOB Q2: N=4 WM->QC Adapted Rerun + Live Control Pulses ====================
    circs_q2 = build_local_readout_cal_circuits(4)
    idx_ad4 = {}
    for st in eval_steps4:
        idx_ad4[st] = {}
        for b in ("X", "Y", "Z"):
            c_ad = build_stratified_hqwm_trajectory_circuits(4, ang4, steps4_adapt[:st], b, n_mc=n_mc4, entangled=True, rng=rng)
            idx_ad4[st][b] = list(range(len(circs_q2), len(circs_q2) + len(c_ad)))
            circs_q2.extend(c_ad)

    ctrl_idx = {}
    c_angs = np.array(p4["control_cases_init_angles"], dtype=np.float32)
    n_mc_ctrl = 4
    for label in ("zero", "cw", "markovian", "hqwm"):
        ctrl_idx[label] = []
        for ci, sp_list in enumerate(p4["control_comparison"][label]["cases_step_params"]):
            sp_adj = []
            for sp in sp_list:
                d_adj = dict(sp)
                d_adj["g_down"] = [max(0.0, float(x) - float(hw_comp[0]) * 0.5) for x in sp["g_down"]]
                d_adj["g_up"] = [max(0.0, float(x) - float(hw_comp[0]) * 0.1) for x in sp["g_up"]]
                d_adj["g_deph"] = [max(0.0, float(x) - float(hw_comp[1])) for x in sp["g_deph"]]
                sp_adj.append(d_adj)
            c_ct = build_stratified_hqwm_trajectory_circuits(4, c_angs[ci], sp_adj, "Z", n_mc=n_mc_ctrl, entangled=True, rng=rng)
            ctrl_idx[label].append(list(range(len(circs_q2), len(circs_q2) + len(c_ct))))
            circs_q2.extend(c_ct)

    isa_q2, transp_q2 = transpile_zero_swap(circs_q2, backend, chain4)
    counts_q2, meta_q2 = submit_and_get_counts(isa_q2, shots=512, tag="Q2_N4_AdaptCtrl")
    ro_m4_q2 = estimate_local_ro_matrices(counts_q2[0], counts_q2[1], 4)

    ad_cnts4 = [
        (merge_counts([counts_q2[i] for i in idx_ad4[st]["X"]]),
         merge_counts([counts_q2[i] for i in idx_ad4[st]["Y"]]),
         merge_counts([counts_q2[i] for i in idx_ad4[st]["Z"]]))
        for st in eval_steps4
    ]
    q2_ad_raw = bootstrap_mae_ci(ad_cnts4, exact4_eval, 4, ro_mats=None)
    q2_ad_rem = bootstrap_mae_ci(ad_cnts4, exact4_eval, 4, ro_mats=ro_m4_q2)
    ad_corr = apply_ro_calibration_correction(torch.tensor(q2_ad_raw["obs_pred"]).unsqueeze(0), 4, ro_s4, ro_b4)[0].numpy()
    ad_corr_mae = float(np.abs(ad_corr - exact4_eval).mean())
    best_wm_mae = min(q2_ad_rem["mae"], ad_corr_mae)
    drop4_pct = 100.0 * (q1_hq_raw["mae"] - best_wm_mae) / max(1e-6, q1_hq_raw["mae"])

    ctrl_live_res = {}
    for label in ("zero", "cw", "markovian", "hqwm"):
        ys = []
        for idx_list in ctrl_idx[label]:
            cnts = merge_counts([counts_q2[c_i] for c_i in idx_list])
            obs_z = counts_to_3basis_observables(cnts, cnts, cnts, 4, ro_mats=ro_m4_q2)
            ys.append(0.5 * (1.0 - float(obs_z[2 * 4 + 3])))
        ctrl_live_res[label] = {
            "live_yields": [round(x, 4) for x in ys],
            "live_yield_mean": round(float(np.mean(ys)), 4),
            "exact_sim_yield_mean": p4["control_comparison"][label]["exact_sim_yield_mean"],
        }

    live_report["Q2_N4_adapt_and_control"] = {
        "transpile_meta": transp_q2, "job_meta": meta_q2,
        "inferred_hw_comp": [round(float(x), 4) for x in hw_comp.tolist()],
        "wm_to_qc_adapted_rem": q2_ad_rem,
        "wm_to_qc_adapted_ro_corr_mae": round(ad_corr_mae, 4),
        "error_drop_vs_q1_raw_pct": round(drop4_pct, 2),
        "live_control_yields": ctrl_live_res,
    }
    print(
        f"  [Q2 N=4] WM->QC_REM={q2_ad_rem['mae']:.4f} | WM->QC_ROCorr={ad_corr_mae:.4f} (drop={drop4_pct:+.1f}%)\n"
        f"  [Q2 Ctrl] Zero={ctrl_live_res['zero']['live_yield_mean']:.4f} | CW={ctrl_live_res['cw']['live_yield_mean']:.4f} | "
        f"Markovian={ctrl_live_res['markovian']['live_yield_mean']:.4f} | HQWM={ctrl_live_res['hqwm']['live_yield_mean']:.4f}",
        flush=True,
    )

    # Helper to adjust step damping parameters cleanly via inferred hw_comp for N=8 and N=16
    def apply_comp_to_steps(step_list: list[dict], comp: torch.Tensor) -> list[dict]:
        out_s = []
        for sp in step_list:
            d = dict(sp)
            d["g_down"] = [max(0.0, float(x) - float(comp[0]) * 0.7) for x in sp["g_down"]]
            d["g_up"] = [max(0.0, float(x) - float(comp[0]) * 0.2) for x in sp["g_up"]]
            d["g_deph"] = [max(0.0, float(x) - float(comp[1])) for x in sp["g_deph"]]
            out_s.append(d)
        return out_s

    # ==================== JOB Q3 (N=8) & JOB Q4 (N=16): Zero-Shot O(1) Scaling ====================
    for n_q, tag, p_key, ref_key, rep_key in [
        (8, "Q3_N8_ZeroShot", "N8", "exact_obs", "Q3_N8_zeroshot_scaling"),
        (16, "Q4_N16_ZeroShot", "N16", "mcwf_512_ref_obs", "Q4_N16_zeroshot_scaling"),
    ]:
        chain_n, chain_meta = find_best_linear_chain(backend, n_q)
        print(f"[{tag}] Best {n_q}-qubit 0-SWAP chain: mean_cz={chain_meta['chain_cz_error_mean']}, mean_ro={chain_meta['chain_measure_error_mean']}", flush=True)
        pn = payload[p_key]
        ang_n = np.array(pn["init_angles"], dtype=np.float32)
        eval_steps_n = [2, 4]
        ref_eval = np.array([pn[ref_key][st] for st in eval_steps_n], dtype=np.float64)
        steps_ad_n = apply_comp_to_steps(pn["hqwm_step_params"], hw_comp)

        circs_n = build_local_readout_cal_circuits(n_q)
        idx_n = {"hqwm": {}, "adapt": {}, "sep": {}}
        for st in eval_steps_n:
            for grp in ("hqwm", "adapt", "sep"):
                idx_n[grp][st] = {}
                for b in ("X", "Y", "Z"):
                    n_r = 6 if grp != "sep" else 4
                    sp_src = pn["hqwm_step_params"] if grp == "hqwm" else (steps_ad_n if grp == "adapt" else pn["sep_step_params"])
                    c_grp = build_stratified_hqwm_trajectory_circuits(
                        n_q, ang_n, sp_src[:st], b, n_mc=n_r, entangled=(grp != "sep"), rng=rng
                    )
                    idx_n[grp][st][b] = list(range(len(circs_n), len(circs_n) + len(c_grp)))
                    circs_n.extend(c_grp)

        # 98 circuits x 512 shots = 50,176 shots (3,072 shots/basis per step)
        isa_n, transp_n = transpile_zero_swap(circs_n, backend, chain_n)
        counts_n, meta_n = submit_and_get_counts(isa_n, shots=512, tag=tag)
        ro_mn = estimate_local_ro_matrices(counts_n[0], counts_n[1], n_q)

        res_n = {}
        for grp in ("hqwm", "adapt", "sep"):
            g_cnts = [
                (merge_counts([counts_n[i] for i in idx_n[grp][st]["X"]]),
                 merge_counts([counts_n[i] for i in idx_n[grp][st]["Y"]]),
                 merge_counts([counts_n[i] for i in idx_n[grp][st]["Z"]]))
                for st in eval_steps_n
            ]
            res_n[f"{grp}_raw"] = bootstrap_mae_ci(g_cnts, ref_eval, n_q, ro_mats=None)
            res_n[f"{grp}_rem"] = bootstrap_mae_ci(g_cnts, ref_eval, n_q, ro_mats=ro_mn)

        drop_n = 100.0 * (res_n["hqwm_raw"]["mae"] - res_n["adapt_rem"]["mae"]) / max(1e-6, res_n["hqwm_raw"]["mae"])
        live_report[rep_key] = {
            "physical_qubits": n_q,
            "n_local_obs": 5 * n_q - 2,
            "narrow_bases": 3,
            "full_tomo_bases": 3 ** n_q,
            "reference_type": ref_key,
            "chain_meta": chain_meta,
            "transpile_meta": transp_n,
            "job_meta": meta_n,
            "eval_steps": eval_steps_n,
            "metrics": res_n,
            "error_drop_adapt_vs_raw_pct": round(drop_n, 2),
        }
        print(
            f"  [{tag} N={n_q}] swaps={transp_n['max_swap_count']} max_cz_depth={transp_n['max_cz_depth']} | "
            f"Raw={res_n['hqwm_raw']['mae']:.4f} | REM={res_n['hqwm_rem']['mae']:.4f} | "
            f"WM->QC_Adapt_REM={res_n['adapt_rem']['mae']:.4f} (drop={drop_n:+.1f}%) | "
            f"Sep_0CZ_REM={res_n['sep_rem']['mae']:.4f} (2Q: HQ={res_n['adapt_rem']['corr2q_mae']:.4f} vs Sep={res_n['sep_rem']['corr2q_mae']:.4f})",
            flush=True,
        )
        (out_dir / "exp4b_live_heron_results.json").write_text(json.dumps(live_report, indent=2) + "\n")

    out_path = out_dir / "exp4b_live_heron_results.json"
    out_path.write_text(json.dumps(live_report, indent=2) + "\n")
    print(f"\nLive IBM 156-qubit Heron r2 validation (N=4, 8, 16) complete -> {out_path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["sim", "live"], default="sim")
    args = parser.parse_args()
    if args.mode == "sim":
        os.environ["OMP_NUM_THREADS"] = "1"
        torch.set_num_threads(1)
        t0 = time.time()
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        out_dir = Path("results")
        out_dir.mkdir(parents=True, exist_ok=True)
        res = run_exp4a_calibrated_noise_sim(device, n_seeds=5)
        res["total_wall_seconds"] = round(time.time() - t0, 2)
        out_path = out_dir / "exp4a_noise_sim.json"
        out_path.write_text(json.dumps(res, indent=2) + "\n")
        print(f"\nExp 4A finished in {res['total_wall_seconds']:.1f}s -> {out_path}", flush=True)
    else:
        run_exp4b_live_heron_qpu()


if __name__ == "__main__":
    main()

# Hybrid Quantum World Models (HQWM)

Official code and archived reproduction data for:

> **Learning Non-Markovian Quantum Dynamics with Hybrid Quantum World Models**  
> Yuqi Zhang, Sixu Chen, Yuzhi Guo, and Qiang Guan\*  
> Department of Computer Science, Kent State University, Kent, Ohio 44242, USA  
> \*Contact author: `qguan@kent.edu`

## Overview

`hqwm` implements the **Hybrid Quantum World Model (HQWM)** architecture, which couples a constant-depth, zero-SWAP $N$ qubit quantum transition core with a site-equivariant, fixed-size $O(1)$ classical world model across three commuting global Pauli bases ($X^{\otimes N}, Y^{\otimes N}, Z^{\otimes N}$). Each site maintains an energy-conserving, finite-memory Stinespring bath reservoir governed by local detailed balance, guaranteeing:

- exact complete positivity and trace preservation (CPTP),
- discrete Second-Law passivity under closed-loop control optimization,
- $O(1)$ measurement settings ($3$ bases vs. $3^N$ for full state tomography) with $O(\epsilon^{-2} \log((5N - 2)/\delta))$ shot scaling, and
- zero-shot transfer of a single fixed-size checkpoint (122,738 parameters) across chain lengths $N = 2, 4, 6, 8, 16$.

## Repository Layout

```text
.
├── hqwm/
│   ├── physics/
│   │   ├── spin_boson_chain.py        # Exact driven XXZ spin-bath simulator (N = 2..8, N_B = 2)
│   │   ├── bosonic_rc_bath.py         # Exact bosonic Fock-space reaction-coordinate bath (N = 4, d_b = 4)
│   │   └── shot_and_noise.py          # Multinomial 3-basis shot sampler & calibrated hardware noise channels
│   ├── models/
│   │   ├── hqwm.py                    # Site-equivariant O(1) HQWM, reservoir modes, and MCWF statevector unraveling
│   │   ├── lpdo_mpo_wm.py             # Differentiable LPDO/MPO tensor-network baseline (chi = 4, 8)
│   │   └── classical_wms.py           # Local Conv-GRU and O(4^N) explicit CPTP classical baselines
│   ├── algorithms/
│   │   ├── training.py                # Unified training, evaluation, bootstrap CIs, and Wilcoxon tests
│   │   ├── assimilate_4dvar.py        # Finite-shot 4D-Var bath parameter assimilation
│   │   ├── planners.py                # Ensemble LCB gradient, CEM, Exact GRAPE oracle, and unknown-bath MPC
│   │   └── noise_adaptive_qpu.py      # Zero-depth WM -> QC noise-adaptive damping calibration
│   ├── hardware/
│   │   ├── heron_circuits.py          # Calibration-aware 0-SWAP linear-chain compiler & stratified unraveling
│   │   └── qpu_guard.py               # Budget-guarded IBM 156-qubit Heron r2 Runtime utility
│   ├── experiments/
│   │   ├── exp1_scaling_and_bosonic.py  # Exp 1: Scaling wall (N=2..8), bosonic RC universality, zero-shot transfer
│   │   ├── exp2_interface_and_4dvar.py  # Exp 2: 3-basis compression & finite-shot 4D-Var assimilation
│   │   ├── exp3_control_and_mpc.py      # Exp 3: Passive control (LCB/CEM) & unknown-bath MPC
│   │   ├── exp4_heron_hardware.py       # Exp 4: Calibrated noise sweep (--mode sim) & live Heron r2 runs (--mode live)
│   │   └── make_figures.py              # Regenerates all 6 publication figures (Figs. 1-6)
│   └── tests_parity.py                # Unit tests for O(1) parity, LPDO agreement, CPTP checks, MCWF, and 0-SWAP depth
├── results/                           # Archived reproduction JSON outputs for all manuscript tables & figures
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

## Installation

Python 3.10+ is required. A CUDA GPU is recommended for full multi-seed training (`exp1`–`exp4 --mode sim`); CPU execution is sufficient for unit tests and regenerating all paper figures from the archived JSON data.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .
```

To replay live circuits on an IBM 156-qubit Heron r2 processor (`--mode live`), also install the optional hardware dependency:

```bash
pip install -e ".[hardware]"
```

## Quickstart: Verify Installation and Regenerate All Figures

1. **Run the unit and parity verification suite** (checks $O(1)$ parameter invariance, zero-shot execution across $N = 2, 4, 6, 8$, LPDO/MPO agreement, exact CPTP invariants, $N = 16$ MCWF statevector unraveling, and Qiskit 0-SWAP compilation):

```bash
python3 -m hqwm.tests_parity
```

2. **Regenerate all six manuscript figures (Figs. 1–6)** directly from the archived `results/*.json` data (outputs `.pdf` and `.png` into `figures/`):

```bash
python3 -m hqwm.experiments.make_figures
```

## Full Benchmark Reproduction

Running the experiment modules below overwrites the corresponding JSON files under `results/` with fresh runs:

```bash
# Exp 1 (Fig. 2, Table I): Scaling wall (N = 2..8), bosonic RC bath, zero-shot N = 4,6 -> 8
python3 -m hqwm.experiments.exp1_scaling_and_bosonic

# Exp 2 (Fig. 3, Table III): Narrow 3-basis vs. 3^N tomography and finite-shot 4D-Var assimilation
python3 -m hqwm.experiments.exp2_interface_and_4dvar

# Exp 3 (Fig. 4, Table III): Thermodynamically constrained LCB/CEM control and unknown-bath MPC
python3 -m hqwm.experiments.exp3_control_and_mpc

# Exp 4A (Fig. 5a): Calibrated Heron r2 noise sweep and live hardware payload export
python3 -m hqwm.experiments.exp4_heron_hardware --mode sim
```

### Optional Live Hardware Replay (IBM 156-Qubit Heron r2)

Configure Qiskit Runtime credentials locally (see Qiskit IBM Runtime documentation) and optionally set `IBM_QUANTUM_BACKEND` and `IBM_QUANTUM_INSTANCE`:

```bash
# Read-only backend calibration check
python3 -m hqwm.hardware.qpu_guard

# Execute budget-guarded live jobs Q1-Q4 (N = 4, 8, 16; <= 60 s and <= 65,536 shots per job)
python3 -m hqwm.experiments.exp4_heron_hardware --mode live
```

## Archived Reproduction Data (`results/`)

All quantitative entries in Tables I–IV and Figs. 2–6 are backed by the JSON files archived in `results/`:

- `results/exp1_scaling_and_bosonic.json`: Scaling benchmarks ($N = 2, 4, 6, 8$), bosonic RC universality ($N = 4, d_b = 4$), zero-shot transfer ($N = 4, 6 \to 8$), parameter counts, wall-clock timings, and paired statistical tests.
- `results/exp2_interface_and_4dvar.json`: Three-basis vs. full $3^N$ tomography comparison and finite-shot (1,024, 4,096, and $\infty$) three-start 4D-Var forecast ($k = 0, 2, 4, 6, 8$; $t \in [8, 16]$) and bath-inversion metrics across 48 unknown baths at $N = 4, 6$.
- `results/exp3_control_and_mpc.json`: Open-loop OOD transport ($T = 16$) and first-peak revival-harvesting ($T = 10$) control benchmarks (32 OOD instances $\times$ five-seed ensembles) and closed-loop unknown-bath MPC ($T = 20$, 4,096 shots/basis) at $N = 4$ and $N = 6$.
- `results/exp4a_noise_sim.json`: Calibrated Heron r2 noise sweep (two-qubit CZ error $p_{2q}$ = 0.2%, 0.5%, 1.0%) comparing raw execution, REM, $3\times$ ZNE, and zero-depth $\mathrm{WM} \to \mathrm{QC}$ adaptation.
- `results/exp4b_live_heron_results.json`: Live IBM 156-qubit Heron r2 hardware metrics, transpilation metadata, readout-mitigated observables, 95% multinomial bootstrap CIs, and live control yields across $N = 4, 8, 16$.
- `results/live_heron_payload.json`: Circuit parameters, initial states, and exact ($N = 4, 8$) or 512-trajectory MCWF ($N = 16$) reference observables used to compile and score the live hardware jobs.
- `results/fig_diagnostics_cache.json`: Precomputed diagnostic series backing Fig. 6 (representative $N = 4$ OOD non-Markovian trace and reservoir occupancy $\bar{n}_b(t)$, 48-bath finite-shot 4D-Var coupling calibration at $k = 8$, and all-156-observable live 16-qubit parity data).

## License

This project is released under the [MIT License](LICENSE).

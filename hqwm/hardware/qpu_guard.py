"""Guarded IBM Quantum Runtime utility for 156-qubit Heron r2 processors.

Provides:
1. Automatic discovery of an operational 156-qubit Heron r2 processor with native `cz`
   gates (or explicit selection via `IBM_QUANTUM_BACKEND` / `IBM_QUANTUM_INSTANCE`).
2. Strict execution-budget caps (`max_execution_seconds <= 60` and `total_shots <= 65536`)
   prior to job submission.
3. Standardized processor and execution-budget reporting for reproducible hardware benchmarks.
"""

from __future__ import annotations

import json
import math
import os
import statistics
from typing import Any, Sequence

from qiskit_ibm_runtime import QiskitRuntimeService

TARGET_NUM_QUBITS = 156
PUBLIC_PROCESSOR_LABEL = "IBM 156-qubit Heron r2 superconducting quantum processor"
HARD_MAX_EXECUTION_SECONDS = 60
HARD_MAX_TOTAL_SHOTS = 65536


def _select_heron_backend(
    svc: QiskitRuntimeService,
    backend_name: str | None = None,
    instance: str | None = None,
) -> Any:
    explicit = backend_name or os.environ.get("IBM_QUANTUM_BACKEND")
    kwargs = {"instance": instance} if instance else {}
    if explicit:
        return svc.backend(explicit, **kwargs)
    candidates = svc.backends(
        simulator=False,
        operational=True,
        min_num_qubits=TARGET_NUM_QUBITS,
        **kwargs,
    )
    heron = [
        b
        for b in candidates
        if getattr(b, "num_qubits", 0) == TARGET_NUM_QUBITS
        and "cz" in b.target.operation_names
    ]
    if not heron:
        raise RuntimeError(
            f"No operational {TARGET_NUM_QUBITS}-qubit Heron r2 backend found. "
            "Set IBM_QUANTUM_BACKEND (and optionally IBM_QUANTUM_INSTANCE) explicitly."
        )
    heron.sort(key=lambda b: b.status().pending_jobs)
    return heron[0]


def get_heron_service(
    backend_name: str | None = None,
    instance: str | None = None,
    account_name: str | None = None,
) -> tuple[QiskitRuntimeService, Any, dict[str, Any]]:
    """Connect to an operational IBM 156-qubit Heron r2 backend with standardized metadata."""
    resolved_instance = instance or os.environ.get("IBM_QUANTUM_INSTANCE")
    svc_kwargs: dict[str, Any] = {}
    if account_name:
        svc_kwargs["name"] = account_name
    if resolved_instance:
        svc_kwargs["instance"] = resolved_instance
    svc = QiskitRuntimeService(**svc_kwargs)
    backend = _select_heron_backend(svc, backend_name=backend_name, instance=resolved_instance)
    return svc, backend, {
        "processor": PUBLIC_PROCESSOR_LABEL,
        "num_qubits": int(backend.num_qubits),
    }


def check_qpu_budget(
    svc: QiskitRuntimeService,
    backend: Any,
    isa_circuits: Sequence[Any],
    shots_per_circuit: int,
    max_execution_seconds: int = HARD_MAX_EXECUTION_SECONDS,
    max_total_shots: int = HARD_MAX_TOTAL_SHOTS,
) -> dict[str, Any]:
    """Validate backend health, shot cap, and estimated execution duration before submission."""
    if max_execution_seconds <= 0 or max_execution_seconds > HARD_MAX_EXECUTION_SECONDS:
        raise ValueError(
            f"max_execution_seconds must be in (0, {HARD_MAX_EXECUTION_SECONDS}], got {max_execution_seconds}."
        )
    if max_total_shots <= 0 or max_total_shots > HARD_MAX_TOTAL_SHOTS:
        raise ValueError(
            f"max_total_shots must be in (0, {HARD_MAX_TOTAL_SHOTS}], got {max_total_shots}."
        )
    total_shots = len(isa_circuits) * int(shots_per_circuit)
    if total_shots <= 0 or total_shots > max_total_shots:
        raise ValueError(f"total_shots={total_shots} exceeds cap {max_total_shots}.")

    status = backend.status()
    if not status.operational:
        raise RuntimeError(f"Target processor is not operational: {status.status_msg}")

    usage = svc.usage()
    remaining = usage.get("usage_remaining_seconds")
    if usage.get("usage_limit_reached") is True:
        raise RuntimeError("IBM Quantum usage limit has been reached.")
    if isinstance(remaining, (int, float)) and remaining < max_execution_seconds:
        raise RuntimeError(
            f"Insufficient remaining allocation: {remaining}s < {max_execution_seconds}s."
        )

    rep_delay = float(getattr(backend, "default_rep_delay", 2.5e-4) or 2.5e-4)
    est_seconds = 2.0 + float(shots_per_circuit) * sum(
        rep_delay + float(circ.estimate_duration(backend.target)) for circ in isa_circuits
    )
    if not math.isfinite(est_seconds) or est_seconds > max_execution_seconds:
        raise RuntimeError(
            f"Estimated execution duration {est_seconds:.2f}s exceeds cap {max_execution_seconds}s."
        )

    return {
        "processor": PUBLIC_PROCESSOR_LABEL,
        "num_qubits": int(backend.num_qubits),
        "num_circuits": len(isa_circuits),
        "shots_per_circuit": int(shots_per_circuit),
        "total_shots": total_shots,
        "estimated_seconds": round(est_seconds, 3),
        "max_execution_seconds": int(max_execution_seconds),
    }


def audit_readonly(
    backend_name: str | None = None,
    instance: str | None = None,
) -> dict[str, Any]:
    """Perform a read-only calibration check of the Heron r2 backend."""
    _, backend, meta = get_heron_service(backend_name=backend_name, instance=instance)
    status = backend.status()
    target = backend.target

    calibration: dict[str, dict[str, float | int]] = {}
    for op in ("cz", "ecr", "cx", "sx", "measure"):
        if op in target.operation_names:
            errs = sorted(
                p.error
                for p in target[op].values()
                if p is not None and p.error is not None
            )
            if errs:
                calibration[op] = {
                    "count": len(errs),
                    "min": round(errs[0], 6),
                    "median": round(statistics.median(errs), 6),
                    "p90": round(errs[int(0.9 * (len(errs) - 1))], 6),
                }

    return {
        "processor": {
            "label": meta["processor"],
            "num_qubits": meta["num_qubits"],
            "operational": status.operational,
            "operation_names": sorted(target.operation_names),
            "default_rep_delay": getattr(backend, "default_rep_delay", None),
        },
        "calibration": calibration,
    }


if __name__ == "__main__":
    print(json.dumps(audit_readonly(), indent=2))

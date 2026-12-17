"""Executable diagnostic: ZOH LIF tonic drive invariance and explicit float64 verification.

Demonstrates:
1. Passing an unscaled constant per-step ``drive`` (mV/step) to ``emitter="lif"``
   causes firing rate to blow up as ``dt_ms`` is refined.
2. Converting a continuous drive rate ``u`` (mV/ms) with the exact zero-order-hold
   (ZOH) increment ``u * tau_m * (1 - exp(-dt / tau_m))`` and declaring hard
   refractory ``t_ref_ms`` keeps the firing rate invariant across ``dt_ms``.
3. Note: omitting ``drive=`` on ``emitter="lif"`` falls back to
   ``LIF_DEFAULT_DRIVE_MV = 3.0`` (mV/step), which is also per-step.
4. ``jax.enable_x64()`` alone does not override ``RuntimeConfiguration``'s
   ``dtype="float32"`` default; pass ``dtype="float64"`` explicitly and assert
   realized ``sig.V_m.dtype == np.float64``.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jax
import jaxfne as J
import numpy as np
from jaxfne import neuronal_tensor as nt


def zoh_lif_drive_mV(rate_mV_per_ms: float, tau_m_ms: float, dt_ms: float) -> float:
    """Convert continuous tonic drive rate (mV/ms) to per-step ZOH increment."""
    return float(rate_mV_per_ms) * float(tau_m_ms) * (1.0 - math.exp(-float(dt_ms) / float(tau_m_ms)))


def _run_lif_rate(drive_mV: float, dt_ms: float, *, dtype: str = "float32") -> tuple[float, str]:
    lif_params = {
        "tau_m_ms": 20.0,
        "v_thresh_mV": 20.0,
        "v_reset_mV": 10.0,
        "v_min_mV": -100.0,
        "t_ref_ms": 2.0,
        "eta_rp_mV": 0.0,
        "tau_rp_ms": 5.0,
        "tau_sra_ms": 100.0,
        "delta_sra_mV": 0.0,
    }
    spec = nt.NeuronalTensor(
        areas=[
            nt.Area(
                name="V1",
                layers=[
                    nt.Layer(
                        name="L23",
                        n_neurons=16,
                        neuron_types=[
                            nt.NeuronType.make(
                                "E",
                                fraction=1.0,
                                emitter="lif",
                                emitter_params=lif_params,
                                drive=float(drive_mV),
                            )
                        ],
                    )
                ],
            )
        ]
    )
    duration_ms = 500.0
    model = J.construct(
        spec,
        nt.RuntimeConfiguration(
            seed=0,
            duration_ms=duration_ms,
            dt_ms=float(dt_ms),
            emitter="lif",
            dtype=dtype,
        ),
    )
    sig = model.simulate(
        J.Simulation(
            duration_ms=duration_ms,
            dt_ms=float(dt_ms),
            seed=0,
            runtime=J.RuntimeConfig(recurrent_backend="edge_list", dtype=dtype),
        )
    )
    spikes = np.asarray(sig.spikes, dtype=bool)
    burn = int(round(100.0 / float(dt_ms)))
    rate_hz = float(spikes[burn:].sum() / (0.4 * spikes.shape[1]))
    return rate_hz, str(np.asarray(sig.V_m).dtype)


def main() -> int:
    dts = (0.2, 0.1, 0.05)
    # 1. Unscaled per-step drive: 0.35 mV/step explodes as dt shrinks
    unscaled_rates = [_run_lif_rate(0.35, dt)[0] for dt in dts]
    unscaled_ratio = max(unscaled_rates) / max(min(unscaled_rates), 1e-12)

    # 2. Exact ZOH drive from constant u = 1.75 mV/ms (approx 0.35 mV/step at dt=0.2, tau=20)
    u_cont = 0.35 / (20.0 * (1.0 - math.exp(-0.2 / 20.0)))
    zoh_rates = [_run_lif_rate(zoh_lif_drive_mV(u_cont, 20.0, dt), dt)[0] for dt in dts]
    zoh_ratio = max(zoh_rates) / max(min(zoh_rates), 1e-12)

    # 3. Explicit float64 verification (jax.enable_x64() + dtype="float64")
    with jax.enable_x64():
        rate_f64, dtype_f64 = _run_lif_rate(zoh_lif_drive_mV(u_cont, 20.0, 0.2), 0.2, dtype="float64")

    print(f"Unscaled per-step rates (dt={dts}): {[round(r, 2) for r in unscaled_rates]} Hz (ratio={unscaled_ratio:.2f}x)")
    print(f"ZOH-scaled rates        (dt={dts}): {[round(r, 2) for r in zoh_rates]} Hz (ratio={zoh_ratio:.4f}x)")
    print(f"Explicit float64 check: rate={rate_f64:.2f} Hz, realized dtype={dtype_f64}")

    assert unscaled_ratio > 2.0, f"Expected unscaled per-step drive to diverge, got {unscaled_ratio:.2f}x"
    assert zoh_ratio < 1.15, f"Expected ZOH-scaled drive to be dt-invariant, got {zoh_ratio:.4f}x"
    assert dtype_f64 == "float64", f"Expected realized float64 dtype, got {dtype_f64}"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

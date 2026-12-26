"""Verify JaxFNE manuscript style, worked examples, figure budgets, Type 3 fonts, and LaTeX logs."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
REPO_ROOT = BASE.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _check_style() -> None:
    res = subprocess.run(
        [sys.executable, str(BASE / "check_manuscript_style.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"check_manuscript_style.py failed:\n{res.stdout}\n{res.stderr}")
    print(f"[PASS] style: {res.stdout.strip()}")


def _check_figures() -> None:
    fig_dir = BASE / "figures"
    checked = set()
    for fname in ("main.tex", "supplement.tex"):
        text = (BASE / fname).read_text(encoding="utf-8")
        for fig_rel in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", text):
            if fig_rel in checked:
                continue
            checked.add(fig_rel)
            p = fig_dir / fig_rel
            if not p.exists():
                raise RuntimeError(f"Missing figure referenced in {fname}: {p}")
            sz = p.stat().st_size
            if sz <= 0 or sz >= 500_000:
                raise RuntimeError(f"Figure {p.name} size out of bounds: {sz} bytes")
    print(f"[PASS] figures: {len(checked)} referenced PDFs present and < 500 KB")


def _check_pdffonts() -> None:
    fig_dir = BASE / "figures"
    all_pdfs = (
        [fig_dir / "fig_standard_workflows.pdf", fig_dir / "fig13_multiscale_propofol.pdf", fig_dir / "fig_5model_ablation.pdf"]
        + [fig_dir / f"fig{k:02d}.pdf" for k in range(1, 13)]
        + [fig_dir / f"figS{k:02d}.pdf" for k in range(1, 21)]
    )
    for compiled in (BASE / "main.pdf", BASE / "supplement.pdf"):
        if compiled.exists():
            all_pdfs.append(compiled)
    for pdf_path in all_pdfs:
        if not pdf_path.exists():
            raise RuntimeError(f"Missing PDF: {pdf_path}")
        res = subprocess.run(["pdffonts", str(pdf_path)], capture_output=True, text=True, check=True)
        if "Type 3" in res.stdout:
            raise RuntimeError(f"Type 3 font detected in {pdf_path.name}:\n{res.stdout}")
    print(f"[PASS] pdffonts: 0 Type 3 fonts across all {len(all_pdfs)} PDFs (35 figures + compiled manuscripts)")


def _check_latex_logs(*, require_logs: bool = False) -> None:
    checked = []
    for log_name in ("main.log", "supplement.log"):
        log_path = BASE / log_name
        if not log_path.exists():
            if require_logs:
                raise RuntimeError(f"Missing required LaTeX log: {log_path}")
            continue
        checked.append(log_name)
        text = log_path.read_text(encoding="utf-8", errors="replace")
        for pat in ("Undefined control sequence", "LaTeX Warning: Reference", "LaTeX Warning: Citation"):
            if pat in text:
                raise RuntimeError(f"{log_name} contains {pat!r}")
    if checked:
        print(f"[PASS] latex_logs: 0 undefined references or citations ({', '.join(checked)})")
    else:
        print("[PASS] latex_logs: no local .log files present (clean checkout)")


def _check_worked_examples() -> None:
    from paper.source_to_field import worked_examples as we

    r1 = we.example_1_single_neuron()
    assert r1["n_spikes"] > 0 and r1["blocked_peak_mV"] < 0.0, f"Bad ex1: {r1}"
    r2 = we.example_2_dendritic_integration()
    assert r2["cable_soma_depol_mV"] > r2["cable_distal_depol_mV"] > 0.0, f"Bad ex2: {r2}"
    r3 = we.example_3_network_dynamics()
    assert r3["n_neurons"] == 64 and r3["has_lfp"], f"Bad ex3: {r3}"
    print(
        f"[PASS] worked_examples: ex1 spikes={r1['n_spikes']}, "
        f"ex2 soma_depol={r2['cable_soma_depol_mV']:.2f} mV, ex3 rate={r3['mean_rate_hz']:.1f} Hz"
    )


def _check_tuning_numbers() -> None:
    """Compare the Model.tune() numbers printed in main.tex (text and fig10.pdf caption) with a run of example 5."""
    import jaxfne
    from paper.source_to_field import worked_examples as we

    r5 = we.example_5_parameter_estimation()
    want = tuple(f"{r5[k]:.3f}" for k in ("tune_loss_start", "tune_loss_end", "best_score"))
    text = (BASE / "main.tex").read_text(encoding="utf-8")
    places = {
        "text": r"objective loss from \$([\d.]+)\$ to \$([\d.]+)\$(?: \(lowest \$([\d.]+)\$)?",
        "Fig. 10C caption": r"\(\$([\d.]+) \\to ([\d.]+)\$ over 12 steps(?:, lowest \$([\d.]+)\$)?",
    }
    for place, pattern in places.items():
        found = re.findall(pattern, text)
        if found != [want]:
            raise RuntimeError(
                f"main.tex {place}: tuning losses (first, last, lowest) {found} differ from "
                f"{want} computed with jaxfne {jaxfne.__version__}"
            )
    step = str(r5["best_step"])
    change = f"{100 * (1 - r5['tune_loss_end'] / r5['tune_loss_start']):.0f}"
    soft = {f"{r:.1f}" for r in r5["surrogate_rate_hz"]}
    spike = {f"{r:.2f}" for r in r5["spike_rate_hz"]}
    gains = tuple(f"{g:.2f}" for g in r5["drive_gain"][1:])
    later = {f"{r:.2f}" for r in r5["later_spike_rate_hz"]}
    counts = set(zip(map(str, r5["onset_spikes"]), map(str, r5["spikes"]), strict=True))
    if not len(soft) == len(spike) == len(later) == len(counts) == 1:
        raise RuntimeError(f"main.tex gives one value for every gain; computed {soft}, {spike}, {later}, {counts}")
    ((n_onset, n_spikes),) = counts
    checks = {
        "step of the lowest loss": (r"at step (\d+)", [step, step]),
        "loss change in percent": (r"change of about \$(\d+)\\%\$", [change, change]),
        "surrogate rate": (r"surrogate rate \(\$([\d.]+)\$\\,Hz\)", [*soft, *soft]),
        "spike rate": (r"spike rate(?:, which is| stays at) \$([\d.]+)\$\\,Hz", [*spike, *spike]),
        "onset spikes": (r"\$(\d+)\$ of (?:the )?\$(\d+)\$ spikes", [(n_onset, n_spikes)] * 2),
        "end of onset": (r"within the first \$([\d.]+)\$\\,ms", [f"{max(r5['onset_end_ms']):.1f}"]),
        "later spikes": (
            r"the other \$(\d+)\$ spikes give \$([\d.]+)\$\\,Hz", [(str(int(n_spikes) - int(n_onset)), *later)]
        ),
        "drive gains": (r"drive gain \(\$([\d.]+)\$ and \$([\d.]+)\$\)", [gains]),
    }
    for name, (pattern, expected) in checks.items():
        found = re.findall(pattern, text)
        if found != expected:
            raise RuntimeError(f"main.tex {name}: {found} differs from {expected} (jaxfne {jaxfne.__version__})")
    print(
        f"[PASS] tuning_numbers: losses {', '.join(want)}; lowest at step {step}; surrogate {soft} Hz, "
        f"spikes {spike} Hz (jaxfne {jaxfne.__version__})"
    )


def _check_ad_numbers() -> None:
    """Compare the AD-vs-FD errors and points printed for fig10.pdf and figS19.pdf with a fresh run.

    A printed maximum must lie within 5 % of the computed one and a printed bound must hold (0.5 % for the rounding
    of the print). The errors are finite-difference rounding: a failure on another machine alone can be that."""
    import numpy as np

    from paper.source_to_field.build_main_figures import (
        ad_relative_error,
        adex2comp_ad_error,
        hines_ad_errors,
        poisson_face_gradients,
    )
    from paper.source_to_field.build_supp_figures import poisson_source_gradients

    main_text = (BASE / "main.tex").read_text(encoding="utf-8")
    supp_text = (BASE / "supplement.tex").read_text(encoding="utf-8")

    def one(pattern: str, text: str, label: str) -> tuple[str, ...]:
        found = [m.groups() for m in re.finditer(pattern, text)]
        if len(found) != 1:
            raise RuntimeError(f"{label}: expected one match, found {found}")
        return found[0]

    faces = ad_relative_error(*poisson_face_gradients())
    _, hines = hines_ad_errors()
    adex = adex2comp_ad_error()
    idxs, g_ad, g_fd = poisson_source_gradients()
    s19 = ad_relative_error(g_ad, g_fd)
    num = r"\$([\d.]+)\\times 10\^\{(-\d+)\}\$"
    a = one(r"max relative error " + num + r" over \$(\d+)\$ of \$(\d+)\$ faces", main_text, "Fig. 10A caption")
    b = one(r"Hines tree \(max " + num + r"\)", main_text, "Fig. 10B caption")
    text = one(r"finite differences to \$\\le ([\d.]+)\\times 10\^\{(-\d+)\}\$", main_text, "main text")
    s = one(r"\(\$< ([\d.]+)\\times 10\^\{(-\d+)\}\$ at \$(\d+)\$ of the \$(\d+)\$ sampled", supp_text, "Fig. S19 caption")
    if not (np.isfinite(hines).all() and np.isfinite(adex)):
        raise RuntimeError(f"no relative error for a cell type or AdEx: {hines}, {adex}")
    for label, printed, value in (("Fig. 10A", a, np.nanmax(faces)), ("Fig. 10B", b, np.max(hines))):
        want = float(f"{printed[0]}e{printed[1]}")
        if not abs(value / want - 1.0) <= 0.05:
            raise RuntimeError(f"{label}: printed {want:.3g}, computed {value:.3g}")
    for label, printed, value in (("main text", text, max(np.nanmax(faces), np.max(hines), adex)),
                                  ("Fig. S19", s, np.nanmax(s19))):
        bound = float(f"{printed[0]}e{printed[1]}")
        if not value <= bound * 1.005:
            raise RuntimeError(f"{label}: computed {value:.3g} is above the printed bound {bound:.3g}")
    face = one(r"the derivative at face~(\d+) is zero", main_text, "Fig. 10A left-out face")
    index = one(r"the derivative at index \$(\d+)\$ is zero", supp_text, "Fig. S19 left-out index")
    for label, printed, left_out in (("Fig. 10A", face, np.flatnonzero(np.isnan(faces))),
                                     ("Fig. S19", index, idxs[np.isnan(s19)])):
        if [int(printed[0])] != left_out.tolist():
            raise RuntimeError(f"{label}: printed point {printed[0]} left out, computed {left_out.tolist()}")
    for label, printed, rel in (("Fig. 10A", a[2:], faces), ("Fig. S19", s[2:], s19)):
        counts = (str(int(np.isfinite(rel).sum())), str(rel.size))
        if printed != counts:
            raise RuntimeError(f"{label}: printed {printed} points, computed {counts}")
    print(f"[PASS] ad_numbers: 10A {np.nanmax(faces):.2e}, 10B {np.max(hines):.2e}, AdEx {adex:.2e}, S19 {np.nanmax(s19):.2e}")


def main() -> int:
    require_logs = "--require-logs" in sys.argv[1:]
    _check_style()
    _check_figures()
    _check_worked_examples()
    _check_tuning_numbers()
    _check_ad_numbers()
    _check_pdffonts()
    _check_latex_logs(require_logs=require_logs)
    print("VERIFY_MANUSCRIPT_PARITY_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

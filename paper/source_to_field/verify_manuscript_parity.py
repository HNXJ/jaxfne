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


def _check_tuning_losses() -> None:
    """Compare the Model.tune() losses printed in main.tex (text and Fig. 10C caption) with a run of example 5."""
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
    print(f"[PASS] tuning_losses: first, last, lowest = {', '.join(want)} (jaxfne {jaxfne.__version__})")


def main() -> int:
    require_logs = "--require-logs" in sys.argv[1:]
    _check_style()
    _check_figures()
    _check_worked_examples()
    _check_tuning_losses()
    _check_pdffonts()
    _check_latex_logs(require_logs=require_logs)
    print("VERIFY_MANUSCRIPT_PARITY_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

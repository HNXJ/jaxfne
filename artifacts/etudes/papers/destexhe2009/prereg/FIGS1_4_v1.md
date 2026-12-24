# destexhe2009 Figs. 1-4, criteria v1: DRAFT, NOT OWNER-SIGNED

Written and committed before any model run for Figs. 1-4. **Exploratory model runs before this file: none.** What
was done first: read `SOURCE_P1.md`, `PORT_SPEC.md`, `dashboard/sources.json`; downloaded arXiv:0809.0654v4
(sha256 `13bd51937c499be2b7d7b429251c054d624f116c66f83a3538d95dd7cbf3cf51`) outside the repo; read its figures; ran
`run_figs1_4.py digitize` (reads the vector traces only, no simulation). Its output is `fig1_digitized.json`.
No criterion changes after a result; a changed one needs a v2 and fresh seeds.

## 1. What the figures give that `SOURCE_P1.md` does not (read from the preprint)

- Fig. 1 scale bars 200 ms and 40 mV; the current step starts 200 ms into a 1000 ms trace and lasts 394 ms as
  measured (run value 400 ms, section 2); amplitude +-0.25 nA (caption).
- **Conflict (figure against text), A-C:** the drawn traces rest 10.0 mV below their post-spike reset; D-F rest at the
  reset value. The text gives `EL` = -60 mV = reset for all cells. Reading R-TEXT (primary) takes the text; reading
  R-FIG takes `EL` = -70 mV for A-C (an inference from the drawing; the paper does not print -70). Both are run and
  both verdicts reported. HN decides which one a rescoring uses.
- Fig. 2 traces: RE period 71.5 ms (14.0 Hz), TC exactly every second RE cycle. The text says ~10 Hz, the caption
  ~12 Hz. Criterion F2b uses the printed numbers; the drawn 14.0 Hz is reported beside it.
- **Conflict, thalamic wiring at N != 100:** captions of Figs. 3 and 4 give 2 % (TC->RE) and 8 % (RE->TC, RE->RE) for
  N = 20 to 100; section 2.4.1 says p is rescaled inversely to N; Table 1 lists 2 / 8 / 8 afferents at 100 TC + 100 RE.
  Three readings, all run: `caption` (primary, the values printed for these figures), `rescaled` (p x 100/N),
  `counts` (2 and 8 afferents per cell).

## 2. Fixed conditions and values the paper leaves unstated (choice; sensitivity range)

| Item | Choice | Sensitivity |
|---|---|---|
| integration step (G4) | 0.1 ms, core explicit Euler | 0.01, 0.025 (Fig. 1); 0.025 (Figs. 2-4) |
| spike detection (G4) | -50 mV (authors' code, F6) | -45, -37.5 |
| pulse onset / length / total | 200 / 400 / 1000 ms (from Fig. 1) | length 390, 395 |
| refractory | 2.5 ms (printed) | 2.6 (authors' PyNN demo) |
| FS `a` (G1) | 1 nS | 0, 2, 5 |
| RS weak `a` (Fig. 1B) | 1 nS | 0, 2 |
| RE `a`, `b` (G2) | 80 nS, 30 pA | as printed by number: 30 nS, 80 pA |
| `Delta`, `VT` per type (G7) | uniform 2.5, -50 | not varied |
| delay (F1) | 0.1 ms (kernel minimum) | covered by dt |
| autapses (G10) | none | not varied |
| Fig. 2 cell `g` | TC->RE `ge` = 30, RE->TC and RE->RE `gi` = 30 nS; all-to-all, no TC-TC | 25, 35, 60 both |
| Fig. 2 initiation | 1 of 2 TC cells (seeded), Poisson 300 Hz, 30 nS AMPA, 50 ms | 200/400 Hz, 6 nS, both TC, one RE |
| Fig. 2 duration, window | 5 s, last 3 s | 20 s |
| thalamic N = 40/60/100 composition (G11) | half TC, half RE | not varied |
| thalamic sampling | independent Bernoulli per pair | `density` (exact edge count) |
| thalamic initiation (G5) | 10 % of cells (seeded, both types), 300 Hz, 6 nS AMPA, 50 ms | 2, 50, 100 %; 200/400 Hz; 30 nS |
| Figs. 3-4 duration, window | 60 s, statistics on 50-60 s (paper: after 50 s) | not varied |
| CC pairs | N/2 disjoint pairs, pairing seed 0, 5 ms bins | not varied |
| initial state | V = EL, w = 0, g = 0 | not varied |

Seeds: Fig. 1 is deterministic (no seed). Figs. 2-4: seeds 101-105 set the wiring, the Poisson key and the choice of
kicked cells. dtype float32, CPU.

## 3. Fig. 1 criteria (targets = `fig1_digitized.json`, one panel each)

| Id | Quantity | Pass |
|---|---|---|
| D1 | spikes, depolarizing step | abs difference <= max(1, round(10 %)) |
| D2 | first spike latency | within max(5 ms, 15 %) |
| D3 | mean ISI | within 15 % |
| D4 | reset minus rest | within 2 mV |
| H1 (D-F) | rebound spikes after the -0.25 nA step | abs difference <= 1 |
| H2 (D-F) | rebound latency from release | within max(10 ms, 25 %) |
| H3 (D-F) | minimum V minus rest | within 15 % |

Targets (spikes / first ms / mean ISI ms): A 4 / 30.4 / 87.8; B 9 / 30.4 / 44.8; C 16 / 30.4 / 24.3; D 10 / 20.5 / 35.7,
rebound 2; E 25 / 7.8 / 15.4, rebound 3; F 5 / 8.3 / 20.5, rebound 3.

Printed qualitative claim per panel (last/first ISI = r): A adapts strongly (r >= 2, fewer spikes than B); B adapts
weakly (more spikes than A, r below A's); C negligible adaptation (r <= 1.25, spikes >= B); D adapts (r >= 1.2) and
rebounds (>= 1); E adapts (r > 1) with a rebound burst (>= 2); F bursts on both (all depolarizing spikes in the first
half of the step, >= 2, and >= 2 rebound spikes).

**Panel verdict:** PASS = claim and every check; PARTIAL = claim holds, a check fails; FAIL = claim fails.

Controls, none may give PASS (A-F): K1 zero current; K2 swapped type (A<-FS, B<-RS, C<-RS, D, E, F<-FS); K3 (D-F)
`a` = 0.

## 4. Figs. 2-4 criteria

Fig. 2, per seed: F2a spikes in the last 0.5 s; F2b mean RE rate 9.0-13.2 Hz (10 and 12 Hz printed, +-10 %); F2c TC
rate / RE rate 0.45-0.55; F2d RE ISI CV < 0.05 (every cycle, periodic). Controls: K4 TC `a` = 0; K5 `gi` = 0.

Figs. 3 (N = 20) and 4 (N = 40, 60, 100), per seed, window 50-60 s: alive (spikes in the last 1 s); CV_ISI > 1 and
within 15 % of printed; CC < 0.1 and abs difference from printed <= 0.015. Printed (CV, CC): 20 (1.36, 0.025),
40 (1.45, 0.027), 60 (1.35, 0.02), 100 (1.47, 0.016). Controls: K6 `gi` = 0; K7 `ge` = 0.

**Verdict per N:** PASS = >= 4 of 5 seeds meet all; PARTIAL = >= 4 of 5 alive; FAIL otherwise. Panel 4 is PASS only if
all three N pass, FAIL if all three fail, PARTIAL otherwise. The panel verdict is the primary reading's.

## 5. Not scorable

Fig. 3B phase plot and Fig. 4 rate histograms: no printed number (rates reported only). "Aperiodic up to 100 s": not
tested. Fig. 2 antiphase of the two TC cells: drawn, not printed; not gated.

# destexhe2009 Figs. 1-4: result under criteria v1 (DRAFT, NOT OWNER-SIGNED)

Criteria `prereg/FIGS1_4_v1.md`, unchanged; no v2 and no new seeds. Outputs `results_figs1_4/fig1.json`, `fig2.json`,
`fig34.json` hold every number of every run. The scripts named below and `fig1_digitized.json` are in `figs1_4/` (moved
there after the runs; the recorded SHAs have them one level up). Fig. 1 and 2 at code SHA `0e84218a`; the 780 runs of Figs. 3-4 started
on `4209df86` (restartable cache, no model change), and `fig34.json` was assembled by `run_figs1_4.py fig34` from that
cache. Part of that cache was filled by a parallel launcher that was not committed, so all 780 runs were repeated with
`probes_figs1_4.py replay`: 780 of 780 rows are identical (`results_figs1_4/replay.json`). jax 0.10.2, CPU, float32,
dt 0.1 ms, seeds 101-105. These are proposals: `dashboard/sources.json` is not changed.

## Verdicts

| Panel | Criterion | Number (model / paper) | Verdict | Condition |
|---|---|---|---|---|
| 1A | claim + D1-D4 | 3/4 spikes, latency 29.9/30.4 ms, ISI 79.4/87.8 ms | **PASS** | R-FIG (`EL` -70 mV) |
| 1A | same | 7/4, 9.7/30.4, 52.4/87.8 (D1-D4 fail) | PARTIAL | R-TEXT, **primary** |
| 1B | same | 12/9, 29.9/30.4, 32.1/44.8 (D1, D3 fail) | PARTIAL | R-FIG |
| 1B | same | 25/9, 9.7/30.4, 16.2/44.8 (D1-D4 fail) | PARTIAL | R-TEXT, **primary** |
| 1C | same | 16/16, 29.9/30.4, 23.2/24.3 | **PASS** | R-FIG |
| 1C | same | 32/16, 9.7/30.4, 12.4/24.3 (D1-D4 fail) | PARTIAL | R-TEXT, **primary** |
| 1D | claim + D1-D4, H1-H3 | 29/10, 9.8/20.5, 13.7/35.7, rebound 4/2; ISI ratio 1.19 < 1.2 | **FAIL** | both |
| 1E | same | 25/25, 9.8/7.8, 15.5/15.4; rebound 7/3, min V -20.3/-16.2 mV (H1, H3 fail) | PARTIAL | both |
| 1F | same | 4/5, 9.9/8.3, 20.4/20.5; rebound 3/3, min V -18.3/-21.9 mV (H3 fails) | PARTIAL | both |
| 2 | F2a-F2d, >= 4 of 5 seeds | 0 of 5 alive: RE 0 Hz (paper about 10-12 Hz) | **FAIL** | all-to-all, 30 nS |
| 3 | alive, CV, CC, >= 4 of 5 | 0 of 5 alive (last spike <= 133 ms of 60 s); paper CV 1.36, CC 0.025 | **FAIL** | `caption`, primary |
| 4 | same, N = 40, 60, 100 | 0 of 15 alive (last spike <= 256 ms); paper CV 1.45/1.35/1.47 | **FAIL** | `caption`, primary |

Readings `rescaled` and `counts` of Figs. 3-4 are also FAIL at every N. `counts` keeps 1 of 5 seeds alive at N = 20
(CV 1.87, CC -0.023) and at N = 100 (CV 1.53, CC -0.004).

## Controls

- Fig. 1: K1 (zero current) and K2 (swapped type) give FAIL on all six panels in both readings; K3 (`a` = 0, D-F)
  gives FAIL on D, E, F. None gives PASS. (The A-C entries in the K3 row of the JSON are the unchanged panels.)
- Fig. 2: K4 and K5 give FAIL, but the scored circuit is dead too, so **these controls test nothing**.
- Figs. 3-4: under `caption` and `rescaled`, K6/K7 are dead like the scored runs (vacuous). Under `counts`, K6
  (`gi` = 0) is dead on all seeds; K7 (`ge` = 0, no TC to RE) keeps 1 seed alive at N = 40, which meets CV and CC, and 1
  at N = 100. No control reaches PASS (4 of 5). That one K7 seed shows that meeting CV and CC does not by itself show
  that the TC-RE loop is at work.

## Fig. 2 silence: what it does and does not show

Post-result, not scored. `probes_figs1_4.py probes` -> `results_figs1_4/probes.json`.

- A plain numpy Euler of the four cells with the printed equations gives the same spike times as the core kernel from
  one deterministic start (TC0 at 0.0 ms, both RE at 1.5 ms, then silence; `numpy_vs_kernel`).
- With `tauw` = 600 ms and TC `a` = 40 nS, one 30 nS GABA event from rest moves `w` to -19.5 pA (two events: -28.3 pA),
  and V returns to -58.5 mV at most (-57.8). A TC cell with no input needs `w` below -75 pA to reach -50 mV. So one
  such event makes no rebound spike in the isolated cell (`one_tc_gaba`; longer trains were not tested there).
- With Poisson kicks, no self-sustained state was found: kicks of 200-1000 ms (`long_kicks`) and `gi` 30-200 nS with
  RE `b` 0 or 30 pA after the 50 ms kick (`gi_re_b`).
- **Stronger conductances do sustain activity from other starting states.** Without a kick, from TC0 `w` = -400 pA
  (numpy), `ge`/`gi` = 30/100, 30/200 and 60/60 nS are alive at 5 s (TC 14.5-18.3 Hz, RE 17.3-34 Hz; 60/60 also at
  20 s and at dt 0.01). The core kernel does the same after a 3 s, -250 pA step on TC0. Of 150 random initial states
  (`V` -70 to -50 mV, `w` -400 to 200 pA), 121, 129 and 104 stay alive at those three settings, **0 at the printed
  30/30**. No sustained state found here has the RE rate F2b asks for (9.0-13.2 Hz). Other conductance pairs were not
  scanned from these states.

So the Fig. 2 FAIL holds at the printed 30 nS. At 60 nS the silence in the sensitivity runs below belongs to
initiation by Poisson kick. At 25/25 and 35/35 nS the same three starting-state probes (TC0 `w` = -400 pA, the
-250 pA step, the 150 random states) were run and none is alive at the end (0 of 150 at each). So their silence is not
attributed to the kick; these probes do not show that no sustained state exists there.

## Sensitivity (prereg ranges)

**Fig. 1** (full table `fig1.json: sensitivity`):

- 1A and 1C PASS **depend on R-FIG**, an inference from the drawing: at `EL` = -60 or -65 mV they are PARTIAL, at
  -75 mV 1A is FAIL and 1C PARTIAL. They also depend on spike detection at -50 mV (-45 or -37.5: PARTIAL). 1C needs
  FS `a` <= 2 nS (at 5 nS: FAIL).
- 1D FAIL is narrow on the claim (ISI ratio 1.19 against 1.2): PARTIAL at dt 0.025 and at detection -45 or -37.5.
  The spike count is far off (16-31 against 10) in every variant, prereg and extra. **The thresholds of the Fig. 1
  claims (r >= 2, r >= 1.2, r <= 1.25, and the rebound and burst counts) are this lane's choice in prereg section 3,
  not printed numbers;** the paper states the behaviour in words. The model does adapt with `b` = 0 and rebounds
  (4 spikes), so whether 1D is "fail" rests on the 1.2 threshold. HN decides it when signing v1.
- 1F PARTIAL depends on reading G2 (units swapped): with `a` = 30 nS, `b` = 80 pA it is FAIL.
- dt 0.01, pulse 390/395 ms, refractory 2.6 ms, RS-weak `a` change no other verdict.

**Fig. 2** (all with a Poisson kick): 0 of 5 alive under all of: dt 0.025, kick 200/400 Hz, kick 6 nS, both TC, one
RE, `g` 25/35/60, detection -37.5, RE as printed, 20 s. The verdict is FAIL in each (for `g` see the section above).

**Figs. 3-4** (alive/pass of 5; `caption` and `rescaled`: 0 alive in every prereg variant, so their FAIL depends on
none of them). Under `counts`:

| variant | N=20 | N=40 | N=60 | N=100 | panel 3 / panel 4 |
|---|---|---|---|---|---|
| scored (kick 300 Hz, 6 nS, 10 %) | 1/0 | 0/0 | 0/0 | 1/0 | FAIL / FAIL |
| dt 0.025 | 1/0 | 1/0 | 1/0 | 0/0 | FAIL / FAIL |
| kick 200 Hz | 0/0 | 1/1 | 0/0 | 0/0 | FAIL / FAIL |
| kick 400 Hz | 1/0 | 2/0 | 1/0 | 1/0 | FAIL / FAIL |
| kick 2 % | 0/0 | 0/0 | 0/0 | 0/0 | FAIL / FAIL |
| kick 50 % | 2/0 | 0/0 | 2/0 | 2/0 | FAIL / FAIL |
| kick 100 % | 0/0 | 0/0 | 0/0 | 2/1 | FAIL / FAIL |
| **kick 30 nS** | 5/0 | 3/1 | 5/1 | 5/1 | **PARTIAL / PARTIAL** |
| density sampling | 2/0 | 2/0 | 1/1 | 0/0 | FAIL / FAIL |
| detection -37.5 mV | 0/0 | 0/0 | 0/0 | 0/0 | FAIL / FAIL |
| RE as printed | 0/0 | 0/0 | 0/0 | 0/0 | FAIL / FAIL |

So the FAIL of panels 3 and 4 **depends on the unstated kick weight (G5) together with the wiring reading**: with
30 nS and `counts` both are PARTIAL (self-sustained, statistics not met).

**Kick on 5 % of cells** (post-result; `probes_figs1_4.py init5` -> `results_figs1_4/init5.json`). Departure of v1:
the port choice in `SOURCE_P1.md` G5 is 5 %, and prereg v1 took 10 % without saying so (both inside the paper's
2-10 %). At 5 % (1, 2, 3, 5 cells for N = 20, 40, 60, 100; other settings as scored) 0 of 60 runs are alive, so
all three readings are FAIL at every N, `counts` included. No primary verdict changes.

## Extra sensitivities for gaps the prereg left "not varied" (post-result, same criteria)

`sens_extra_figs1_4.py` -> `results_figs1_4/sens_extra.json` (640 network runs and Fig. 1 reruns). Ranges are this
lane's choice: `Delta` 2 and 5 mV, `VT` -52 and -48 mV (G7, set for all types together), initial `V` uniform -70 to -50
mV, delay 1 and 2 ms (F1), RE self-edges at the RE-RE probability (G10), TC fraction 0.33 and 0.67 (G11). The TC
fraction variants change composition **and** afferent counts together under `counts`: `p` is still set from `n`/2, so
a cell receives in expectation 1.3 (TC->RE) and 10.7 (RE->) afferents at 0.33, and 2.7 and 5.3 at 0.67, not 2 and 8.

- **Fig. 2** (Poisson kick): 0 of 5 alive in all eight applicable variants. FAIL depends on none.
- **Figs. 3-4, `caption` (primary):** 0 alive in all ten variants at every N. FAIL depends on none.
- **Figs. 3-4, `rescaled`:** all FAIL (one seed alive at N = 40 with `Delta` 5).
- **Figs. 3-4, `counts`:** panel 3 is PARTIAL with `Delta` 5 (4 of 5 alive); panel 4 is PARTIAL with `Delta` 5 or
  `VT` -52. All other variants FAIL. So under `counts` these FAILs also **depend on G7**.
- **Fig. 1:** 1A PASS (R-FIG) also **depends on `VT`** (-48 or -52: PARTIAL); 1C PASS also **depends on `Delta`**
  (5 mV: PARTIAL). 1D's claim holds (PARTIAL) with `Delta` 2 or `VT` -48. 1B, 1E, 1F keep PARTIAL.
- **CC binning and pairing** (the two alive scored-condition runs, both `counts`): 2 ms bins give CC -0.013 and
  -0.001; pairing seeds 1-4 give -0.059 to -0.041 (N = 20) and -0.007 to 0.010 (N = 100). No verdict changes.
- Not varied: statistics window and run length (the dead networks are silent long before the window).

## Not scorable

Fig. 3B phase plot and Fig. 4 rate histograms (no printed number); "aperiodic up to 100 s" (not tested); antiphase of
the two TC cells in Fig. 2 (drawn, not printed).

## Exploratory, after the results (not a criterion, not a paper value)

(`probes.json: b_scan`.) In the R-FIG setting, Fig. 1B's 9 spikes are matched by `b` = 10 pA (printed 5 pA). Fig. 1D is nearer the drawing with
`b` = 20 pA (9 spikes, 2 rebound) than with the printed 0 (29, 4). This suggests the figure was drawn with other `b`
values than printed (inferred); it does not identify them.

## Proposed for `dashboard/sources.json` (HN decides; nothing changed)

1A partial, 1B partial, 1C partial, 1D fail, 1E partial, 1F partial, 2 fail, 3 fail, 4 fail (primary readings).
If HN takes R-FIG for A-C: 1A pass, 1C pass. 1D is "fail" by the letter of v1 and would be "partial" if HN does not
keep the lane-chosen r >= 1.2 (model 1.19; spike count 29 against 10 either way). 3 and 4 are conditional on the
`caption` wiring reading. Open for HN: signing v1; the 1D threshold; R-TEXT or R-FIG; thalamic wiring reading; the
kick weight.

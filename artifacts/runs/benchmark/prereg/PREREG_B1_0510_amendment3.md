# B1 preregistration, amendment 3 (before any scored run)

Status: taken 2026-11-28 by the jaxfne agent under Hamm's "resolve all please, and go ahead" (2026-11-28), on the
options marked recommended in `solmind_0510_plan.md` §10.3 item 18; row 3 reads a signed sentence the prereg leaves
open. Hamm may reverse any row before the scored run. No scored B1 or B2 run exists.

Amends `PREREG_B1_0510.md` (signed 2026-11-06, pinned) together with amendments 1 and 2 and erratum 1 (pinned, left
as written).

| # | Signed text | Amended text | Why |
|---|---|---|---|
| 1 | "drives … taken from each lane's frozen config" | across the N grid, the harness scale rules (`b1/b1_harness.py` `M1_SCALE_RULE`, `M2_SCALE_RULE`): M1 external Poisson drive pinned at the lane N_REF 12500 rate (Cext 1000 trains, point D); M2 a 4:1 E:I resample of the lane Fig. 3 draw | each lane scores one N; an N-scaled Cext silences M1 at N 100 (item 18 (ii), option a) |
| 2 | M3 drives differ between the arms (erratum 1 item 2) | both arms: I_ext (jaxfne) or OU mean (Jaxley) 10 uA/cm2, OU tau 20 ms, sigma 0.05 uA/cm2 (`emitters_hh.HH_OU_SIGMA_CLIP`); E_L -54.3 mV, set on the Jaxley cell as `HH_eLeak`; channel kinetics stay each tool's | item 18 (iii), option a; Jaxley 0.14.0's default `HH_eLeak` is already -54.3, now pinned |
| 3 | validity: "mean E rate within 20% of the reference tool's rate on the same seed set" | reference tool: Brian2 for M1 and M2, Jaxley for M3. Rate: the mean over the timed seeds of each seed's E-population rate (M3: all cells). A receipt pairs with the reference receipt of the same model, N and seed list (the same recording when several exist). Valid when both have spikes > 0 and a positive rate and abs(r - r_ref) <= 0.20 r_ref. NEST receipts are checked the same way. No reference receipt: UNKNOWN, excluded. `b1/b1_harness.py --check-validity` | the signed text names no tool and no rate statistic; Brian2 is written to the lane equations at equation level, Jaxley is the only M3 baseline; receipts had recorded the last seed's rate only |

Harness defect fixed before any scored run: the M1 Poisson drive dict carried the build seed, so the five timed seeds
ran one drive realization (seeds 1, 2, 3 at N 100, 200 ms: 2.5625 Hz each). Each timed seed now reaches the drive
(`test_timed_seed_reaches_the_drive`; after the fix 2.5625, 3.3125, 2.375 Hz).

Baseline tools installed 2026-11-28 (vlix venv `~/.venvs/b3`, Python 3.14.4): brian2 2.11.0 (wheel), NEST 3.10.0
(built from the sdist, no GSL; `iaf_psc_delta` and `izhikevich` need none). The jaxfne arm runs in the gate venv.

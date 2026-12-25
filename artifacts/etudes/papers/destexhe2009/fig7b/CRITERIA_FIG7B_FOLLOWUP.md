# Destexhe (2009), Fig. 7B follow-up: criteria

Written 2026-12-25, after the first run (`RESULT_FIG7B.md`) and before any run of this design. Unsigned draft. The first
verdict stays as recorded, whatever this run gives.

**Why a second design.** The first design scored how long any firing lasts. In two of ten seeds both networks were still
firing at 5 s, so they tied, and in both the network without LTS cells was firing regularly (CV 0.17 and 0.12). The
paper's claim is about asynchronous irregular activity. This design scores that state directly, with more seeds.

**What the first run already showed.** The measure, the tests F1 to F4 and the number of seeds were all chosen after seeing
it. The limits that define the state (CV above 1, correlation below 0.1) are the paper's own (section 2.5). Applied to the
first run, with CV and correlation from 50 to 5000 ms because the last 2000 ms were not stored, the state holds in 7 of 10
`lts`, 0 of 10 `none` and 1 of 10 `b0` networks. F1 to F4 are therefore expected to pass, and this run is a check on new
seeds of a measure picked afterwards, not an open test. F5 keeps the first design's tolerance and is expected to fail:
the median CV of those 7 networks is 2.35, outside 1.86 to 2.28.

**What F2 cannot show.** `lts` and `b0` differ in a (20 against 1 nS). A larger a gives rebound bursts and also stronger
adaptation below threshold. A pass shows that the gain needs the LTS value of a; it does not show that rebound is the
cause, and the result must not say so.

## Design

Network, kick, arms and run length as in `CRITERIA_FIG7B.md`. Seeds 301 to 340, none used before. One seed is one network
and one pair. The arms `none` and `lts` are also run at a step of 0.05 ms with the delay kept at 0.1 ms; the wiring and
the marked cells stay the same, and the kick is a new random draw because it is drawn per step.

**Sustained** means all three: at least one spike in the last 200 ms; over the last 2000 ms, mean CV of the interspike
intervals above 1; over the same window, mean pairwise correlation (5 ms bins) below 0.1.

## Rules

Each paired test counts seeds where only one arm is sustained and applies a one-sided exact sign test to them (exact
McNemar test).

| Id | Rule |
|---|---|
| F1 | more seeds sustained with `lts` than with `none`, p <= 0.01 |
| F2 | more seeds sustained with `lts` than with `b0`, p <= 0.01 |
| F3 | F1 also at a step of 0.05 ms, p <= 0.01 |
| F4 | sustained in more than half of the `lts` networks and in fewer than half of the `none` networks |
| F5 | in the sustained `lts` runs, median CV within 10 % of 2.07 and median correlation between 0 and 0.1, from 50 to 5000 ms |

F1 to F3 carry the lesson, and all three must pass, so no correction for several tests is needed. All five pass: it
holds. F1 to F3 pass and F4 or F5 fails: it holds with a condition, which is named. F1 passes and F2 or F3 fails: partly.
F1 fails: it fails.

This is the last design for this figure on this model: a further miss is recorded and not followed by a third set of
rules.

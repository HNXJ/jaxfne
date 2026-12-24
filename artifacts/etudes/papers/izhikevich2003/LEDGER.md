# izhikevich2003 claim ledger

One row per scored criterion, pass or fail (B2). Source: Izhikevich 2003, Figs. 2 and 3. Every row is copied from
`RESULT_P3.md` (P3, signed v7; v8 post hoc) or `RESULT_P6.md` (P6, signed v2); no value is new. Fig. 1 and the
Fig. 3 voltage trace have no scored row. `partial` is this ledger's word: the v8 receipts say pass, under rules chosen after the v7 failure.

| id | claim (paper) | prereg | verdict | value | reason | evidence |
|---|---|---|---|---|---|---|
| IZH-C1 | Fig. 2 RS: tonic spiking with spike-frequency adaptation | P3 v7 | reproduced | 8 spikes, 26.7 Hz, ISI ratio 2.53 | | `scores/p3_v7_score.json` |
| IZH-C2 | Fig. 2 IB: initial burst then tonic spikes | P3 v7 | reproduced | initial burst, 8 tail spikes | | same |
| IZH-C3 | Fig. 2 CH: repetitive bursting | P3 v7 | reproduced | 5 bursts, onset 16.1 Hz | | same |
| IZH-C4 | Fig. 2 FS: fast tonic spiking without adaptation | P3 v7 | not reproduced | 133 Hz, ISI ratio 1.857 (pass at most 1.2) | fails on the kernel's dynamics, not the runner (float64 Euler reproduces the spike rows) | same |
| IZH-C4-v8 | same, under the post hoc v8 rule (rate at least 50 Hz, ratio below RS and LTS) | P3 v8 (post hoc) | partial | 133 Hz, 1.857 against RS 2.534 and LTS 4.387 | rule chosen after the v7 FAIL; describes the kernel, not a prospective test | `scores/p3_v8_score.json` |
| IZH-C5 | Fig. 2 LTS: spiking at a higher rate than RS | P3 v7 | reproduced | 83.3 Hz against RS 26.7 Hz | | `scores/p3_v7_score.json` |
| IZH-C6 | Fig. 2 TC tonic: tonic spiking from rest | P3 v7 | reproduced | 7 spikes, no burst, CV 0.25 | | same |
| IZH-C7 | Fig. 2 TC rebound: burst after hyperpolarization | P3 v7 | reproduced | burst 5.7 ms after release | | same |
| IZH-C8 | Fig. 2 RZ: damped subthreshold resonance, no spike | P3 v7 | not reproduced | 1 spike (pass: none); 3 maxima, decreasing, 29.8 Hz | kernel dynamics | same |
| IZH-C8-v8 | same, under the post hoc v8 rule (pulse I = 2 for 1 ms) | P3 v8 (post hoc) | partial | 0 spikes, 3 maxima decreasing, 25.2 Hz | rule chosen after the v7 FAIL | `scores/p3_v8_score.json` |
| IZH-N1 | Fig. 3 network rate 4-16 Hz | P3 v7 | reproduced | 8.48-8.83 Hz | | `scores/p3_v7_score.json` |
| IZH-N2 | Fig. 3 median ISI CV 0.6-1.5 | P3 v7 | not reproduced | 0.400-0.410 (966-975 cells qualify) | low CV belongs to the network as specified (both arms; `net.m` itself gives 0.39) | same |
| IZH-N3 | Fig. 3 alpha peak, permutation entropy at least 4 | P3 v7 | reproduced | f_pk 9.0-9.5 Hz, PE 5.25-12.80 | S1 moves N3 across its band edge (reference peak 8.0-8.5 Hz) | same |
| IZH-N4 | Fig. 3 gamma peak, permutation entropy at least 4 | P3 v7 | reproduced | f_pk 36.0-42.0 Hz, PE 4.67-7.85 | | same |
| IZH-P6-Q1..Q5 | Fig. 3 N1-N4 through the public API (N2 stays a failed paper claim) | P6 v2 | reproduced | N1 8.702 Hz, N2 0.4037, N3 9.2 Hz, N4 37.1 Hz, seeds 2-6 | | `core/p6_v2_score.json` |

Overall: P3 signed v7 FAIL (C4, C8, N2); P6 signed v2 PASS (`RESULT_P6.md`). P3b (`net.m` update order) stopped at
the equivalence gate and scored nothing (`RESULT_P3.md`).

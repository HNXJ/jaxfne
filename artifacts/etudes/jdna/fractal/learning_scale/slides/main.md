# Storyboard: what the learning study on jaxfne has done so far

Audience: HN, fluent in neuroscience and mathematics, has not followed the tests one by one. Read alone or shown, about 17 minutes.
Take-home: a learned pair now holds at 331,776 cells with a rule that has a resting weight; depth and memory protection are open, and one baseline check is unfinished.

R = `RESULTS.md`, S = `SPEC.md` in `artifacts/etudes/jdna/fractal/learning_scale/`; P = `artifacts/etudes/jdna/fractal/SPEC.md`; data = `data/*.json.gz` there. Figures: `figs.py`.

| # | Title in short | Evidence and source | Note |
|---|---|---|---|
| 1 | Title | | |
| 2 | Goal: a billion synapses that learn | P criteria 6 and 8 (1,070,899,200 synapses, 525,926,400 plastic, 1.435e9 bytes); R "Balanced learning" test 2 (42 million); section_23 (6,193,152) | The billion-synapse genome is a different one, 1,522 bytes with every default |
| 3 | The genome is a growth rule | `genomes/HG.json` (448 bytes); cells = 81 x 2^levels | One learned input per level, k0 = 1 |
| 4 | The test of learning | S sections 6, 18, 20, 23 | Other limits: weights held, gain above noise, rates |
| 5 | Works small, rhythm when large | stage1_networks, stage1_copies (seed 1); R "Check of the strict score" | Peak 3.67 Hz |
| 6 | Cause: number of learned inputs | stage1_copies; R "Separate networks" (k0 3) | Both directions tested |
| 7 | Six other explanations | R "Accounts", "Added controls" | The strong-synapse account is not refuted by its own rule |
| 8 | Inhibition calms, weights still climb | section_20 | Old rule, 0.3 nS |
| 9 | The old rule cannot rest | S section 21 | |
| 10 | The new rule rests | S section 21 | Old-rule line is schematic |
| 11 | Small model, new against old | section_21 | Verdict undetermined, 4 of 6 |
| 12 | 12 of 12 | section_22; R test 8 | |
| 13 | Full scale, none of five failed | section_23; R test 9 | |
| 14 | Price: single cues erase the pair | section_23 "live"; R test 9 | B - D: 0.02, -0.02, 0.18 Hz |
| 15 | Weakest point: the baseline | R test 9; S section 23 note; run log untrained_62 | Update when the runs end |
| 16 | Ranking of findings | R tests 6 to 9 | |
| 17 | Two open problems, next steps | S section 23 "What it cannot show" | |

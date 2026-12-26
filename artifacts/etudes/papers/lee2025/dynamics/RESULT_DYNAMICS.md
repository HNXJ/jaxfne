# Lee, Pennartz & Mejias (2025), Figs. 4 to 6 at full size: result, 2026-12-25

**None of the three lesson tests holds as written.** Seven of the eleven criteria of `CRITERIA_DYNAMICS.md` pass on both
routes. OSC, PV-RHYTHM, ODDBALL and EARLY fail on both, so the failures do not come from the jaxfne engine. The criteria are
unsigned. Criteria and code were committed before the scored run (`b9d6257d`); receipts in `run/`.

Ten test images, one per class, the authors' trained weights. Images on which each criterion holds; at least 9 are needed:

| Criterion | jaxfne | Authors' equations in NumPy | Outcome |
|---|---|---|---|
| RECON: trained weights beat shuffled weights | 10 | 9 | passes |
| OSC: damped rhythm at 5 to 7.5 Hz | 5 | 6 | **fails** |
| LOOP: no rhythm with the prediction held constant | 10 | 10 | passes |
| PV-RAMP: error cells ramp up with PV off | 10 | 10 | passes |
| PV-RHYTHM: the rhythm shuts down with PV off | 0 | 0 | **fails** |
| SST-PERSIST: undamped rhythm with SST off | 10 | 10 | passes |
| VIP-SHUT: error cells silent with VIP off | 10 | 10 | passes |
| ORDER: control and PV off, then SST off, then VIP off | 9 | 10 | passes |
| PV-COST: higher error with PV off than in control | 10 | 10 | passes |
| ODDBALL: PE+ and PE- higher for a deviant | 6 | 6 | **fails** |
| EARLY: PE+ and PE- higher for an earlier deviant | 5 | 3 | **fails** |

| Median reconstruction error | Control | PV off | SST off | VIP off | Shuffled weights |
|---|---|---|---|---|---|
| jaxfne | 0.0023 | 0.0088 | 0.0493 | 0.231 | 0.0236 |
| Authors' equations | 0.0026 | 0.0058 | 0.0690 | 0.187 | 0.0236 |
| Paper (other images) | 0.00538 | 0.0132 | 0.0711 | 0.223 | |

- "Oscillation" fails on OSC, "silencing" on PV-RHYTHM alone, and "oddball" on both of its criteria.
- The two routes give the same outcome on every criterion, and differ by at most two images.

## Why the criteria fail (exploratory, read after scoring; it changes no outcome)

- **OSC.** Every image has a side peak near 6 Hz on both routes (medians 6.1 to 6.3 Hz, range 5.1 to 6.7 Hz). Images fail for
  two reasons. The rhythm dies out so fast that the side peak stays under 0.3 (images 1889, 756 and 1238 on both routes, 1699
  in NumPy). Or, in jaxfne only, it has not settled after 2 s (116 and 964). jaxfne damps less because all units update at
  once, which adds up to 1 ms of delay per connection; the routes converge as the step shrinks.
- **PV-RHYTHM.** With PV off the variation of the error cells around a straight line is larger than in control on every image,
  1.01 to 328 times. It is tiny against the mean, 0.03 to 0.4 %, because the mean has grown to 14 or more. The criterion
  measures the absolute size, so the paper's statement that the rhythm shuts down is not shown.
- **ODDBALL.** The PE+ peak is higher for the deviant on 9 of 10 images in NumPy (median ratio 1.48) and 7 of 10 in jaxfne
  (1.39). The PE- peak is higher on 6 of 10 on both (1.05 and 1.14). In jaxfne the PE+
  exceptions are the deviants 1491, 964 and 116, shown after the standards 756, 1238 and 2553. Why they differ is not known.
- **EARLY.** PE+ is higher at place 2 than at place 6 on 9 of 10 images on both routes, but the median gain is 5 % in
  jaxfne and 3 % in NumPy. PE- shows no consistent change (5 of 10 in jaxfne, 3 in NumPy).

## Limits

- The weights are the authors'. This tests the dynamics of the trained network and not learning.
- One draw of ten images. The paper averages 16 images in Fig. 4 and 30 in Fig. 6, and an average can show an effect that
  single images do not.
- The two routes ran in separate jobs on the same commit, because the first job reached its time limit after the NumPy route.
  Nothing from the unfinished jaxfne part was kept or seen.

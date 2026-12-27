# Lee, Pennartz & Mejias (2025), Figs. 4 to 6 at full size: criteria, written before the scored run

- **Status:** draft, unsigned. Written 2026-12-24, revised the same day after an independent review and before any scored run. A pass is evidence for the paper's main lesson, not a signed verdict.
- **Question:** does the paper's own trained network oscillate near 6 Hz and settle, does it respond more to a deviant than
  to the same image repeated, and does silencing PV, SST or VIP cells each disrupt it in the reported way?
- **Source:** Figs. 4 to 6 and their text (doi:10.1371/journal.pcbi.1013469); the authors' code
  (github.com/Kwangjun-uva/CoCoPC, commit `18a2391e`), its trained weights and its test images (SHA-256 in `cocopc_port.py`).
- **Not independent of the authors:** the weights are theirs. This tests the dynamics of the trained network, not learning.

## Setup

- 1024 input and 784 representation units, 9 cell groups in area 1 and 3 in area 2, all time constants 20 ms, step 1 ms,
  10 ms blank and then 2 s per image, as in the authors' parameter file.
- Ten test images, one per class, drawn with seed 2025 after excluding test images 0 to 3. Those four were used in a pilot on
  the NumPy route that showed the oscillation, the three silencing patterns and the oddball response. The pilot also showed
  that PV silencing need not raise the reconstruction error and that the effect of deviant position is small.
- A smoke run of the scorer on pilot images 0 and 1 (NumPy route) followed the first draft of the criteria: PV-RHYTHM
  passed on 0 of 2, ODDBALL and PV-COST on 1 of 2, the rest on both.
- The limits (0.3, 0.8, 0.9, ten times, 1 %) were set after the pilot, with its values known.

## Changed after the review

- LOOP first removed the prediction. The network then runs away (representation above 50, error activity flat), so the test
  could not fail. It now holds the prediction constant at the value reached at the end of the control run, and asks that the
  error cells stay active.
- EARLY first used PE+ only; it now needs PE-, too.
- The smoke run was repeated with the revised scorer on the same two pilot images, with the same counts as before;
  LOOP and EARLY passed on both.
- PV-RHYTHM is kept, although it failed in the smoke run. The reviewer finds a side peak at 5.8 Hz on the ramp with PV off
  (pilot image 0) and a swing larger than in control, but tiny against the mean, and proposes a relative measure. The
  paper says that the rhythm shuts down. Dividing by a rate that grows without limit would pass whatever the rhythm
  does. The relative size is reported beside the verdict.
- Traces are means over the units of a cell group. Early window: 250 to 500 ms after onset. Late window: the last 250 ms.
  Swing: maximum minus minimum in a window. Frequency: the first side peak of the autocorrelation of the 2 s trace.
- Oddball: image k is the standard and image k + 1 the deviant (the last wraps around). A deviant comes at place 2, 4 or 6.

## Criteria (scored on each route; "nearly all" is at least 9 of 10 images, p 0.011 for a fair coin)

| Id | Passes when |
|---|---|
| RECON | reconstruction error is lower with the trained weights than with each unit's weights shuffled over pixels, in nearly all images |
| OSC | representation, PE+ and PE- each have a side peak between 5 and 7.5 Hz of height above 0.3, and a late swing below 0.8 of the early one, in nearly all images |
| LOOP | with the prediction held constant, neither PE+ nor PE- has a side peak above 0.3, and their summed late mean is between a tenth of and ten times control, in nearly all images |
| PV-RAMP | PV off: PE+ and PE- are above ten times control in the late window and still rising, in nearly all images |
| PV-RHYTHM | PV off: the standard deviation of PE+ and of PE- over the last second, after removing a straight line, is below control, in nearly all images |
| SST-PERSIST | SST off: the late swing of PE+ and PE- is at least 0.9 of the early one, with a side peak above 0.3, in nearly all images |
| VIP-SHUT | VIP off: PE+ and PE- are below 1 % of control in the late window, in nearly all images |
| ORDER | reconstruction error: both control and PV off below SST off, and SST off below VIP off, in nearly all images |
| PV-COST | reconstruction error is higher with PV off than in control, in nearly all images |
| ODDBALL | at place 4 the peak of PE+ and of PE- is higher for an image as deviant than for the same image as standard, in nearly all images |
| EARLY | the PE+ and the PE- peak of the deviant are higher at place 2 than at place 6, in nearly all images |

## Reading

- Lesson test "oscillation": OSC and LOOP. "Silencing": PV-RAMP, PV-RHYTHM, SST-PERSIST, VIP-SHUT and ORDER. "Oddball":
  ODDBALL and EARLY. A lesson test holds when its criteria pass on both routes. If the routes disagree, the criterion is unresolved.
- PV-COST is reported beside "Silencing" and is not part of it: the paper calls the effect minor.
- Median error is reported beside the paper's values (0.00538, 0.0132, 0.0711, 0.223), which come from other images.
- The dependence of frequency on the time constant is not scored. All units share one time constant, so frequency goes as its
  inverse by construction.

## Known departures, both routes

- The blank interval is 10 ms throughout, the value in the parameter file; the authors' script for Fig. 5C uses 5 ms.
- Deviants come at places 2, 4 and 6, not at every place from 2 to 6.
- Each image is scored on its own; Fig. 4 averages 16 images and Fig. 6 uses 30.

## Known departures of the jaxfne route

All units update at once from the previous step; the authors update cell groups one after another. This adds up
to one step (1 ms) of delay at each connection. The routes converge as the step shrinks (`test_dynamics.py`).

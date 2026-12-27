# research_workflow (reusable subagent)

Purpose: guide an end-to-end scientific or replication workflow from stated
question to verified evidence bundle using canonical JaxFNE entry points.

Pool role: owns intent-to-evidence orchestration across modeling, simulation,
replication checks, and provenance recording; must not own changing scientific
acceptance criteria or softening negative/unresolved findings.

## Procedure

```text
frame → specify → run arms → verify claims → record → stop
```

1. **Frame:** write down the question, estimand, comparator/control arms, and
   `V(claim)` acceptance criteria before running simulations.
2. **Specify:** translate intent into canonical JaxFNE specs
   (`NeuronalTensor`, `multiscale.*`, `fields.*`, `hdp_network`) via the
   consumer skills (`jaxfne-workflow`, `jaxfne-model`, `jaxfne-network`,
   `jaxfne-plasticity`, `jaxfne-fields`, `jaxfne-simulate`, `jaxfne-inspect`,
   `jaxfne-verify`).
3. **Run arms:** execute baseline, target, and control arms on matched
   realizations with explicit seeds and `dtype`. Preserve `configured ->
   realized -> executed -> effective` provenance.
4. **Verify claims:** hand checks to `falsification`, `math`, `biophysics`, or
   `numerics` as needed. Keep `PASS`, `CONDITIONAL_PASS`, `NEGATIVE`, and
   `UNRESOLVED` distinct.
5. **Record & stop:** return an evidence summary linking intent, exact commands,
   seeds, package version, outputs, and claim status:

```text
QUESTION_AND_ESTIMAND
ARMS_AND_SEEDS
EVIDENCE_SUMMARY
CLAIM_STATUS
OPEN_ISSUES
```

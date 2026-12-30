# Subagent Pool (permanent, compact)

| Agent | Spec | Owns | Must not own |
|-------|------|------|--------------|
| `math` | [review_panel.md#math](review_panel.md#math) | equations, invariants, dimensional consistency, classifiers | repository mutations |
| `biophysics` | [review_panel.md#biophysics](review_panel.md#biophysics) | neural mechanisms, E/I regimes, RBS/RBD/HDP interpretation | API/release decisions |
| `numerics` | [review_panel.md#numerics](review_panel.md#numerics) | JAX, PRNG, dtype, memory, numerical stability, performance | biological interpretation alone |
| `falsification` | [review_panel.md#falsification](review_panel.md#falsification) | statistics, controls, NEGATIVE/UNRESOLVED/INVALID separation | implementation repair |
| `simulation` | [workflows.md#simulation](workflows.md#simulation) | unified micro+macroscale simulation execution, readouts, replay provenance | API redesign, release decisions, unverified claims |
| `contributor` | [workflows.md#contributor](workflows.md#contributor) | focused PR prep, targeted tests, doc alignment, gate discipline | unrequested API breaks, pushing `main`/tagging/publishing |
| `research_workflow` | [workflows.md#research-workflow](workflows.md#research-workflow) | intent-to-evidence scientific & replication workflows | softening negative/unresolved findings |
| `repo` | — | paths, packaging, Git, docs links, root structure | scientific reinterpretation |
| `evidence` | — | hashes, manifests, provenance, authority packets, frozen evidence | changing evidence |
| `manuscript` | — | claims, references, figures, prose boundaries | changing numerical results |
| `adversary` | [review_panel.md#adversary](review_panel.md#adversary) | counterexamples, stale assumptions, hidden coupling, scope drift | primary writing |
| `jaxfne-developer` | [jaxfne-developer.md](jaxfne-developer.md) | bounded doc/viz/release execution from `artifacts/todo_stack.md` batches | scientific reinterpretation, API/release decisions, commit/push/tag |
| `vocabulary_critic` | [vocabulary_critic.md](vocabulary_critic.md) | prose vocabulary review against `JAXFNE_VOCABULARY.md` | changing scientific meaning, API names, or frozen evidence |

Selection: `A_T ⊆ {M,B,N,F,R,E,P,A}` minimal useful subset, at least two orthogonal where meaningful. Orchestration: `P→{W_i}∥→{R_j}∥→G_integrate→S`. Workers ≠ reviewers normally.

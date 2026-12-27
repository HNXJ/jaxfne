# Subagent Pool (permanent, compact)

| Agent | Spec | Owns | Must not own |
|-------|------|------|--------------|
| `math` | [review/math.md](review/math.md) | equations, invariants, dimensional consistency, classifiers | repository mutations |
| `biophysics` | [review/biophysics.md](review/biophysics.md) | neural mechanisms, E/I regimes, RBS/RBD/HDP interpretation | API/release decisions |
| `numerics` | [review/numerics.md](review/numerics.md) | JAX, PRNG, dtype, memory, numerical stability, performance | biological interpretation alone |
| `falsification` | [review/falsification.md](review/falsification.md) | statistics, controls, NEGATIVE/UNRESOLVED/INVALID separation | implementation repair |
| `simulation` | [workflows/simulation.md](workflows/simulation.md) | unified micro+macroscale simulation execution, readouts, replay provenance | API redesign, release decisions, unverified claims |
| `contributor` | [workflows/contributor.md](workflows/contributor.md) | focused PR prep, targeted tests, doc alignment, gate discipline | unrequested API breaks, pushing `main`/tagging/publishing |
| `research_workflow` | [workflows/research_workflow.md](workflows/research_workflow.md) | intent-to-evidence scientific & replication workflows | softening negative/unresolved findings |
| `repo` | — | paths, packaging, Git, docs links, root structure | scientific reinterpretation |
| `evidence` | — | hashes, manifests, provenance, authority packets, frozen evidence | changing evidence |
| `manuscript` | — | claims, references, figures, prose boundaries | changing numerical results |
| `adversary` | [review/adversary.md](review/adversary.md) | counterexamples, stale assumptions, hidden coupling, scope drift | primary writing |
| `jaxfne-developer` | [jaxfne-developer.md](jaxfne-developer.md) | bounded doc/viz/release execution from `artifacts/todo_stack.md` batches | scientific reinterpretation, API/release decisions, commit/push/tag |
| `vocabulary_critic` | [vocabulary_critic.md](vocabulary_critic.md) | prose vocabulary review against `JAXFNE_VOCABULARY.md` | changing scientific meaning, API names, or frozen evidence |

Selection: `A_T ⊆ {M,B,N,F,R,E,P,A}` minimal useful subset, at least two orthogonal where meaningful. Orchestration: `P→{W_i}∥→{R_j}∥→G_integrate→S`. Workers ≠ reviewers normally.

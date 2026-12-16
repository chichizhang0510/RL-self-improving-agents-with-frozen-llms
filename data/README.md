# Public study files

| File | Unit | Contents |
| --- | --- | --- |
| [stream.csv](../configs/stream.csv) | 160 ordered positions | Application, local step, global order and SHA-256 fingerprints for task and family |
| [branches.csv](branches.csv) | 1,120 episodes | Pass flags, logical prompt and completion tokens, calls, terminal score for seven arms |
| [observations.csv](observations.csv) | 160 tasks | Paired evaluation outcomes, usage, running differences, flags and the nested reset comparison |
| [tasks.csv](tasks.csv) | 160 tasks | First-action probabilities, realized choices, graph access, past-case delivery, reset diagnostics and scores |
| [updates.csv](updates.csv) | 160 updates | B and BX outcomes, advantage, clipping, parameter step length and added timing evidence |
| [replay.jsonl](replay.jsonl) | 160 decisions | Sparse numerical inputs and reference values for the first navigation and timing checks |

Join the task and update tables by **app and step**. Join branch and replay records by **order** from the manifest. The application codes GM, VE, AM and SP denote Gmail, Venmo, Amazon and Spotify. The interleaved order enumerates independent streams and does not imply cross-application training.

The shorthand G refers to the supplemental reset comparator. Blank G fields at steps 11–40 are unobserved, not failed tasks. A reset flag records divergence in a model request. It does not encode a counterfactual pass. The original simulator states, raw prompts, tool responses, generated programs, benchmark solutions and authentication data are excluded.

# Can a Frozen LLM Agent Improve Itself?

**Reinforcement Learning over a Memory–Tool Joint Graph**  
Chichi Zhang · Northeastern University · AppWorld online study · 160 tasks

[Results](results/paired_results.csv) · [Algorithms](src/frozen_agent) · [Experiment runner](runtime/run.py) · [All six figures](analysis/README.md) · [Reproduction guide](REPRODUCIBILITY.md) · [Citation](CITATION.cff)

The language model stays frozen. After each task, the agent adds its experience to a graph of tools and past cases. A small policy learns where to start looking. Two paired comparisons inform when to request a draft review or warn about a field mismatch.

## How did the agent perform?

Each application starts with its own empty history. The checker scores a task before the system learns from it. Only the online agent writes a trajectory back to the graph, including failed attempts.

| Application | Tasks | Online | Static graph | No graph | Online − static | Online − no graph |
|:--|--:|--:|--:|--:|--:|--:|
| Gmail | 40 | 32 | 28 | 29 | +4 | +3 |
| Venmo | 40 | 31 | 30 | 31 | +1 | 0 |
| Amazon | 40 | 27 | 27 | 29 | 0 | −2 |
| Spotify | 40 | 37 | 37 | 37 | 0 | 0 |
| **Total** | **160** | **127** | **122** | **126** | **+5** | **+1** |

![Task outcomes and cumulative net wins in each application](figures/online_progress.png)

The online agent won 11 paired tasks and lost 6 against the static graph. Against the same agent without a graph, it won 7 and lost 6. These are descriptive results from one order per app in a previously used development pool. The 160 tasks cover 150 families. Venmo tasks 31–40 revisit the first ten families with new instances.

### What changed as experience accumulated?

![First actions, graph moves and delivery of prior cases](figures/01_policy.png)

The policy changed its first action probabilities as it encountered more tasks. Gmail received a prior case on just 7 tasks and had the largest net gain. Spotify received a prior case on 22 tasks, yet all three systems agreed on every pass and failure.

![Navigation updates broken down by source of feedback](figures/04_updates.png)

There were 115 nonzero first-action updates. The branches differed in pass status on 16 of them. Those updates accounted for 60.4% of the sum of update lengths. This statistic measures parameter movement and does not quantify the effect on task success.

### What if the graph stays fixed?

In a supplemental comparison, we reset navigation weights and timing evidence while keeping the online agent's pre-task graph. The online agent passed 34 tasks and the reset agent passed 31. All three disagreements favored the online agent. [This subset](figures/same_graph_40.png) uses the first ten tasks in each stream and overlaps the main 160. The no-graph agent also passed 34 of those 40 tasks.

## Inspect the study

| Research question | Implementation | Evidence |
|---|---|---|
| How does navigation work? | [Action scoring and sampling](src/frozen_agent/nav_policy.py) | [First-action probabilities](data/tasks.csv) |
| What changes the weights? | [Scoring, paired feedback and clipping](src/frozen_agent/learning.py) | [Step lengths and feedback](data/updates.csv) |
| When does the agent review or warn? | [Context-specific timing](src/frozen_agent/timing.py) | [Mechanism totals](results/mechanism_totals.csv) |
| How does the graph change? | [Graph store](runtime/engine/graph_store.py) and [writeback](runtime/engine/writeback.py) | [Protocol](configs/study.json) |
| How expensive is each comparison? | [Accounting](analysis/efficiency.py) | [Joint and total usage](results/efficiency.csv) |
| What data support the reported results? | [Verification](src/frozen_agent/replay.py) | [All 1,120 branch observations](data/branches.csv) |

## Quick start

Python 3.11 is sufficient for the numerical checks. These commands run from the repository root with no API key or benchmark installation.

```sh
python3 reproduce.py tables
python3 reproduce.py replay
python3 -m unittest discover -s tests -v
```

To render the figures, install the plotting dependencies in a separate environment.

```sh
python3 -m pip install -r requirements-figures.txt
python3 analysis/figures.py --output-dir build/figures
```

The [reproduction guide](REPRODUCIBILITY.md) separates numerical verification from new simulator runs. The release covers the four-stream experiment (study 140b) and its 40-task comparison. Earlier experiments in the manuscript are outside this package.

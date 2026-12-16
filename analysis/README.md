# AppWorld analysis

Run these commands from the repository root with Python 3.11. The scripts use local CSVs and make no model calls.

```sh
python -m pip install numpy matplotlib
python analysis/figures.py
```

The plotting script reads [tasks.csv](../data/tasks.csv) and [updates.csv](../data/updates.csv). It writes six PNGs and six SVGs with editable text to [figures](../figures/). To keep those files intact, use `python analysis/figures.py --output-dir /tmp/appworld-figures`. The reference images were rendered with NumPy 1.26.4 and Matplotlib 3.11.2.

## Reading the figures

Each app has its own sequence of 40 tasks. At position *t* the online agent uses feedback through position *t − 1*. Its update after task *t* can affect later tasks. Venmo positions 31–40 revisit earlier task families, so changes late in that stream can also reflect the task mix.

| Figure | What to look for |
| --- | --- |
| [Online progress](../figures/online_progress.png) · [SVG](../figures/online_progress.svg) | The matrix shows each pass (1) and failure (0). Each line adds one when only the online agent passes and subtracts one when only the comparator passes. Ties leave the line flat. |
| [Policy](../figures/01_policy.png) · [SVG](../figures/01_policy.svg) | Each stacked column shows the first-action probabilities for one task. The lines track graph moves. The bottom strip marks tasks where the model actually received a past case. |
| [Outcomes](../figures/02_outcomes.png) · [SVG](../figures/02_outcomes.svg) | The top row compares the probability of opening a past case first with and without learned navigation weights on the same graph. The lower rows compare scored outcomes against the static graph and no graph. |
| [Ten-task blocks](../figures/03_blocks.png) · [SVG](../figures/03_blocks.svg) | Each block pools ten positions per app. The panels show changes to model input, net passes within that block, and relative token use. Each token comparison includes only tasks both agents passed and uses the ratio of their total tokens. |
| [Navigation updates](../figures/04_updates.png) · [SVG](../figures/04_updates.svg) | On 16 tasks the two training branches differed in outcome. On 99 both passed with different token counts and the weights changed. The remaining 45 produced no weight change. Summing update lengths measures movement in weight space. It cannot establish how much a feedback source improved performance. |
| [Same graph](../figures/same_graph_40.png) · [SVG](../figures/same_graph_40.svg) | Both policies use the same pre-task graph. The control resets navigation weights and timing feedback together. Only the first ten tasks per app have paired scores under this control. They form a subset of the 160 tasks. |

The graph-move lines in *Policy* and the probability lines in *Outcomes* average the current task and up to four preceding tasks within the app. The cumulative differences and individual outcomes use the original scores. A reset that changes a request does not establish that the task outcome would also change.

## Rebuilding the tables

These commands read [observations.csv](../data/observations.csv) and write CSV to standard output. They use the Python standard library.

```sh
python analysis/tables.py > results/paired_results.csv
python analysis/tables.py --mechanisms > results/mechanism_totals.csv
python analysis/efficiency.py > results/efficiency.csv
```

The cost table attributes token use to each branch, even when identical requests reuse a cached reply. Its dollar amounts use the study rates and can differ from the provider invoice.

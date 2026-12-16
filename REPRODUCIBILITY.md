# Reproducing the four-stream study

## Start with the results

The [paired results](results/paired_results.csv), [efficiency table](results/efficiency.csv), [mechanism counts](results/mechanism_totals.csv) and [plots](analysis/README.md) can be inspected directly. Each row of [the observation table](data/observations.csv) identifies an application and position within its stream.

From the repository root, use Python 3.11. The numerical workflow uses the standard library. Generated tables go to build/ and the reference tables remain in results/.

| Command | Scope |
|---|---|
| `python3 reproduce.py integrity` | Check SHA-256 fingerprints of inputs and reference outputs |
| `python3 reproduce.py tables` | Rebuild and compare 99 paired result rows, 47 mechanism rows and 65 efficiency rows |
| `python3 reproduce.py replay` | Recompute first-action probabilities and draws, paired updates and timing decisions from numerical evidence |
| `python3 -m unittest discover -s tests -v` | Test the algorithm on small independent examples |
| `make figures` | Draw six figures in PNG and SVG after installing requirements-figures.txt |
| `make check` | Run all local checks and draw the figures |

The [workflow](.github/workflows/check.yml) runs only the numerical and plotting steps. It needs no model credentials.

## Experimental protocol

The four streams start independently with public tool definitions, zero weights and no previous cases. Their order is fixed in [stream.csv](configs/stream.csv). Each task runs from its own environment. All arms see the same model configuration. The trained arms use the same pre-task graph. The agent cannot use the current outcome before it is scored.

| Branch | Role |
|---|---|
| R | Online navigation and learned timing. Only R contributes graph records. |
| C0 | Public tool graph, empty history, zero weights and default timing rules |
| NO_QUERY | Agent with no graph delivery |
| B | Current navigation, no optional review or warning |
| BX | B with the first navigation decision forced to SKIP |
| L | B with reviews of eligible draft field mismatches |
| E | L with early warnings for eligible historical mismatches |
| G | Supplemental reset comparison with the same graph, only at positions 1–10 in each app |

A single task-local cache may reuse identical model requests. Count each branch's logical usage separately. The four training branches consume additional tokens. Estimated dollar amounts use the archived study rates. The provider bill can differ because of caching.

### Learning

1. Score all legal actions together. Correct for the number of actions in each category, add the candidate-specific fixed biases and multiply FOLLOW mass by eight before the first renderable read. The exploration mixture is disabled.
2. For the terminal log, let y be binary success and U be total input plus output tokens. The score is y − 0.25 U / (200000 + U).
3. For each matched intervention, take the difference in success if outcomes differ. On two passes, use half the difference in remaining token counts divided by their sum, favoring the cheaper branch. On two failures use zero.
4. Compare B to BX. Multiply this advantage by the score gradient at B's first decision. Cap the joint update norm at 0.5. Subsequent decisions do not add gradients.
5. L versus B supplies review evidence. E versus L supplies warning evidence. Store only eligible contrasts with an unambiguous intervention and a context available to the writer. Prefer success differences. A cost preference requires at least two consistently signed joint passes beyond the 0.025 threshold and no previous success flips for that context.

### What can be verified?

The [replay input](data/replay.jsonl) contains numerical first-decision features, seeds, logged probabilities, next weights, pseudonymous timing keys and retained comparison information. Coordinates are zero-based. Omitted sparse entries are zero. The candidate and category widths are 596 and 172. A 30-coordinate inactive gate stays zero. The verifier reconstructs each stream from zero, using the computed state at the next position. It compares floating-point quantities with a tolerance of 1e−10.

The replay starts at the numeric feature boundary. It accepts the recorded model outcomes, eligibility and unique-intervention checks as observations. It does not reconstruct private prompts, replay simulator transitions, or predict outcomes after a counterfactual request diverges. The 115 tasks with a changed request after a state reset and the 115 nonzero updates are separate counts.

## Fresh AppWorld execution

The [runtime](runtime/) contains the simulator-facing implementation. Fresh runs require a separately installed [AppWorld](https://github.com/StonyBrookNLP/appworld) environment and its own data. Real model use also requires a provider key and incurs charges. Keep credentials, simulator data and raw output outside the repository. The task list uses SHA-256 of each benchmark ID and its family prefix for local matching. It contains no raw instructions or solutions.

The original run used Python 3.11, AppWorld 0.1.3.post1 and deepseek-flash at temperature zero. Record any provider or environment changes when reporting a new run. Model access and behavior may change. The model and benchmark are governed by their respective providers' terms.

The [experiment launcher](runtime/run.py) targets Linux or macOS. Install AppWorld 0.1.3.post1 together with its matching data, experiments/code/recoma, prompts and Jsonnet configurations. The study environment used recoma 0.0.4, litellm 1.37.19 and jsonnet 0.22.0. Set APPWORLD_ROOT to the installation containing data/ and experiments/. Use a fresh output directory outside this repository.

```sh
python3 runtime/run.py --help
python3 runtime/run.py --output ../study-check --prepare-only
python3 runtime/run.py --output ../study-smoke --steps 1 --same-graph
```

The default model is a stub for exercising the pipeline. It cannot reproduce published scores. Only an explicit paid run sends requests. The example below requires DEEPSEEK_API_KEY and a positive MAX_USD in your environment. This budget is an estimate. Concurrent requests can affect actual spending.

```sh
python3 runtime/run.py --output ../study-live --steps 40 --same-graph --allow-paid --max-usd "$MAX_USD"
```

The runtime records branch logs and committed task state in the external output directory. Do not commit these directories. The numerical and figure commands in this repository use the frozen public tables, independent of new runs.

## Limits and deviations

The tasks were drawn from a previously used development pool. The 40 same-graph cases reuse the first ten positions per application. They cannot be added to the main denominator. Each stream has only one order. Tasks within a stream share history. The initial time limit was lifted to complete the original schedule. The run resumed from recorded state. At Spotify step 35, process-specific addresses affected request text. All seven original draws passed and were kept, with no timing credit for the difference.

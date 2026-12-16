# AppWorld online runner

This optional runner uses a real AppWorld simulation and the official checker. The offline results in the repository can be analyzed without installing it.

## Environment

Use Python 3.11 on Linux or macOS. Set up an isolated environment with AppWorld 0.1.3.post1 and its matching experiments dependencies, including ReCoMa 0.0.4, LiteLLM 1.37.19 and Jsonnet 0.22.0. Supply the AppWorld data, task definitions, evaluator, ReAct prompt, experiment code and configs separately. Point `APPWORLD_ROOT` to the installed project containing `data/` and `experiments/`. Its `experiments/outputs/` directory must be writable for temporary simulated worlds. Use a dedicated checkout and run only one invocation per checkout at a time.

From the repository root, validate the local installation and prepare the empty graphs:

```sh
export APPWORLD_ROOT="/path/to/appworld"
python -B runtime/run.py --prepare-only --output "$HOME/graph-stub"
```

This resolves all 160 task hashes and 150 family hashes in `configs/stream.csv` against local task directory names. It rebuilds the public vocabulary and tools from local AppWorld API definitions. The manifest stores the ordered inputs, hashes, mode and limits. It never uses a previous run's scores or policy.

## Smoke test

```sh
python -B runtime/run.py --steps 1 --workers 2 --same-graph --output "$HOME/graph-stub"
```

This executes one task per application. The default scripted model only tests plumbing. It makes no paid requests. A checker failure is expected and has no research meaning.

## Paid execution

Use a new, private output directory. Set `DEEPSEEK_API_KEY` securely in your environment. Running the following command sends task prompts and simulator feedback to DeepSeek. Only run it when your data terms permit this and you accept the charges. The model alias is `deepseek-flash` with thinking disabled, temperature zero and a 400-token output limit per generation. A live provider may change the model behind that alias.

```sh
python -B runtime/run.py --allow-paid --max-usd 25 --workers 4 --same-graph --output "$HOME/graph-live"
```

The example limit uses the study's accounting rates of USD 0.27 per million input tokens and USD 1.10 per million output tokens. It bounds the local estimate. Actual billing depends on the provider. Use a provider-side cap for a hard spending limit. Interrupted requests can retain reservations. Keep the output directory private because it contains task text, simulated account state, responses and replay traces.

## Execution and restart

The launcher follows the registered interleaved order, with independent within-app states and parallel workers for branches of one task. The research launcher also scheduled applications concurrently. The release preserves their individual orders and simplifies scheduling. Each worker has its own OS process and world. Identical model requests within a task share a locked cache. Each branch retains its logical token count.

Each step validates all seven branches before updating. R alone writes experience. B versus BX updates navigation, L versus B estimates review value, and E versus L estimates early warning value. C0 retains a cold graph. NO_QUERY receives no graph hints. With `--same-graph`, G runs separately on R's untouched pre-task graph for each of the first ten steps per app. It uses the same seed with zero navigation weights and empty timing evidence. Its results do not enter training.

To stop, interrupt the launcher or create a file named `PAUSE` under the output directory. Remove that marker before restarting with the same command. Existing task records and completed episode summaries are reused. Increase `--steps` to extend a prefix up to 40 per app. Keep live and scripted outputs separate. Never resume from untrusted files.

* `<app>/tasks/<id>.json` records all seven scores under `observed`, the update under `credit`, and both policy states.
* `<app>/snapshots/<id>/` contains the pre-task graph, navigation weights and committed graph.
* `episodes/<episode>/summary.json` contains the official outcome and decision trace.
* `results/<id>.json` contains the optional same-graph control. `usage/` records provider calls separately from cache hits.

The release excludes all original trajectories, model outputs, task content and credentials.

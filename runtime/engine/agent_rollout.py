"""ReAct rollout using the external AppWorld distribution."""
from __future__ import annotations
import io, json, os, sys, shutil
from pathlib import Path
from contextlib import redirect_stdout
from typing import Any
from doc_loop_guard import DocLoopGuard
APPWORLD_ROOT = Path(os.environ["APPWORLD_ROOT"])
JSONNET = APPWORLD_ROOT / "experiments/configs/react_gpt4o_test_normal.jsonnet"
PROMPT = APPWORLD_ROOT / "experiments/prompts/react.txt"
MAX_LLM = MAX_ENV = LLM_CAP = 40
MAX_TOKENS, TEMPERATURE, SEED = 400, 0, 123
RUNTIME = {}
SCRATCH = ""

class PolicyDocLoop(Exception):
    """Repeated documentation request."""

def _prepare() -> Any:
    if RUNTIME.get("system") is not None:
        return RUNTIME["system"]
    os.environ["APPWORLD_ROOT"] = str(APPWORLD_ROOT)
    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    os.environ.pop("APPWORLD_CALL_LOG", None)
    os.environ.pop("APPWORLD_GUARD_LOG", None)
    os.environ.pop("APPWORLD_IO_LOG", None)
    sys.path.insert(0, str(APPWORLD_ROOT))
    os.chdir(APPWORLD_ROOT)
    from appworld import update_root
    from appworld.common.utils import jsonnet_load
    from appworld.environment import AppWorld
    from experiments.code.recoma.appworld_env_models import AppworldAnswerer, AppworldEnvironmentModel, AppworldLoaderModel
    from experiments.code.recoma.appworld_prompted_lm import AppworldPromptedLMModel
    from experiments.code.recoma.singleton_appworld import SingletonAppWorld
    from recoma.datasets.reader import DatasetReader
    from recoma.models.core.prompted_lm_model import PromptedLMModel
    from recoma.run_inference import build_configurable_systems_from_json

    import experiments.code.recoma.react_controller  # noqa: F401

    update_root(str(APPWORLD_ROOT))
    AppWorld.init_defaults.load_ground_truth = False
    AppWorld.init_defaults.timeout_seconds = 60
    AppWorld.init_defaults.random_seed = SEED
    AppWorld.init_defaults.max_interactions = MAX_ENV
    AppWorld.init_defaults.raise_on_extra_parameters = False

    def safe_populate(self, input_str: str, state: Any) -> dict[str, Any]:
        world = SingletonAppWorld().world
        if getattr(world.task, "ground_truth", None) is not None:
            raise RuntimeError("ground truth is loaded")
        param_dict = PromptedLMModel.populate_template_dictionary(self, input_str, state)
        param_dict["main_user"] = world.task.supervisor
        param_dict["app_descriptions"] = json.dumps(
            [{"name": key, "description": value} for key, value in world.task.app_descriptions.items()],
            indent=1,
        )
        param_dict["relevant_apis"] = []
        return param_dict

    def safe_answer(self, state: Any) -> str:
        del self
        done = False
        world = SingletonAppWorld().world
        try:
            done = bool(world.task_completed())
        except Exception:
            done = False
        state.data["public_task_completed"] = done
        state.data["checker_called"] = False
        try:
            world.close()
        except Exception:
            pass
        return json.dumps({"public_task_completed": done})

    @DatasetReader.register("phase41_closed_reader")
    class ClosedReader(DatasetReader):
        def read_examples(self, _: str | None = None):
            return []

    AppworldPromptedLMModel.populate_template_dictionary = safe_populate
    AppworldAnswerer.generate_answer = safe_answer
    loaded = jsonnet_load(str(JSONNET))
    config = loaded["config"]
    params = config["models"]["action"]["generator_params"]
    params["model"] = "openai/deepseek-flash"
    params["use_cache"] = False
    params["temperature"] = TEMPERATURE
    params["seed"] = SEED
    params["max_tokens"] = MAX_TOKENS
    config["models"]["action"]["prompt_file"] = str(PROMPT)
    for item in config["search"]["stopping_conditions"]:
        if item["type"] == "max_llm_calls":
            item["max_llm_calls"] = MAX_LLM
        if item["type"] == "max_env_calls":
            item["max_env_calls"] = MAX_ENV
    config["reader"] = {"type": "phase41_closed_reader"}
    output_dir = APPWORLD_ROOT / "experiments" / "outputs" / SCRATCH / "recoma_output"
    output_dir.mkdir(parents=True, exist_ok=True)
    system = build_configurable_systems_from_json(config, str(output_dir))
    RUNTIME["system"] = system
    RUNTIME["loader"] = AppworldLoaderModel
    RUNTIME["environment"] = AppworldEnvironmentModel
    RUNTIME["singleton"] = SingletonAppWorld
    RUNTIME["original_loader"] = AppworldLoaderModel.generate_output
    RUNTIME["original_environment"] = AppworldEnvironmentModel.generate_output
    return system


def _scratch_root() -> Path:
    return (APPWORLD_ROOT / "experiments" / "outputs" / SCRATCH).resolve()


def _wipe(world: Any) -> None:
    path = Path(world.output_directory).resolve()
    root = _scratch_root()
    if path != root and root not in path.parents:
        raise RuntimeError("refusing to clean outside the agent scratch")
    for name in ("logs", "dbs", "checkpoints", "misc"):
        folder = path / name
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True, exist_ok=True)


def _remember_exception(state, exc):
    state["exception_type"] = state["exception"] = type(exc).__name__

def _run_agent(system: Any, task: dict[str, Any], llm_state: dict[str, int], episode_id: str) -> dict[str, Any]:
    from appworld.environment import AppWorld
    from experiments.code.recoma.appworld_reader import AppWorldExample
    from recoma.models.core.generator import GenerationOutputs

    state: dict[str, Any] = {
        "business_calls": 0,
        "docs_calls": 0,
        "exception": "",
        "exception_type": "",
        "llm_calls": 0,
        "public_done": False,
        "doc_loop": False,
        "smoke_reached": False,
        "tool_calls": 0,
        "traceback": "",
        "world_closed": False,
        "world_created": False,
    }
    loader = RUNTIME["loader"]
    environment = RUNTIME["environment"]
    singleton = RUNTIME["singleton"]
    original_loader = RUNTIME["original_loader"]
    original_environment = RUNTIME["original_environment"]

    def load(self, search_state):
        result = original_loader(self, search_state)
        world = singleton().world
        state["world_created"] = True
        if getattr(world.task, "ground_truth", None) is not None:
            raise RuntimeError("ground truth is loaded")
        v5 = RUNTIME.get("recorder_v5")
        if v5 is not None:
            v5.attach(world)
            state["v5_attached"] = True
        return result

    def execute(self, search_state):
        if state["tool_calls"] >= MAX_ENV or llm_state["calls"] >= LLM_CAP:
            return GenerationOutputs(outputs=["Execution failed. Tool-call budget reached."])
        node = search_state.get_open_node()
        code = node.input_str if node is not None else ""
        guard = RUNTIME.get("doc_guard")
        v5 = RUNTIME.get("recorder_v5")
        if v5 is not None and not state.get("v5_attached"):
            v5.attach(singleton().world)
            state["v5_attached"] = True

        def produce() -> tuple[Any, Any]:
            if isinstance(guard, DocLoopGuard):
                decision, output = guard.apply(
                    code or "",
                    lambda: original_environment(self, search_state).outputs[0],
                )
                if decision.kind == "terminate":
                    raise PolicyDocLoop()
                return decision, output
            return None, original_environment(self, search_state).outputs[0]

        if v5 is not None:
            holder: dict[str, Any] = {}

            def thunk() -> Any:
                decision, output = produce()
                holder["decision"] = decision
                return output

            output = v5.run_cell(code or "", thunk)
            decision = holder.get("decision")
        else:
            decision, output = produce()
        state["tool_calls"] += 1
        world = singleton().world
        try:
            state["public_done"] = bool(world.task_completed())
        except Exception:
            state["public_done"] = False
        _wipe(world)
        return GenerationOutputs(outputs=[output])

    def count_completion(**kwargs: Any) -> Any:
        if llm_state["calls"] >= LLM_CAP or state["llm_calls"] >= MAX_LLM:
            raise RuntimeError("llm budget reached")
        import recoma.models.impl.lite_llm_generator as generator

        response = RUNTIME["base_completion"](**kwargs)
        v5 = RUNTIME.get("recorder_v5")
        if v5 is not None:
            v5.note_model_turn(kwargs.get("messages"), response)
        state["llm_calls"] += 1
        llm_state["calls"] += 1
        del generator
        return response

    loader.generate_output = load
    environment.generate_output = execute
    import recoma.models.impl.lite_llm_generator as generator

    if "base_completion" not in RUNTIME:
        RUNTIME["base_completion"] = generator.completion
    generator.completion = count_completion
    generator.cached_litellm_call = count_completion
    AppWorld.init_defaults.experiment_name = SCRATCH
    AppWorld.init_defaults.load_ground_truth = False
    example = AppWorldExample(task_id=task["task_id"], task_description="", gold_answer="N/A")
    captured = io.StringIO()
    try:
        with redirect_stdout(captured):
            system.search.predict(example)
    except PolicyDocLoop:
        state["doc_loop"] = True
    except RuntimeError as exc:
        if "ground truth" in str(exc):
            raise
        _remember_exception(state, exc)
    except Exception as exc:
        _remember_exception(state, exc)
    finally:
        loader.generate_output = original_loader
        environment.generate_output = original_environment
        generator.completion = RUNTIME["base_completion"]
        generator.cached_litellm_call = RUNTIME["base_completion"]
        try:
            if singleton._shared_world is not None:
                singleton().world.close()
                state["world_closed"] = True
        except Exception:
            state["world_closed"] = False
        singleton._shared_world = None
        task_dir = _scratch_root() / "tasks" / task["task_id"]
        if task_dir.exists():
            shutil.rmtree(task_dir, ignore_errors=True)
    del captured
    if state["doc_loop"]:
        termination = "AGENT_POLICY_DOC_LOOP"
    elif state["public_done"] or state["smoke_reached"]:
        termination = "public_task_completed" if state["public_done"] else "smoke_reached_business_tool"
    elif state["exception"]:
        termination = "llm_timeout" if "Timeout" in state["exception"] else "environment_exception"
    elif state["llm_calls"] >= MAX_LLM or llm_state["calls"] >= LLM_CAP:
        termination = "max_llm_calls"
    elif state["tool_calls"] >= MAX_ENV:
        termination = "max_env_calls"
    else:
        termination = "agent_stopped"
    return {"episode": {"llm_calls":state["llm_calls"], "termination_reason":termination,
                        "exception_type":state["exception_type"]}}

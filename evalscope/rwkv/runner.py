"""Native EvalScope pipeline with RWKV-specific sample evidence and cache checks."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from evalscope.api.dataset import Dataset, Sample
from evalscope.api.evaluator import TaskState
from evalscope.api.metric import SampleScore
from evalscope.api.model import get_model
from evalscope.config import TaskConfig, load_task_config_snapshot
from evalscope.evaluation_versioning import (
    ResolvedBenchmarkSpec,
    build_evaluation_identity,
    build_generated_evaluation_metadata,
    validate_cached_evaluation_identity,
)
from evalscope.evaluator.evaluator import DefaultEvaluator, _PoolContext, _WorkItem
from evalscope.models.rwkv_compatible import RWKVProfile
from evalscope.models.utils.openai import openai_completion_params
from evalscope.report import Report
from evalscope.run import setup_work_directory, shutdown_sandbox_service_if_enabled
from evalscope.utils.logger import configure_logging, get_logger
from evalscope.utils.model_utils import seed_everything

from .agents import EXTERNAL_CLIENTS, agent_model
from .configs import Benchmark, Endpoint
from .docker_runtime import SWE_DATASETS, docker_workers, prepare_gdpval, prepare_sample, rwkv_benchmark
from .terminal_bench import TERMINAL_BENCH_DATASETS, wrap_terminal_bench


def limit_questions(datasets: dict[str, Dataset], limit: int, repeats: int) -> None:
    """Share a question limit evenly among subsets, retaining complete repeat groups."""
    counts = dict.fromkeys(datasets, 0)
    while limit > 0:
        remaining = limit
        for name, dataset in datasets.items():
            if counts[name] + repeats <= len(dataset):
                counts[name] += repeats
                limit -= 1
                if limit <= 0:
                    break
        if remaining == limit:
            break
    for name, count in counts.items():
        if count:
            datasets[name] = datasets[name][:count]
        else:
            del datasets[name]


class RWKVEvaluator(DefaultEvaluator):
    """Preserve all model turns in EvalScope's incremental prediction cache."""

    route_dir: Path | None = None

    def _collect_work_items(self, dataset_dict: dict[str, Dataset]) -> _PoolContext:
        if isinstance(self.task_config.limit, int):
            limit_questions(dataset_dict, self.task_config.limit, self.task_config.repeats)
        if self.use_cache:
            for subset, dataset in dataset_dict.items():
                path = Path(self.cache_manager.get_prediction_cache_path(subset))
                if not path.exists():
                    continue
                with path.open() as rows:
                    for line in rows:
                        row = json.loads(line)
                        index = row['index']
                        if not 0 <= index < len(dataset) or dataset[index].id != index:
                            raise ValueError(f'Unexpected cached sample ID in {path}')
                        validate_calls(row, self.task_config)
        context = super()._collect_work_items(dataset_dict)
        if self.benchmark_name == 'gdpval' and any(item.needs_predict for item in context.work_items):
            prepare_gdpval(self.benchmark)
        return context

    def _run_pool(self, context: _PoolContext) -> dict[str, list[tuple[TaskState, SampleScore | None]]]:
        if self.benchmark_name != 'scicode' or not context.work_items:
            return super()._run_pool(context)
        # ms_enclave starts the pool one container at a time. Overlap that work with the first generations.
        with ThreadPoolExecutor(max_workers=1) as warmup:
            ready = warmup.submit(self.benchmark.ensure_sandbox_ready)
            results = super()._run_pool(context)
            ready.result()
            return results

    def _process_work_item(self, item: _WorkItem, model_prediction_dir: str) -> tuple[TaskState, SampleScore | None]:
        if item.needs_predict:
            prepare_sample(self.benchmark, item.sample)
        elif self.benchmark_name in SWE_DATASETS:
            # A cached patch still needs a clean grading container, possibly on a different host.
            prepare_sample(self.benchmark, self.benchmark.test_dataset[item.subset][item.task_state.sample_id])
        return super()._process_work_item(item, model_prediction_dir)

    def _predict_sample(self, sample: Sample, model_prediction_dir: str) -> TaskState:
        api = self.model.api.for_sample(sample.id % self.task_config.repeats)
        with agent_model(api, self.benchmark_name, self.task_config, self.route_dir) as model:
            state = self.benchmark.run_inference(model=model, sample=sample, output_dir=model_prediction_dir)
        if not api.calls:
            raise ValueError('No captured RWKV requests for this sample')
        state.output.metadata = {**(state.output.metadata or {}), 'rwkv': api.calls}
        return state

    def _persist_result(self, item: _WorkItem, task_state: TaskState, sample_score: SampleScore | None) -> None:
        super()._persist_result(item, task_state, sample_score)
        # Long Harbor histories can be hundreds of MB per trial. Aggregation only reads the persisted scores.
        if self.benchmark_name in TERMINAL_BENCH_DATASETS and sample_score is not None:
            if task_state.output and task_state.output.metadata:
                task_state.output.metadata.pop('rwkv', None)

    def _review_task_state(self, task_state: TaskState) -> SampleScore:
        result = super()._review_task_state(task_state)
        calls = (task_state.output.metadata or {}).get('rwkv') or []
        failure = calls[-1]['failure'] if calls else 'missing_rwkv_calls'
        score = result.score
        is_agent = len(calls) > 1 or bool(task_state.agent_trace) or bool(calls and calls[0]['request'].get('tools'))
        passed_verifier = score.value.get('pass', score.value.get('success', score.main_value)) == 1
        if failure or (not score.extracted_prediction and not (is_agent and passed_verifier)):
            score.metadata = {
                **(score.metadata or {}),
                'extraction_failure': failure or 'no_extracted_answer',
            }
        return result


def validate_calls(row: dict, task: TaskConfig) -> list[dict]:
    """Validate the sample evidence before cache replay or publication."""
    calls = row['model_output']['metadata']['rwkv']
    if not calls or row['model'] != task.model:
        raise ValueError('Incompatible RWKV model or missing calls')
    profile = RWKVProfile(**task.model_args, max_tokens=task.generation_config.max_tokens)
    seed = task.seed + row['index'] % task.repeats
    for call in calls:
        request, response = call['request'], call['response']
        tools = bool(request.get('tools'))
        expected = openai_completion_params(task.model, profile.generation(seed, tools), tools, task.api_url)
        expected.update(expected.pop('extra_body'))
        if (
            any(request.get(k) != v for k, v in expected.items())
            or not request['messages']
            or not (response.get('prompt_text') or '').strip()
            or not response.get('usage')
            or response['choices'][0].get('finish_reason') in (None, '', 'error')
        ):
            raise ValueError('Incompatible or incomplete RWKV prediction')
    return calls


def evaluate(endpoint: Endpoint, spec: Benchmark, task: TaskConfig, route_dir: Path | None = None) -> Report:
    """Run a single native benchmark using the registered adapter, scorer, cache and report."""
    seed_everything(task.seed)
    outputs = setup_work_directory(task)
    configure_logging(False, os.path.join(outputs.logs_dir, 'eval_log.log'))
    adapter_config = task
    if spec.dataset in EXTERNAL_CLIENTS:
        # These wrappers read a base URL directly. Let them use the per-sample client address.
        adapter_config = task.model_copy(deep=True)
        adapter_config.api_url = None
        if spec.dataset == 'claw_eval':
            judge = adapter_config.judge.models[0]
            judge.api_url = None
            judge.api_key = None
    adapter = rwkv_benchmark(spec.dataset, adapter_config, ctx_len=endpoint.ctx_len)
    if spec.dataset in TERMINAL_BENCH_DATASETS:
        adapter = wrap_terminal_bench(adapter, endpoint.ctx_len)
    adapter.validate_judge_strategy()
    model = get_model(
        model=task.model,
        eval_type=task.eval_type,
        base_url=task.api_url,
        api_key=os.environ[endpoint.api_key[2:-1]],
        config=task.generation_config,
        model_args=task.model_args,
        memoize=False,
    )
    try:
        concurrency = model.api.gateway.discover()
        task.generation_config.batch_size = concurrency
        task.eval_batch_size = docker_workers(spec.dataset, concurrency)
        get_logger().info(f'RWKV {spec.dataset} sample workers={task.eval_batch_size}, gateway={concurrency}')
        adapter_config.eval_batch_size = task.eval_batch_size
        adapter_config.generation_config.batch_size = concurrency
        specs = {spec.dataset: ResolvedBenchmarkSpec.from_adapter(adapter, task)}
        versions = {spec.dataset: adapter.benchmark_meta.evaluation_version}
        identity = build_evaluation_identity(specs, versions, task)
        benchmark_identity = identity.benchmarks[spec.dataset]
        configuration = {'model': endpoint.model_dump(), 'benchmark': spec.model_dump()}
        snapshot = Path(outputs.configs_dir) / 'task_config.yaml'
        if task.use_cache:
            previous = load_task_config_snapshot(str(snapshot))
            if not previous or previous.get('rwkv') != configuration or previous.get('limit') != task.limit:
                raise ValueError('Missing or incompatible RWKV cache identity')
            sources = validate_cached_evaluation_identity(previous, identity, task.rerun_review)
            benchmark_identity.cache_source = sources.get(spec.dataset)
            benchmark_identity.review_pending = task.rerun_review
        elif snapshot.exists():
            raise FileExistsError(f'{snapshot} exists. Use --use-cache to resume.')

        def save_snapshot() -> None:
            generated = build_generated_evaluation_metadata(specs, identity)
            generated['rwkv'] = configuration
            task.dump_yaml(outputs.configs_dir, generated, strict=True)

        save_snapshot()
        evaluator = RWKVEvaluator(adapter, model, outputs, task)
        evaluator.route_dir = route_dir
        report = evaluator.eval()
        if (
            not isinstance(report, Report)
            or report.execution_summary.incomplete
            or report.execution_summary.errored
            or report.score is None
        ):
            raise ValueError(f'Incomplete EvalScope report for {spec.selector}')
        if benchmark_identity.review_pending:
            benchmark_identity.review_pending = False
            save_snapshot()
        return report
    finally:
        model.api.gateway.close()
        shutdown_sandbox_service_if_enabled(task)

from copy import deepcopy
from pathlib import Path

import pytest
from pydantic import ValidationError

from evalscope.api.dataset import MemoryDataset, Sample
from evalscope.api.registry import BENCHMARK_REGISTRY, get_benchmark
from evalscope.benchmarks.automation_bench import automation_bench_adapter
from evalscope.benchmarks.terminal_bench import terminal_bench_adapter
from evalscope.rwkv.configs import Benchmark, Endpoint, read_benchmarks, read_models
from evalscope.rwkv.runner import limit_questions

MODELS = read_models(Path('configs/models.toml'))
SPECS = {spec.selector: spec for spec in read_benchmarks(Path('configs/benchmarks.toml'))}

# Version, source, split, subset count, primary metric, runtime, judge, generation profile, step limit.
CONTRACTS = """
live_code_bench 1.2 evalscope/livecodebench_code_generation_lite_parquet test 1 accuracy none rule long 0
scicode 1.2 evalscope/SciCode test 1 main_problem_pass_rate docker rule long 0
swe_bench_pro 1.1 ScaleAI/SWE-bench_Pro test 1 accuracy docker rule tools 250
swe_bench_verified_agentic 1.0 princeton-nlp/SWE-bench_Verified test 1 accuracy docker rule tools 250
swe_bench_multilingual_agentic 1.0 SWE-bench/SWE-bench_Multilingual test 1 accuracy docker rule tools 250
nl2repobench 1.0 evalscope/NL2RepoBench-Index test 104 test_pass_rate e2b rule tools 300
terminal_bench_v2 1.1 https://hub.harborframework.com/datasets/terminal-bench/terminal-bench-2/latest test 1 accuracy external_docker rule short 0
terminal_bench_v2_1 1.1 https://hub.harborframework.com/datasets/terminal-bench/terminal-bench-2-1/latest test 1 accuracy external_docker rule short 0
terminal_bench_v4_1 1.0 evalscope/terminal-bench test 1 accuracy external_docker rule short 0
deep_swe 1.0 evalscope/deep-swe test 1 accuracy external_docker rule tools 0
swe_atlas_qna 1.1 ScaleAI/SWE-Atlas-QnA test 1 resolve_rate docker llm tools 250
mcp_atlas 1.0 ScaleAI/MCP-Atlas train 1 pass_rate none llm tools 100
browsecomp 1.0 evalscope/browse_comp test 1 is_correct none rule short 0
skillsbench 1.0 skillsbench None 1 normalized_score docker rule tools 0
claw_eval 1.0 claw-eval/Claw-Eval test 2 judge_score external_docker llm tools 0
automation_bench 1.0 https://github.com/zapier/AutomationBench test 6 pass_rate none rule tools 0
toolathlon 1.1 https://github.com/hkust-nlp/Toolathlon test 1 accuracy toolathlon rule tools 0
draco 1.0 evalscope/DRACO test 10 normalized_score none llm tools 30
gdpval 1.0 openai-mirror/gdpval train 1 submission_ready docker rule tools 250
job_bench 1.1 evalscope/job-bench main 1 normalized_score docker llm tools 250
researchrubrics 1.0 evalscope/researchrubrics train 1 compliance_score none llm tools 50
aime26 1.2 evalscope/aime26 test 1 accuracy none rule long 0
hmmt26 1.2 evalscope/hmmt_feb_2026 train 1 accuracy none rule long 0
imo_answerbench 1.2 evalscope/imo-answerbench train 4 accuracy none rule long 0
hle 1.0 cais/hle test 8 accuracy none llm long 0
health_bench_professional 1.0 evalscope/HealthBench-Professional test 1 overall_score_length_adjusted none llm short 0
longbench_v2 1.0 ZhipuAI/LongBench-v2 train 3 accuracy none rule short 0
openai_mrcr 1.1 openai-mirror/mrcr train 1 mrcr_score none rule short 0
aa_lcr 1.1 evalscope/AA-LCR test 1 accuracy none llm short 0
claw_eval:pass_hat_k 1.0 claw-eval/Claw-Eval test 2 pass_hat_k external_docker llm tools 0
job_bench:easy 1.1 evalscope/job-bench easy 1 normalized_score docker llm tools 250
""".strip().splitlines()
REVISIONS = {
    'nl2repobench': 'baa9dcd0c6b6bce38f8cafdd6f29879422891fdf',
    'draco': '70b096532524446da5e914694b0658a655131a33',
    'terminal_bench_v4_1': 'v4.1.0',
    'health_bench_professional': 'de2a232eec6ea7f7806d369f71b99ec9883a4769',
}


@pytest.fixture
def runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    # Use native metadata mode to skip fetching external repos and importing execution engines.
    monkeypatch.setenv('BUILD_DOC', '1')
    monkeypatch.setattr(terminal_bench_adapter, 'version', lambda name: '0.28.0')
    monkeypatch.setattr(automation_bench_adapter, 'ensure_automation_bench_runtime', lambda: None)
    for key in ('E2B_API_KEY', 'JUDGE_MODEL', 'JUDGE_API_KEY', 'SKILLSBENCH_TASKS_DIR', 'E2B_GRADER_TEMPLATE'):
        monkeypatch.setenv(key, f'dummy-{key}')
    for key in ('JUDGE_API_URL', 'SEARCH_MCP_URL'):
        monkeypatch.setenv(key, 'https://stub.invalid/v1')


@pytest.mark.parametrize('contract', CONTRACTS, ids=[line.split()[0] for line in CONTRACTS])
def test_contract(contract: str, runtime: None, tmp_path: Path) -> None:
    selector, version, source, split, count, metric, engine, judge, profile, steps = contract.split()
    spec = SPECS[selector]
    before = deepcopy(BENCHMARK_REGISTRY.get(spec.dataset))
    task = spec.task(MODELS[0], tmp_path, 10, False, False)
    adapter = get_benchmark(spec.dataset, task)
    adapter.validate_judge_strategy()
    meta = adapter.benchmark_meta
    assert meta.dataset_id == source and str(meta.eval_split) == split
    assert meta.dataset_revision == REVISIONS.get(selector)
    assert meta.evaluation_version == f'v{version}' and len(adapter.subset_list) == int(count)
    if int(steps):
        assert adapter.max_steps_default == int(steps)
    first = meta.metric_list[0]
    primary = (
        meta.primary_metric.name if meta.primary_metric else next(iter(first)) if isinstance(first, dict) else first
    )
    assert (spec.metric or primary) == metric
    assert spec.judge == judge and bool(task.judge.models) == (judge == 'llm')
    assert spec.sandbox == engine
    if engine in ('docker', 'e2b'):
        assert task.sandbox.enabled and task.sandbox.engine == engine
    assert spec.cot_mode == 'CoT' and task.eval_type == 'rwkv_api'
    assert task.generation_config.max_tokens == (24576 if profile == 'long' else 4096)
    assert spec.prompt_template == ('function_calling' if profile == 'tools' else 'assistant')
    assert task.repeats == (3 if metric == 'pass_hat_k' else 1)
    if spec.dataset == 'claw_eval':
        assert adapter.subset_list == ['general', 'multi_turn'] and metric in meta.metric_list
    elif selector == 'live_code_bench':
        assert adapter.subset_list == ['release_v6'] and not adapter.use_sandbox
        assert adapter.extract_answer('```\na\n```\n```python\nb\n```', None) == 'b'
        assert adapter.extract_answer('~~~', None) == ''
    elif selector == 'hle':
        image = Sample(input='Q', metadata={'has_image': True})
        assert not adapter.sample_filter(image) and get_benchmark('hle').sample_filter(image)
    elif selector == 'toolathlon':
        assert len(adapter.load()[0]['default'][0].metadata['task_list']) == 10
    elif selector.startswith('terminal_bench'):
        assert adapter.agent_name == 'terminus-2' and adapter.environment_type == 'docker'
        if selector == 'terminal_bench_v4_1':
            assert adapter.max_turns == 200 and adapter.agent_timeout_sec == 1800.0
    elif selector == 'deep_swe':
        assert adapter.pier_agent_kwargs == {'provider': 'openai', 'model_class': 'litellm'}
    elif selector == 'nl2repobench':
        assert adapter.extra_params['grader_template'] == 'dummy-E2B_GRADER_TEMPLATE'
    elif selector == 'automation_bench':
        assert adapter._resolve_api_protocol() == 'chat_completions' and adapter._resolve_max_turns() == 50
    elif selector == 'draco':
        assert task.agent_config.mcp_servers[0].url == 'https://stub.invalid/v1'
    elif selector == 'skillsbench':
        assert task.agent_config.tools == ['bash'] and task.agent_config.max_steps == 10
    assert BENCHMARK_REGISTRY.get(spec.dataset) == before


def test_manifests() -> None:
    assert set(SPECS) == {row.split()[0] for row in CONTRACTS}
    assert len({s.dataset for s in SPECS.values()}) == 29
    assert [m.model_name for m in MODELS] == [f'rwkv7-g1n-{s}b' for s in (1.5, 2.9, 7.2, 13.3)]
    for model in MODELS:
        assert model.ctx_len == 32768 and not model.is_preview and model.url == 'https://i.rwkvos.com'
        assert model.api_key == '$' + '{RWKV_INFERENCE_API_KEY}'
    data = MODELS[0].model_dump()
    with pytest.raises(ValidationError):
        Endpoint(**(data | {'api_key': 'literal'}))
    with pytest.raises(ValidationError):
        Endpoint(**(data | {'model_name': 'rwkv7-g1h-7.2b-20260710-ctx10240.pth'}))
    test = Endpoint(**(data | {'model_name': 'rwkv7a-g1o-preview-7.2b', 'is_preview': True}))
    assert test.identity() == dict(
        arch_version='rwkv7a', data_version='G1o', param_size='7.2b', is_preview=True, ctx_len=32768
    )
    with pytest.raises(ValidationError):
        Benchmark(**(SPECS['claw_eval:pass_hat_k'].model_dump() | {'repeats': 1}))


def test_repeat_limits() -> None:
    subsets = {key: MemoryDataset([Sample(input=key, id=i, group_id=i // 3) for i in range(30)]) for key in 'abcd'}
    limit_questions(subsets, 10, 3)
    assert [len(ds) for ds in subsets.values()] == [9, 9, 6, 6]
    assert all(ds[-1].id == len(ds) - 1 for ds in subsets.values())


def test_pass_hat_report(runtime: None, tmp_path: Path) -> None:
    from evalscope.api.metric import AggScore

    spec = SPECS['claw_eval:pass_hat_k']
    model = MODELS[0]
    adapter = get_benchmark(spec.dataset, spec.task(model, tmp_path, 10, False, False))
    metrics = [
        AggScore(score=value, metric_name=name, aggregation='mean', num=5)
        for name, value in [('judge_score', 0.6), ('pass_at_k', 0.8), ('pass_hat_k', 0.2), ('error_rate', 0.0)]
    ]
    report = adapter.generate_report({'general': metrics, 'multi_turn': metrics}, model.model_name, str(tmp_path))
    assert spec.score(report) == 0.2
    assert SPECS['claw_eval'].score(report) == 0.6


def test_selection(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import sys
    from unittest.mock import Mock

    from evalscope.rwkv import cli

    queue = Mock()
    monkeypatch.setattr(cli, '_queue', queue)
    args = [
        'rwkv',
        '--models',
        'configs/models.toml',
        '--benchmarks',
        'configs/benchmarks.toml',
        '--only',
        'job_bench:easy,claw_eval:pass_hat_k',
        '--model-name',
        MODELS[0].model_name,
        '--scoreboard',
        'production',
        '--use-cache',
        str(tmp_path),
        '--limit',
        '10',
        '--rerun-review',
        '--no-upload',
    ]
    monkeypatch.setattr(sys, 'argv', args)
    cli.main()
    model, specs, parsed, root = queue.call_args.args
    assert root == tmp_path and model == MODELS[0] and parsed.limit == 10
    assert parsed.no_upload and parsed.rerun_review and parsed.scoreboard == 'production'
    assert {s.selector for s in specs} == {'claw_eval:pass_hat_k', 'job_bench:easy'}
    args[6] = 'mmmu'
    with pytest.raises(SystemExit):
        cli.main()
    queue.assert_called_once()


def test_spawned_model_queues(tmp_path: Path) -> None:
    import subprocess
    import sys

    # Fail before inference in each child. This exercises package entry point pickling and queue isolation.
    result = subprocess.run(
        [
            sys.executable,
            '-m',
            'evalscope.rwkv',
            '--only',
            'aime26,hmmt26',
            '--use-cache',
            str(tmp_path),
            '--rerun-review',
            '--no-upload',
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 1
    for model in MODELS:
        for selector in ('aime26', 'hmmt26'):
            assert f'{model.model_name} {selector} failed (ValueError)' in result.stdout

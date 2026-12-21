"""Exercise Docker scheduling with local files, mock commands and native adapter metadata."""

import asyncio
import multiprocessing
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event
from types import SimpleNamespace
from typing import Any
from unittest.mock import ANY, AsyncMock, Mock, patch

import pytest

from evalscope.api.dataset import DatasetDict, MemoryDataset, Sample
from evalscope.api.registry import get_benchmark
from evalscope.api.sandbox import docker_image
from evalscope.benchmarks.swe_bench import swe_bench_agentic_adapter
from evalscope.benchmarks.swe_bench_pro import utils as pro
from evalscope.evaluator.evaluator import DefaultEvaluator, _WorkItem
from evalscope.rwkv import docker_runtime as runtime
from evalscope.rwkv import terminal_bench
from evalscope.rwkv.runner import RWKVEvaluator
from tests.rwkv.test_configs import MODELS, SPECS


def test_worker_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('RWKV_SANDBOX_POOL_SIZE', raising=False)
    for name in ('skillsbench', 'deep_swe', 'gdpval', 'swe_bench_pro'):
        assert runtime.docker_workers(name, 538) == 16
        assert runtime.docker_workers(name, 5) == 5
    slots = [runtime.docker_workers(name, 538) for name in sorted(terminal_bench.TERMINAL_BENCH_DATASETS)]
    assert slots == [48, 32, 24]
    monkeypatch.setenv('RWKV_SANDBOX_POOL_SIZE', '31')
    assert runtime.docker_workers('swe_bench_verified_agentic', 538) == 31
    for name in ('scicode', 'automation_bench', 'browsecomp'):
        assert runtime.docker_workers(name, 538) == 538
    monkeypatch.setenv('RWKV_SANDBOX_POOL_SIZE', '0')
    with pytest.raises(ValueError, match='positive'):
        runtime.docker_workers('swe_bench_multilingual_agentic', 538)


def _image_worker(root: Path, start: Any, context: str | None) -> None:
    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        assert kwargs['timeout'] > 0
        if command[1] == 'image':
            return subprocess.CompletedProcess(command, int(not (root / 'ready').exists()))
        if context:
            assert command[:6] == ['docker', 'buildx', 'build', '--load', '--tag', 'example:1']
            assert command[-1] == context
        else:
            assert command == ['docker', 'pull', 'example:1']
        (root / 'ready').touch(exist_ok=False)
        return subprocess.CompletedProcess(command, 0)

    with patch.object(runtime, 'DEFAULT_EVALSCOPE_CACHE_DIR', root), patch.object(subprocess, 'run', run):
        start.wait(timeout=30)
        reused = runtime.prepare_image('example:1', context=context)
        (root / str(reused)).touch(exist_ok=False)


def _checkout_worker(root: Path, start: Any) -> None:
    repo = root / 'SWE-bench_Pro-os'
    head = repo / 'HEAD'

    def git(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        if command[1] == 'rev-parse':
            return subprocess.CompletedProcess(command, 0, stdout=head.read_text())
        if command[1] == 'fetch':
            (repo / 'index.lock').touch(exist_ok=False)
        else:
            assert command == ['git', 'checkout', '--quiet', pro.PINNED_COMMIT]
            (repo / 'checkout').touch(exist_ok=False)
            head.write_text(pro.PINNED_COMMIT)
            (repo / 'index.lock').unlink()
        return subprocess.CompletedProcess(command, 0)

    task = SPECS['swe_bench_pro'].task(MODELS[0], root, 1, False, False)
    with (
        patch.object(runtime, 'DEFAULT_EVALSCOPE_CACHE_DIR', root),
        patch.object(pro, 'DEFAULT_CACHE_DIR', repo),
        patch.object(subprocess, 'run', git),
    ):
        start.wait(timeout=30)
        assert runtime.rwkv_benchmark('swe_bench_pro', task).repo_path == str(repo)


@pytest.mark.parametrize('operation', ['pull', 'build', 'checkout'])
def test_shared_resources_across_model_processes(tmp_path: Path, operation: str) -> None:
    ctx = multiprocessing.get_context('spawn')
    start = ctx.Barrier(2)
    if operation == 'checkout':
        repo = tmp_path / 'SWE-bench_Pro-os'
        (repo / '.git').mkdir(parents=True)
        (repo / 'HEAD').write_text('old-revision')
        workers = [ctx.Process(target=_checkout_worker, args=(tmp_path, start)) for _ in range(2)]
    else:
        context = 'ctx' if operation == 'build' else None
        workers = [ctx.Process(target=_image_worker, args=(tmp_path, start, context)) for _ in range(2)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=60)
        assert worker.exitcode == 0
    if operation == 'checkout':
        assert (repo / 'checkout').exists() and not (repo / 'index.lock').exists()
    else:
        assert (tmp_path / 'True').exists() and (tmp_path / 'False').exists()


def test_buildx_uses_proxy_names_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runtime, 'DEFAULT_EVALSCOPE_CACHE_DIR', tmp_path)
    with patch.dict('os.environ', {'HTTPS_PROXY': 'http://proxy.invalid', 'no_proxy': 'localhost'}, clear=True):
        with patch.object(subprocess, 'run') as run:
            runtime.prepare_image('example:1', context='ctx', force=True)
    assert run.call_args.args[0][6:] == ['--build-arg', 'HTTPS_PROXY', '--build-arg', 'no_proxy', 'ctx']
    with patch.dict(
        'os.environ',
        {'HTTPS_PROXY': 'http://127.0.0.1:7890', 'http_proxy': 'http://localhost:7890', 'NO_PROXY': 'localhost'},
        clear=True,
    ):
        with patch.object(subprocess, 'run') as run:
            runtime.prepare_image('example:1', context='ctx', force=True)
    assert run.call_args.args[0][6:] == ['ctx']


def test_parallel_build_limit_and_retry(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(runtime, 'DEFAULT_EVALSCOPE_CACHE_DIR', tmp_path)
    building = Barrier(8)
    commands = []

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        commands.append(command)
        if building.wait(timeout=10) == 0:
            assert not runtime._IMAGE_SLOTS.acquire(blocking=False)
        building.wait(timeout=10)
        return subprocess.CompletedProcess(command, 0)

    with patch.object(subprocess, 'run', side_effect=subprocess.CalledProcessError(1, 'build')):
        with pytest.raises(subprocess.CalledProcessError):
            runtime.prepare_image('task:0', context='ctx', force=True)
    with patch.object(subprocess, 'run', run), ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(runtime.prepare_image, f'task:{i}', context='ctx', force=True) for i in range(8)]
        assert not any(future.result(timeout=15) for future in futures)
    assert all(cmd[:5] == ['docker', 'buildx', 'build', '--load', '--tag'] for cmd in commands)


def test_skillsbench_native_tag_and_lazy_build(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv('SKILLSBENCH_TASKS_DIR', str(tmp_path))
    task = SPECS['skillsbench'].task(MODELS[0], tmp_path, 1, False, False)
    before = get_benchmark('skillsbench', task)
    adapter = runtime.rwkv_benchmark('skillsbench', task)
    directory = tmp_path / 'task'
    (directory / 'environment').mkdir(parents=True)
    (directory / 'environment' / 'Dockerfile').write_text('FROM scratch\nWORKDIR /app\n')
    (directory / 'task.md').write_text('List files')
    prepare = Mock(return_value=True)
    monkeypatch.setattr(runtime, 'prepare_image', prepare)
    monkeypatch.setattr(docker_image, 'should_build_docker_image', lambda tag: False)
    try:
        sample = adapter._task_to_sample(directory, 0)
        expected = before._task_to_sample(directory, 0)
        prepare.assert_not_called()
        runtime.prepare_sample(adapter, sample)
        prepare.assert_called_once_with(expected.metadata['image_tag'], context=adapter._build_contexts[0], force=False)
        assert sample.metadata == expected.metadata
        assert type(before) is type(get_benchmark('skillsbench', task)) and type(before) is not type(adapter)
    finally:
        adapter.finalize()
        before.finalize()


@pytest.mark.parametrize('dataset', ['swe_bench_verified_agentic', 'swe_bench_multilingual_agentic'])
def test_swe_native_tools_and_image(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, dataset: str) -> None:
    monkeypatch.setattr(swe_bench_agentic_adapter, 'check_import', Mock())
    task = SPECS[dataset].task(MODELS[0], tmp_path, 1, False, False)
    before = get_benchmark(dataset, task)
    adapter = runtime.rwkv_benchmark(dataset, task)
    adapter.force_arch = 'x86_64'
    sample = Sample(input='Fix it', metadata={'instance_id': 'Org__Repo-1'})
    adapter.test_dataset = DatasetDict({'default': MemoryDataset([sample])})
    adapter._post_process_samples()
    assert before.build_docker_images and get_benchmark(dataset, task).build_docker_images
    assert [tool.name for tool in sample.tools] == ['bash']
    with patch.object(runtime, 'prepare_image') as prepare:
        runtime.prepare_sample(adapter, sample)
        prepare.assert_called_once_with('swebench/sweb.eval.x86_64.org_1776_repo-1:latest', build_missing=ANY)
        with patch('evalscope.benchmarks.swe_bench.build_images.build_images') as build:
            prepare.call_args.kwargs['build_missing']()
            assert list(build.call_args.kwargs['samples']) == [sample]
    assert sample.metadata['docker_image'] == prepare.call_args.args[0]


def test_swe_pro_pinned_checkout(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(runtime, 'DEFAULT_EVALSCOPE_CACHE_DIR', tmp_path)
    monkeypatch.setattr(pro, 'DEFAULT_CACHE_DIR', tmp_path)
    (tmp_path / '.git').mkdir()
    task = SPECS['swe_bench_pro'].task(MODELS[0], tmp_path, 1, False, False)
    with patch.object(subprocess, 'run', return_value=SimpleNamespace(returncode=0, stdout=pro.PINNED_COMMIT)) as git:
        adapter = runtime.rwkv_benchmark('swe_bench_pro', task)
    assert git.call_count == 1 and adapter.repo_path == str(tmp_path)
    assert adapter.extra_params['swe_bench_pro_repo_path'] == ''
    with patch.object(runtime, 'prepare_image') as prepare:
        runtime.prepare_sample(adapter, Sample(input='Fix', metadata={'docker_image': 'org/instance:tag'}))
        prepare.assert_called_once_with('org/instance:tag', platform='linux/amd64')


def test_review_only_prepares_swe_but_skips_agent_only_images() -> None:
    evaluator = object.__new__(RWKVEvaluator)
    sample = Sample(id=0, input='Fix')
    evaluator.benchmark = SimpleNamespace(test_dataset={'default': [sample]})
    item = _WorkItem(subset='default', task_state=SimpleNamespace(sample_id=0))
    with patch.object(DefaultEvaluator, '_process_work_item'), patch('evalscope.rwkv.runner.prepare_sample') as prepare:
        evaluator.benchmark_name = 'skillsbench'
        evaluator._process_work_item(item, 'unused')
        prepare.assert_not_called()
        evaluator.benchmark_name = 'swe_bench_verified_agentic'
        evaluator._process_work_item(item, 'unused')
        prepare.assert_called_once_with(evaluator.benchmark, sample)


def test_gdpval_image_failure_and_references(tmp_path: Path) -> None:
    task = SPECS['gdpval'].task(MODELS[0], tmp_path, 1, False, False)
    adapter = runtime.rwkv_benchmark('gdpval', task)
    assert not adapter.download_reference_files and get_benchmark('gdpval', task).download_reference_files
    with patch.object(runtime, 'prepare_image', side_effect=[RuntimeError('failed'), True]) as build:
        with pytest.raises(RuntimeError, match='failed'):
            runtime.prepare_gdpval(adapter)
        assert not adapter._docker_image_checked
        runtime.prepare_gdpval(adapter)
        adapter._ensure_docker_image()
        assert build.call_count == 2 and adapter.docker_image == build.call_args.args[0]
    sample = Sample(input='Read', metadata={'reference_files': ['file']})
    with patch.object(runtime.DatasetHub, 'download_file', return_value='/data/file'):
        runtime.prepare_sample(adapter, sample)
    assert sample.metadata['host_reference_files'] == ['/data/file']


def test_pier_and_harbor_prebuilt_images(tmp_path: Path) -> None:
    path = tmp_path / 'task.toml'
    path.write_text('[environment]\ndocker_image = "repo/pier:1"\n')
    with patch.object(runtime, 'prepare_image') as prepare:
        runtime.prepare_sample(SimpleNamespace(name='deep_swe'), Sample(input='Fix', metadata={'task_toml_path': path}))
        prepare.assert_called_once_with('repo/pier:1')
    config = SimpleNamespace(
        environment=SimpleNamespace(docker_image='agent'),
        verifier=SimpleNamespace(environment=SimpleNamespace(docker_image='verifier')),
    )
    with patch.object(terminal_bench, 'prepare_image') as prepare:
        asyncio.run(terminal_bench._prepare_trial_images(config))
        assert sorted(call.args[0] for call in prepare.call_args_list) == ['agent', 'verifier']


def test_scicode_pool_overlaps_generation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(runtime, 'DEFAULT_EVALSCOPE_CACHE_DIR', tmp_path)
    task = SPECS['scicode'].task(MODELS[0], tmp_path, 1, False, False)
    adapter = runtime.rwkv_benchmark('scicode', task)
    evaluator = object.__new__(RWKVEvaluator)
    evaluator.benchmark_name = adapter.name
    evaluator.benchmark = adapter
    started, generating = Event(), Event()

    def warm() -> None:
        started.set()
        assert generating.wait(timeout=5)

    def run(*args: Any) -> dict:
        assert started.wait(timeout=5)
        generating.set()
        return {}

    adapter._backend = Mock(is_ready=Mock(return_value=False), start=warm)
    monkeypatch.setattr(DefaultEvaluator, '_run_pool', run)
    assert evaluator._run_pool(SimpleNamespace(work_items=[object()])) == {}
    assert type(adapter) is not type(get_benchmark('scicode', task))


def test_scicode_releases_only_idle_pool_concurrently(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    task = SPECS['scicode'].task(MODELS[0], tmp_path, 1, False, False)
    adapter = runtime.rwkv_benchmark('scicode', task)
    started = set()

    async def delete(sid: str) -> None:
        started.add(sid)
        await asyncio.sleep(0)
        assert started == {'a', 'b'}

    manager = SimpleNamespace(_sandbox_pool=['a', 'b'], delete_sandbox=delete)
    adapter._get_backend()._pool_handle = SimpleNamespace(manager=manager)
    monkeypatch.setattr(runtime, 'get_sandbox_service', lambda: SimpleNamespace(_run_sync=asyncio.run))
    adapter.sandbox_finalize()
    assert started == {'a', 'b'} and adapter.sandbox_manager is None


def test_harbor_releases_journal_only_after_persistence(monkeypatch: pytest.MonkeyPatch) -> None:
    evaluator = object.__new__(RWKVEvaluator)
    evaluator.benchmark_name = 'terminal_bench_v2'
    state = SimpleNamespace(output=SimpleNamespace(metadata={'rwkv': ['turn'], 'preserved': 1}))
    saved = {}

    def persist(self: DefaultEvaluator, item: Any, state: Any, score: Any) -> None:
        saved.update(state.output.metadata)

    monkeypatch.setattr(DefaultEvaluator, '_persist_result', persist)
    evaluator._persist_result(Mock(), state, Mock())
    assert saved['rwkv'] == ['turn'] and state.output.metadata == {'preserved': 1}


def test_pier_job_reuses_generated_agent_image(tmp_path: Path) -> None:
    class DockerEnvironment:
        async def start(self, force_build: bool) -> None:
            assert not force_build and self.agent_install_spec is None
            assert self.task_env_config.docker_image == self._env_vars.prebuilt_image_name

        async def stop(self, delete: bool) -> None:
            self.super_stopped = delete

    trial = SimpleNamespace(
        AgentConfig=SimpleNamespace,
        EnvironmentConfig=SimpleNamespace,
        TaskConfig=SimpleNamespace,
        VerifierConfig=SimpleNamespace,
    )
    result = {'trial_results': [{'verifier_result': {'rewards': {'reward': 0}}}]}
    job = SimpleNamespace(run=AsyncMock(return_value=Mock(model_dump=Mock(return_value=result))))
    create = AsyncMock(return_value=job)
    modules = {
        'pier.environments.docker.docker': SimpleNamespace(DockerEnvironment=DockerEnvironment),
        'pier.models.trial.config': trial,
        'pier.models.job.config': SimpleNamespace(JobConfig=SimpleNamespace),
        'pier.job': SimpleNamespace(Job=SimpleNamespace(create=create)),
    }
    task = SPECS['deep_swe'].task(MODELS[0], tmp_path, 2, False, False)
    before = get_benchmark('deep_swe', task)
    with patch.dict(sys.modules, modules):
        adapter = runtime.rwkv_benchmark('deep_swe', task, ctx_len=MODELS[0].ctx_len)
        model = SimpleNamespace(name=MODELS[0].model_name)
        adapter._run_pier_job(model, Sample(input='Fix', metadata={'task_id': 'task', 'task_path': str(tmp_path)}))
        config = create.await_args.args[0]
        assert config.environment.import_path == 'evalscope.rwkv.deep_swe:RWKVPierDockerEnvironment'
        assert config.agents[0].model_name == f'openai/{model.name}' and config.tasks[0].path == tmp_path
        assert f'context_window: {MODELS[0].ctx_len}' in config.agents[0].kwargs['config_yaml']
        assert type(before) is type(get_benchmark('deep_swe', task)) and type(before) is not type(adapter)
        from evalscope.rwkv.deep_swe import RWKVPierDockerEnvironment

        dockerfile = tmp_path / 'Dockerfile'
        with patch('evalscope.rwkv.deep_swe.prepare_image') as prepare:
            for _ in range(2):
                env = RWKVPierDockerEnvironment()
                env._env_vars = SimpleNamespace(context_dir=str(tmp_path))
                env.task_env_config = Mock(model_copy=lambda update: SimpleNamespace(**update))
                env._prepare_agent_build_context = Mock(
                    side_effect=lambda: dockerfile.write_text('FROM base\nRUN install\n')
                )
                install_spec = object()
                env.agent_install_spec = install_spec
                env.prepare_logs_for_host = AsyncMock()
                env._run_docker_compose_command = AsyncMock()
                env._cleanup_resources_compose_file = Mock()
                asyncio.run(env.start(force_build=False))
                assert env.agent_install_spec is install_spec
                asyncio.run(env.stop(delete=True))
                env.prepare_logs_for_host.assert_awaited_once()
                env._run_docker_compose_command.assert_awaited_once_with(['down', '--volumes', '--remove-orphans'])
                env._cleanup_resources_compose_file.assert_called_once()
                assert not hasattr(env, 'super_stopped')
        tag = env._env_vars.prebuilt_image_name
        assert tag.startswith('evalscope-pier:') and prepare.call_count == 2
        assert all(call.args == (tag,) and call.kwargs == {'context': str(tmp_path)} for call in prepare.call_args_list)

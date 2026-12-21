"""RWKV-only Docker scheduling for native EvalScope sample workers."""

import asyncio
import hashlib
import os
import subprocess
import tomllib
from collections.abc import Callable
from pathlib import Path
from threading import BoundedSemaphore
from typing import Any
from urllib.parse import urlparse

from filelock import FileLock

from evalscope.api.benchmark import DataAdapter
from evalscope.api.dataset import DatasetHub, MemoryDataset, Sample
from evalscope.api.registry import get_benchmark
from evalscope.api.sandbox import DockerImageSpec, get_sandbox_service
from evalscope.api.sandbox.docker_image import (
    DockerImageBuilder,
    DockerImageResult,
    _build_args_cache_parts,
    _sanitize_tag_part,
    hash_build_context,
)
from evalscope.config import TaskConfig
from evalscope.constants import DEFAULT_EVALSCOPE_CACHE_DIR
from evalscope.utils.import_utils import is_build_doc
from evalscope.utils.logger import get_logger

logger = get_logger()
_SWE = {'swe_bench_verified_agentic', 'swe_bench_multilingual_agentic'}
SWE_DATASETS = _SWE | {'swe_bench_pro'}
_DOCKER_AGENTS = SWE_DATASETS | {'deep_swe', 'gdpval', 'skillsbench'}
# Per-model slots for long, mostly model-bound Harbor trials. See configs/README.md for sizing.
HARBOR_SLOTS = {'terminal_bench_v2': 48, 'terminal_bench_v2_1': 32, 'terminal_bench_v4_1': 24}
_IMAGE_SLOTS = BoundedSemaphore(8)


def docker_workers(dataset: str, concurrency: int) -> int:
    """Limit per-model live Docker trials independently of the gateway connection pool."""
    if dataset not in _DOCKER_AGENTS and dataset not in HARBOR_SLOTS:
        return concurrency
    slots = int(os.environ.get('RWKV_SANDBOX_POOL_SIZE') or HARBOR_SLOTS.get(dataset, 16))
    if slots < 1:
        raise ValueError('RWKV_SANDBOX_POOL_SIZE must be positive')
    return min(concurrency, slots)


def resource_lock(key: str) -> FileLock:
    """Coordinate one shared build context, image or checkout across model processes."""
    directory = Path(DEFAULT_EVALSCOPE_CACHE_DIR) / 'rwkv' / 'locks'
    directory.mkdir(parents=True, exist_ok=True)
    return FileLock(directory / f'{hashlib.sha256(key.encode()).hexdigest()}.lock', timeout=3600)


def _proxy_build_args() -> list[str]:
    """Forward non-loopback proxy env vars by name so host localhost proxies do not clobber Docker config."""
    args: list[str] = []
    for key in ('HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'FTP_PROXY'):
        for name in (key, key.lower()):
            value = os.environ.get(name, '').strip()
            if not value:
                continue
            host = (urlparse(value if '://' in value else f'http://{value}').hostname or '').lower()
            if host in {'localhost', '::1'} or host.startswith('127.'):
                continue
            args.extend(['--build-arg', name])
    if args:
        for name in ('NO_PROXY', 'no_proxy'):
            if os.environ.get(name):
                args.extend(['--build-arg', name])
    return args


def prepare_image(
    image: str,
    *,
    context: str | None = None,
    force: bool = False,
    platform: str = '',
    build_missing: Callable[[], None] | None = None,
) -> bool:
    """Recheck the daemon inside the image lock. Return whether an existing tag was reused."""
    with resource_lock(image):
        if not force:
            check = subprocess.run(
                ['docker', 'image', 'inspect', '--format', '{{.Id}}', image], capture_output=True, timeout=60
            )
            if check.returncode == 0:
                return True
        with _IMAGE_SLOTS:
            if context:
                # Buildx loads the Docker CLI proxy config. Forward non-loopback environment overrides by name only.
                command = ['docker', 'buildx', 'build', '--load', '--tag', image, *_proxy_build_args(), context]
            else:
                command = ['docker', 'pull', *(['--platform', platform] if platform else []), image]
            logger.info(f'Preparing Docker image {image}')
            try:
                subprocess.run(command, check=True, timeout=3600)
            except subprocess.CalledProcessError:
                if build_missing is None:
                    raise
                build_missing()
            return False


def _image_identity(spec: DockerImageSpec) -> DockerImageResult:
    digest = hash_build_context(
        spec.context_dir,
        cache_key_parts=[
            DockerImageBuilder.builder_version,
            *spec.cache_key_parts,
            *_build_args_cache_parts(spec.build_args),
        ],
    )
    tag = f'{_sanitize_tag_part(spec.name_prefix)}:{digest[:24]}'
    return DockerImageResult(image_tag=tag, context_hash=digest, reused=False)


def prepare_gdpval(adapter: DataAdapter) -> None:
    """Finish the shared image before any GDPval worker can observe a partially initialized adapter."""
    from evalscope.benchmarks.gdpval import gdpval_adapter

    if not adapter.auto_build_docker_image or adapter.docker_image != gdpval_adapter._DEFAULT_DOCKER_IMAGE:
        return
    spec = gdpval_adapter.gdpval_image_spec(
        context_dir=Path(gdpval_adapter.__file__).parent, benchmark_name=adapter.name
    )
    image = _image_identity(spec).image_tag
    prepare_image(image, context=spec.context_dir)
    adapter.docker_image = image
    adapter._docker_image_checked = True


class _SkillsBenchImages:
    """Stage the native no-skill context, then build only when its sample needs inference."""

    def _prepare_image(self, task_dir: Path, task_id: str) -> DockerImageResult:
        from evalscope.benchmarks.skillsbench.utils import stage_environment_context

        context = stage_environment_context(task_dir=task_dir, skill_mode=self.skill_mode)
        self._build_contexts.append(context)
        result = _image_identity(
            DockerImageSpec(
                name_prefix=f'evalscope-skillsbench-{task_id}-{self.skill_mode}',
                context_dir=context,
                cache_key_parts=['skillsbench', task_id, self.skill_mode],
            )
        )
        contexts = getattr(self, '_rwkv_build_contexts', None)
        if contexts is None:
            contexts = {}
            self._rwkv_build_contexts = contexts
        contexts[result.image_tag] = context
        return result


class _SciCodeImages:
    """Prevent a second producer from replacing test_data.h5 during a build."""

    def _prepare_grading_data(self, hub: DatasetHub) -> None:
        with resource_lock('scicode'):
            super()._prepare_grading_data(hub)

    def ensure_sandbox_ready(self) -> bool:
        """Keep the native pool local to this process while coordinating cold starts."""
        if self._backend and self._backend.is_ready():
            return True
        with resource_lock('scicode'):
            return super().ensure_sandbox_ready()

    def sandbox_finalize(self, *args: Any, **kwargs: Any) -> None:
        """Release the idle pool on its owning loop before the service's serial manager shutdown."""
        manager = self.sandbox_manager
        if manager is not None:

            async def release_pool() -> None:
                await asyncio.gather(*(manager.delete_sandbox(sid) for sid in manager._sandbox_pool))

            get_sandbox_service()._run_sync(release_pool())
        super().sandbox_finalize(*args, **kwargs)


def _swe_pro(task: TaskConfig) -> DataAdapter:
    from evalscope.benchmarks.swe_bench_pro.utils import DEFAULT_CACHE_DIR, PINNED_COMMIT

    dataset = 'swe_bench_pro'
    args = task.dataset_args[dataset]
    extra = args.get('extra_params', {})
    key = 'swe_bench_pro_repo_path'
    if extra.get(key) or is_build_doc():
        return get_benchmark(dataset, task)
    with resource_lock('swe_bench_pro_repo'):
        # The native constructor fetches and checks out the same pinned revision for every model.
        if (DEFAULT_CACHE_DIR / '.git').exists():
            head = subprocess.run(
                ['git', 'rev-parse', 'HEAD'], cwd=DEFAULT_CACHE_DIR, capture_output=True, text=True, timeout=30
            )
            if head.returncode == 0 and head.stdout.strip().startswith(PINNED_COMMIT):
                local = {**args, 'extra_params': {**extra, key: str(DEFAULT_CACHE_DIR)}}
                adapter = get_benchmark(dataset, task.model_copy(update={'dataset_args': {dataset: local}}))
                # A local cache hit must not change the evaluation fingerprint.
                adapter.benchmark_meta._update({'extra_params': {key: ''}})
                adapter._task_config = task
                return adapter
        return get_benchmark(dataset, task)


def rwkv_benchmark(dataset: str, task: TaskConfig, *, ctx_len: int | None = None) -> DataAdapter:
    """Configure the private adapter returned by the registry without modifying its class or registration."""
    if dataset == 'swe_bench_pro':
        return _swe_pro(task)
    adapter = get_benchmark(dataset, task)
    if dataset in _SWE and adapter.build_docker_images and adapter.pull_remote_images_if_available:
        # Native post-processing still attaches the official remote tag and Bash tool.
        adapter.build_docker_images = False
    if dataset == 'gdpval':
        # Only uncached predictions need the reference files.
        adapter.download_reference_files = False
    mixin = {'skillsbench': _SkillsBenchImages, 'scicode': _SciCodeImages}.get(dataset)
    if dataset == 'deep_swe':
        from .deep_swe import RWKVDeepSWEAdapter

        cls = RWKVDeepSWEAdapter
    elif mixin:
        cls = type(f'RWKV{type(adapter).__name__}', (mixin, type(adapter)), {})
    else:
        return adapter
    wrapped = object.__new__(cls)
    wrapped.__dict__.update(adapter.__dict__)
    if dataset == 'deep_swe' and ctx_len is not None:
        wrapped._rwkv_ctx_len = ctx_len
    return wrapped


def prepare_sample(adapter: DataAdapter, sample: Sample) -> None:
    """Overlap per-instance image preparation and reference downloads with other rollouts."""
    name = adapter.name
    metadata = sample.metadata
    if name == 'skillsbench':
        tag = metadata['image_tag']
        metadata['image_reused'] = prepare_image(
            tag, context=adapter._rwkv_build_contexts[tag], force=adapter.force_rebuild
        )
    elif name == 'gdpval' and adapter.extra_params.get('download_reference_files', True):
        adapter._resolve_sample_reference_files([sample])
    elif name == 'deep_swe':
        with Path(metadata['task_toml_path']).open('rb') as file:
            image = tomllib.load(file)['environment'].get('docker_image')
        if image:
            prepare_image(image)
    elif name == 'swe_bench_pro':
        prepare_image(metadata['docker_image'], platform=adapter._user_sandbox_config()['platform'])
    elif name in _SWE and adapter.pull_remote_images_if_available:
        # Match SWE-bench TestSpec.instance_image_key for mixed-case repository IDs.
        image = metadata['docker_image'].lower()
        metadata['docker_image'] = image

        def build_missing() -> None:
            from evalscope.benchmarks.swe_bench.build_images import build_images

            # Preserve the native local build path for images missing from the registry.
            build_images(
                samples=MemoryDataset([sample]),
                max_workers=1,
                force_arch=adapter.force_arch,
                dockerhub_username=adapter.dockerhub_username,
            )

        prepare_image(image, build_missing=build_missing)

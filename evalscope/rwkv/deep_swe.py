"""Pier Docker environment and per-sample job for the RWKV DeepSWE adapter."""

import asyncio
from pathlib import Path
from typing import Any
from uuid import uuid4

import yaml
from pier.environments.docker.docker import DockerEnvironment
from pier.job import Job
from pier.models.job.config import JobConfig
from pier.models.trial.config import AgentConfig, EnvironmentConfig, TaskConfig, VerifierConfig

from evalscope.api.dataset import Sample
from evalscope.api.model import Model
from evalscope.api.sandbox import DockerImageSpec
from evalscope.benchmarks.deep_swe.deep_swe_adapter import DeepSWEBenchmarkAdapter
from evalscope.utils.asyncio_runtime import AsyncioLoopRunner

from .docker_runtime import _image_identity, prepare_image


class RWKVPierDockerEnvironment(DockerEnvironment):
    """Build Pier's generated agent layer once, then run its normal prebuilt-image path."""

    _shared_agent_image: bool = False

    async def start(self, force_build: bool) -> None:
        """Use the generated Dockerfile, including Pier's install fingerprint and task user."""
        install_spec = self.agent_install_spec
        if install_spec is not None and not force_build:
            self._prepare_agent_build_context()
            context = self._env_vars.context_dir
            image = _image_identity(DockerImageSpec(name_prefix='evalscope-pier', context_dir=context)).image_tag
            await asyncio.to_thread(prepare_image, image, context=context)
            self.task_env_config = self.task_env_config.model_copy(update={'docker_image': image})
            self._env_vars.prebuilt_image_name = image
            self._shared_agent_image = True
            self.agent_install_spec = None
            try:
                await super().start(force_build=force_build)
            finally:
                # Restore agent_install_spec so Pier recognizes the agent is preinstalled and skips runtime apt-get.
                self.agent_install_spec = install_spec
            return
        await super().start(force_build=force_build)

    async def stop(self, delete: bool) -> None:
        """Remove trial containers and volumes without deleting the shared Pier agent image."""
        if not (self._shared_agent_image and delete and not getattr(self, '_keep_containers', False)):
            await super().stop(delete=delete)
            return
        await self.prepare_logs_for_host()
        try:
            await self._run_docker_compose_command(['down', '--volumes', '--remove-orphans'])
        except Exception as exc:
            self.logger.warning(f'Docker compose down failed: {exc}')
        self._cleanup_resources_compose_file()


class RWKVDeepSWEAdapter(DeepSWEBenchmarkAdapter):
    """Select the private environment through Pier's import_path extension point."""

    _rwkv_ctx_len: int | None = None

    def _run_pier_job(self, model: Model, sample: Sample) -> dict[str, Any]:
        task_id = str(sample.metadata['task_id'])
        model_name, kwargs = self._agent_model_spec(model)
        if self._rwkv_ctx_len and 'config_file' not in kwargs:
            merged = yaml.safe_load(kwargs.get('config_yaml') or '') or {}
            if isinstance(merged, dict):
                model_cfg = dict(merged.get('model') or {})
                model_cfg.setdefault('context_window', self._rwkv_ctx_len)
                merged['model'] = model_cfg
                kwargs = {**kwargs, 'config_yaml': yaml.safe_dump(merged, sort_keys=False)}
        config = JobConfig(
            job_name=f'{task_id[:48].rstrip("_-")}__{uuid4().hex[:8]}',
            jobs_dir=Path(self.output_dir) / 'deep_swe_jobs',
            n_attempts=1,
            n_concurrent_trials=1,
            quiet=True,
            timeout_multiplier=1.0,
            agent_timeout_multiplier=1.0,
            verifier_timeout_multiplier=1.0,
            environment_build_timeout_multiplier=1.0,
            agents=[
                AgentConfig(
                    name='mini-swe-agent', model_name=model_name, kwargs=kwargs, env=self._agent_credential_env(model)
                )
            ],
            environment=EnvironmentConfig(type='docker', import_path=f'{__name__}:RWKVPierDockerEnvironment'),
            verifier=VerifierConfig(env={}),
            tasks=[TaskConfig(path=Path(sample.metadata['task_path']))],
        )

        async def run_job() -> Any:
            job = await Job.create(config)
            return await job.run()

        result = AsyncioLoopRunner.run(run_job()).model_dump(mode='json')
        result['job_result_path'] = str(config.jobs_dir / config.job_name)
        self._raise_for_pier_failures(result)
        return result

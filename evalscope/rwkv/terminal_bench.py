"""Isolated RWKV Terminal-Bench adapter wrapper for context limit and timeout scoring."""

import asyncio
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import PrivateAttr

from evalscope.api.benchmark import DataAdapter
from evalscope.api.dataset import Sample
from evalscope.api.evaluator import InferenceResult
from evalscope.api.model import Model, ModelOutput
from evalscope.utils.asyncio_runtime import AsyncioLoopRunner
from evalscope.utils.logger import get_logger

from .docker_runtime import HARBOR_SLOTS, prepare_image

logger = get_logger()

TERMINAL_BENCH_DATASETS = frozenset(HARBOR_SLOTS)
_SCORABLE_TIMEOUT_ERRORS = frozenset({'AgentTimeoutError', 'VerifierTimeoutError'})


def _exception_type(exception_info: Any) -> str:
    if isinstance(exception_info, dict):
        return str(exception_info.get('exception_type') or exception_info.get('type') or '')
    return type(exception_info).__name__


def extract_rwkv_terminal_bench_reward(result: Any, fallback: Callable[[Any], float]) -> float:
    """Score AgentTimeoutError/VerifierTimeoutError trials using Harbor's verifier reward (or 0.0 when absent)."""
    if not isinstance(result, dict):
        return fallback(result)
    exception_info = result.get('exception_info')
    if not exception_info or _exception_type(exception_info) not in _SCORABLE_TIMEOUT_ERRORS:
        return fallback(result)
    if result.get('verifier_result') is None:
        return 0.0
    return fallback({**result, 'exception_info': None})


def _make_harbor_llm(model: Model, ctx_len: int) -> Any:
    """Build an isolated HarborLLM subclass that reports declared ctx_len instead of max_tokens."""
    from evalscope.benchmarks.terminal_bench.utils import HarborLLM

    class RWKVHarborLLM(HarborLLM):
        """HarborLLM reporting declared context length separately from output-token budget."""

        _ctx_len: int = PrivateAttr()

        def __init__(self, wrapped_model: Model, context_limit: int, **kwargs: Any) -> None:
            super().__init__(model=wrapped_model, **kwargs)
            self._ctx_len = context_limit

        def get_model_context_limit(self) -> int:
            return self._ctx_len

    return RWKVHarborLLM(wrapped_model=model, context_limit=ctx_len)


class _RWKVTerminalBenchMixin:
    """RWKV-only overrides for Terminal-Bench context limit and AgentTimeoutError scoring."""

    _rwkv_ctx_len: int

    def _on_inference(self, model: Model, sample: Sample) -> InferenceResult:
        from harbor.models.trial.config import AgentConfig, EnvironmentConfig, TrialConfig, VerifierConfig
        from harbor.models.trial.config import TaskConfig as TrialTaskConfig
        from harbor.trial.trial import Trial

        env_kwargs = {k: v for k, v in self.environment_kwargs.items() if k != 'type'}
        environment_config = EnvironmentConfig(type=self.environment_type, **env_kwargs)

        agent_kwargs: dict[str, Any] = {} if self.agent_name == 'codex' else {'max_turns': self.max_turns}
        if self.agent_name == 'terminus-2':
            agent_kwargs.update(
                {
                    'parser_name': 'json',
                    'enable_summarize': True,
                    'proactive_summarization_threshold': 8000,
                    'collect_rollout_details': False,
                }
            )

        agent_config = AgentConfig(
            name=self.agent_name,
            model_name=model.name,
            override_timeout_sec=self.agent_timeout_sec,
            kwargs=agent_kwargs,
        )

        trial_task_config = TrialTaskConfig.model_validate(sample.metadata)
        trial_config = TrialConfig(
            task=trial_task_config,
            trials_dir=Path(self.output_dir) / 'trials',
            agent=agent_config,
            verifier=VerifierConfig(override_timeout_sec=self.verifier_timeout_sec),
            environment=environment_config,
            timeout_multiplier=self.timeout_multiplier,
            agent_timeout_multiplier=self.agent_timeout_multiplier,
            verifier_timeout_multiplier=self.verifier_timeout_multiplier,
        )

        try:
            harbor_llm = _make_harbor_llm(model, self._rwkv_ctx_len) if self.agent_name == 'terminus-2' else None

            async def _run_trial() -> Any:
                trial = await Trial.create(trial_config)
                if self.environment_type == 'docker' and not environment_config.force_build:
                    await _prepare_trial_images(trial.task.config)
                if harbor_llm is not None:
                    trial.agent._llm = harbor_llm
                return await trial.run()

            result = AsyncioLoopRunner.run(_run_trial())
        except Exception as e:
            if hasattr(e, 'exceptions'):
                for i, sub_exc in enumerate(e.exceptions):
                    logger.warning(f'--- Sub-exception {i + 1} ---')
                    logger.warning(sub_exc)
            else:
                logger.warning(e)
            raise e

        result_dict = result.model_dump(mode='json')
        sample.metadata['result'] = result_dict

        output = ModelOutput.from_content(
            model=model.name,
            content=result_dict.get('trial_uri', ''),
        )
        trace, messages = self._load_harbor_trace(result_dict, harbor_llm.perf_metrics if harbor_llm else None)
        return InferenceResult(output=output, trace=trace, messages=messages)

    @classmethod
    def _extract_valid_reward(cls, result: Any) -> float:
        return extract_rwkv_terminal_bench_reward(result, super()._extract_valid_reward)


async def _prepare_trial_images(config: Any) -> None:
    """Use Harbor's resolved task, including the separate v4 verifier image."""
    environments = (config.environment, getattr(config.verifier, 'environment', None))
    images = {env.docker_image for env in environments if env and env.docker_image}
    await asyncio.gather(*(asyncio.to_thread(prepare_image, image) for image in images))


@lru_cache(maxsize=None)
def _rwkv_adapter_class(base_cls: type[DataAdapter]) -> type[DataAdapter]:
    return type(f'RWKV{base_cls.__name__}', (_RWKVTerminalBenchMixin, base_cls), {})


def wrap_terminal_bench(adapter: DataAdapter, ctx_len: int) -> DataAdapter:
    """Return an isolated RWKV subclass instance without mutating the native adapter class."""
    base_cls = type(adapter)
    rwkv_cls = base_cls if issubclass(base_cls, _RWKVTerminalBenchMixin) else _rwkv_adapter_class(base_cls)
    wrapped = object.__new__(rwkv_cls)
    wrapped.__dict__.update(adapter.__dict__)
    wrapped._rwkv_ctx_len = ctx_len
    return wrapped

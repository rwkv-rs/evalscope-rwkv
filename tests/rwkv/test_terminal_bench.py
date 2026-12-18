"""Hermetic tests for isolated RWKV Terminal-Bench context limit and timeout scoring."""

import sys
import types
from types import SimpleNamespace

import pytest

from evalscope.api.benchmark import BenchmarkMeta
from evalscope.api.model import GenerateConfig, Model
from evalscope.benchmarks.terminal_bench.terminal_bench_adapter import _TerminalBenchBase
from evalscope.rwkv.terminal_bench import (
    _make_harbor_llm,
    extract_rwkv_terminal_bench_reward,
    wrap_terminal_bench,
)


class _DummyHarborLLM:
    def __init__(self, model: Model, **kwargs) -> None:
        self._model = model

    def get_model_context_limit(self) -> int:
        return self._model.config.max_tokens or 100_000

    def get_model_output_limit(self) -> int:
        return self._model.config.max_tokens or 16384


class _NativeTerminalBenchStub:
    """Minimal native Terminal-Bench stub delegating directly to upstream _extract_valid_reward."""

    def __init__(self) -> None:
        self.benchmark_meta = BenchmarkMeta(name='terminal_bench_v2', dataset_id='stub')
        self.agent_name = 'terminus-2'
        self.environment_type = 'docker'
        self.environment_kwargs = {}
        self.max_turns = 200

    _extract_valid_reward = staticmethod(_TerminalBenchBase._extract_valid_reward)


def test_rwkv_terminal_bench_wrapper_is_isolated_from_native_adapter() -> None:
    native = _NativeTerminalBenchStub()
    wrapped = wrap_terminal_bench(native, ctx_len=32768)

    assert isinstance(wrapped, _NativeTerminalBenchStub)
    assert type(wrapped) is not _NativeTerminalBenchStub
    assert wrapped._rwkv_ctx_len == 32768

    timeout_with_reward = {
        'trial_uri': 'file:///tmp/trial',
        'exception_info': {'exception_type': 'AgentTimeoutError', 'exception_message': 'timed out'},
        'verifier_result': {'rewards': {'reward': 0.0}},
    }
    timeout_with_pass = {
        'trial_uri': 'file:///tmp/trial',
        'exception_info': {'exception_type': 'AgentTimeoutError', 'exception_message': 'timed out'},
        'verifier_result': {'rewards': {'reward': 1.0}},
    }
    timeout_without_verifier = {
        'trial_uri': 'file:///tmp/trial',
        'exception_info': {'exception_type': 'AgentTimeoutError', 'exception_message': 'timed out'},
        'verifier_result': None,
    }
    verifier_timeout = {
        'trial_uri': 'file:///tmp/trial',
        'exception_info': {'exception_type': 'VerifierTimeoutError', 'exception_message': 'verifier timed out'},
        'verifier_result': None,
    }
    infra_error = {
        'trial_uri': 'file:///tmp/trial',
        'exception_info': {'exception_type': 'RuntimeError', 'exception_message': 'docker failed'},
        'verifier_result': None,
    }

    assert wrapped._extract_valid_reward(timeout_with_reward) == 0.0
    assert wrapped._extract_valid_reward(timeout_with_pass) == 1.0
    assert wrapped._extract_valid_reward(timeout_without_verifier) == 0.0
    assert wrapped._extract_valid_reward(verifier_timeout) == 0.0

    # Non-timeout infrastructure errors must still fail closed.
    with pytest.raises(RuntimeError, match='RuntimeError'):
        wrapped._extract_valid_reward(infra_error)

    # Native adapter behavior must remain completely unchanged before and after wrapping.
    with pytest.raises(RuntimeError, match='AgentTimeoutError'):
        native._extract_valid_reward(timeout_with_reward)
    with pytest.raises(RuntimeError, match='VerifierTimeoutError'):
        native._extract_valid_reward(verifier_timeout)
    with pytest.raises(RuntimeError, match='AgentTimeoutError'):
        _TerminalBenchBase._extract_valid_reward(timeout_with_reward)


def test_rwkv_harbor_llm_reports_ctx_len_separately_from_output_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_utils = types.ModuleType('evalscope.benchmarks.terminal_bench.utils')
    fake_utils.HarborLLM = _DummyHarborLLM
    monkeypatch.setitem(sys.modules, 'evalscope.benchmarks.terminal_bench.utils', fake_utils)

    fake_model = SimpleNamespace(config=GenerateConfig(max_tokens=4096))
    native_llm = _DummyHarborLLM(model=fake_model)
    rwkv_llm = _make_harbor_llm(fake_model, ctx_len=32768)

    assert rwkv_llm.get_model_context_limit() == 32768
    assert rwkv_llm.get_model_output_limit() == 4096
    # Native HarborLLM must remain untouched.
    assert native_llm.get_model_context_limit() == 4096
    assert native_llm.get_model_output_limit() == 4096


def test_extract_rwkv_terminal_bench_reward_rejects_invalid_verifier_payload() -> None:
    bad_reward = {
        'exception_info': {'exception_type': 'AgentTimeoutError'},
        'verifier_result': {'rewards': {'reward': 'not-a-number'}},
    }
    with pytest.raises(RuntimeError, match='invalid reward'):
        extract_rwkv_terminal_bench_reward(bad_reward, _TerminalBenchBase._extract_valid_reward)

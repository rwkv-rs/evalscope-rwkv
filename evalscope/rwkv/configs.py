"""Typed manifests for the RWKV runner."""

import os
import re
import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator

from evalscope.config import JudgeConfig, JudgeModelConfig, SandboxTaskConfig, TaskConfig
from evalscope.models.rwkv_compatible import RWKVProfile
from evalscope.report import Report


class Endpoint(BaseModel):
    """A served weight version and its declared context metadata."""

    model_config = ConfigDict(extra='forbid', strict=True, hide_input_in_errors=True)
    url: str = Field(pattern=r'^https?://[^/@\s?#]+(?:/v1)?/?$')
    api_key: str = Field(pattern=r'^\$\{[A-Z_][A-Z0-9_]*\}$')
    model_name: str = Field(
        pattern=r'^rwkv7[ab]?-g1[a-z0-9]*-(preview-)?(0\.1|0\.4|1\.5|2\.9|7\.2|13\.3)b(-\d{8}-ctx\d+(\.pth)?)?$'
    )
    ctx_len: PositiveInt
    is_preview: bool

    @model_validator(mode='after')
    def validate_version(self) -> 'Endpoint':
        """Reject contradictory weight metadata."""
        if '-preview-' in self.model_name and not self.is_preview:
            raise ValueError('Preview weights require is_preview')
        if (match := re.search(r'-ctx(\d+)', self.model_name)) and int(match[1]) != self.ctx_len:
            raise ValueError('Declared context differs from weight version')
        return self

    def identity(self) -> dict:
        """Map the configured weight to the Scoreboard model fields."""
        arch, data, size = self.model_name.replace('-preview-', '-').split('-')[:3]
        return dict(
            arch_version=arch,
            data_version=data.capitalize(),
            param_size=size,
            ctx_len=self.ctx_len,
            is_preview=self.is_preview,
        )


class Benchmark(RWKVProfile):
    """One native dataset and evaluation variant."""

    model_config = ConfigDict(extra='forbid', strict=True)
    selector: str = Field(pattern=r'^[a-z0-9_]+(:[a-z0-9_]+)?$')
    field: Literal['coding', 'agentic', 'maths', 'knowledge', 'reasoning', 'instruction_following']
    dataset: str
    dataset_args: dict
    repeats: PositiveInt
    judge: Literal['rule', 'llm']
    sandbox: Literal['none', 'docker', 'external_docker', 'e2b', 'toolathlon']
    metric: Literal['pass_hat_k'] | None = None

    @model_validator(mode='after')
    def validate_selector(self) -> 'Benchmark':
        """Keep variants distinct at publication and in prediction caches."""
        if self.selector.split(':')[0] != self.dataset:
            raise ValueError('Selector must match the native dataset')
        if self.metric and (self.dataset != 'claw_eval' or self.repeats != 3):
            raise ValueError('Claw-Eval pass_hat_k requires three repeats')
        return self

    def score(self, report: Report) -> float:
        """Select the native primary metric or the explicit repeat metric."""
        if not self.metric:
            return report.score
        (value,) = (m.score for m in report.metrics if m.identity.name == self.metric)
        return value

    def task(self, model: Endpoint, directory: Path, limit: int | None, resume: bool, rerun: bool) -> TaskConfig:
        """Construct a native task without embedding inference credentials."""
        judge = JudgeConfig(strategy='rule')
        if self.judge == 'llm':
            judge = JudgeConfig(
                models=[
                    JudgeModelConfig(
                        model_id=os.environ['JUDGE_MODEL'],
                        api_url=os.environ['JUDGE_API_URL'],
                        api_key=os.environ['JUDGE_API_KEY'],
                        eval_type='openai_api',
                    )
                ]
            )
        sandbox = None
        if self.sandbox in ('docker', 'e2b'):
            pool_size = None
            if self.sandbox == 'docker':
                override = os.environ.get('RWKV_SANDBOX_POOL_SIZE')
                pool_size = int(override) if override else min(limit, 8) if isinstance(limit, int) and limit > 0 else 16
            sandbox = SandboxTaskConfig(enabled=True, engine=self.sandbox, pool_size=pool_size)
        args = self.dataset_args.copy()
        agent = None
        if self.dataset == 'skillsbench':
            agent = {'mode': 'native', 'tools': ['bash']}
            args['extra_params'] = {**args.get('extra_params', {}), 'tasks_dir': os.environ['SKILLSBENCH_TASKS_DIR']}
        if self.dataset == 'nl2repobench':
            args['extra_params'] = {
                **args.get('extra_params', {}),
                'grader_template': os.environ['E2B_GRADER_TEMPLATE'],
            }
        if self.dataset == 'draco':
            agent = {'mode': 'native', 'mcp_servers': [{'type': 'http', 'url': os.environ['SEARCH_MCP_URL']}]}
        return TaskConfig(
            model=model.model_name,
            api_url=model.url,
            eval_type='rwkv_api',
            datasets=[self.dataset],
            model_args={'cot_mode': self.cot_mode, 'prompt_template': self.prompt_template},
            dataset_args={self.dataset: args},
            judge=judge,
            sandbox=sandbox,
            agent_config=agent,
            generation_config=self.generation(42),
            seed=42,
            repeats=self.repeats,
            limit=limit,
            work_dir=str(directory),
            no_timestamp=True,
            use_cache=str(directory) if resume else None,
            rerun_review=rerun,
        )


def read_models(path: Path) -> list[Endpoint]:
    """Load endpoints without resolving secrets until inference."""
    models = [Endpoint.model_validate(item) for item in tomllib.loads(path.read_text())['model']]
    if not models or len({m.model_name for m in models}) != len(models):
        raise ValueError('Empty or duplicate model list')
    return models


def read_benchmarks(path: Path) -> list[Benchmark]:
    """Read ordered benchmark selectors."""
    specs = [Benchmark.model_validate(item) for item in tomllib.loads(path.read_text())['benchmark']]
    if not specs or len({b.selector for b in specs}) != len(specs):
        raise ValueError('Empty or duplicate benchmark list')
    return specs

"""RWKV thinking profiles and OpenAI-compatible generation."""

import re
import time
from copy import copy
from typing import Any, Literal

import httpx
from openai import BadRequestError
from openai.types.chat import ChatCompletion
from pydantic import BaseModel, PositiveInt

from evalscope.api.messages import ChatMessage
from evalscope.api.messages.perf_metrics import PerformanceMetrics
from evalscope.api.model import GenerateConfig, ModelAPI, ModelOutput
from evalscope.api.tool import ToolChoice, ToolInfo
from evalscope.utils import get_logger

from .openai_compatible import OpenAICompatibleAPI
from .rwkv_transport import RWKVGateway
from .utils.openai import (
    model_output_from_openai,
    openai_chat_messages,
    openai_chat_tool_choice,
    openai_chat_tools,
    openai_handle_bad_request,
)

logger = get_logger()


class RWKVProfile(BaseModel):
    """Request settings shared by the producer and Scoreboard."""

    cot_mode: Literal['CoT', 'FakeCoT'] = 'CoT'
    prompt_template: Literal['assistant', 'bot', 'function_calling'] = 'assistant'
    max_tokens: PositiveInt = 4096

    def generation(self, seed: int, tools: bool = False) -> GenerateConfig:
        """Build a fresh configuration without inheriting answer-only stops."""
        fake = self.cot_mode == 'FakeCoT'
        template = 'function_calling' if tools else self.prompt_template
        penalties = not fake and template != 'function_calling'
        kwargs = {'rwkv_prompt_template': template, 'rwkv_generation_prompt': 'fake_think' if fake else 'open_think'}
        if fake:
            kwargs['fake_cot_mode'] = True
        return GenerateConfig(
            max_tokens=self.max_tokens,
            temperature=1.0 if fake else 0.96,
            top_p=0.28 if fake else 0.90,
            top_k=32 if fake else 0,
            presence_penalty=1.0 if penalties else 0.0,
            frequency_penalty=0.09 if penalties else 0.0,
            seed=seed,
            stop_seqs=[],
            stream=True,
            extra_body={
                'return_prompt_text': True,
                'penalty_decay': 0.994 if penalties else 1.0,
                'chat_template_kwargs': kwargs,
            },
        )


def final_text(
    prompt: str,
    text: str,
    finish: str,
    has_tools: bool = False,
    has_reasoning: bool = False,
) -> tuple[str, str | None]:
    """Read the actual server boundary, including half-open tags split across prompt and response."""
    if finish in ('length', 'max_tokens'):
        return '', 'output_limit'
    if prompt.endswith('</think') and text.startswith('>'):
        text = text[1:]
    prompt_opens_think = prompt.rstrip().endswith(('<think', '<think>'))
    raw_open_continuation = prompt.endswith('<think') and text.startswith('>')
    server_parsed_reasoning = has_reasoning and not raw_open_continuation and bool(text.strip())
    if text.rfind('<think') > text.rfind('</think>') or (
        prompt_opens_think and '</think>' not in text and not has_tools and not server_parsed_reasoning
    ):
        return '', 'unterminated_think'
    text = text.rsplit('</think>', 1)[-1].strip()
    text = re.split(r'\n(?:User:|User✿|### User(?:\n|$))', text, maxsplit=1)[0]
    text = re.split(r'(?:^|\n)(?:Assistant:|Bot✿:?|### Assistant(?:\n|$))', text)[-1].strip()
    return text, None if text or has_tools else 'empty_answer'


class RWKVCompatibleAPI(OpenAICompatibleAPI):
    """Use EvalScope's native OpenAI message and completion conversions on a dedicated gateway."""

    def __init__(
        self,
        model_name: str,
        base_url: str,
        api_key: str,
        config: GenerateConfig | None = None,
        cot_mode: str = 'CoT',
        prompt_template: str = 'assistant',
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        # The stock SDK owns separate sync/async pools. Both paths here use the same loop-bound client.
        config = config or GenerateConfig()
        self.profile = RWKVProfile(
            cot_mode=cot_mode, prompt_template=prompt_template, max_tokens=config.max_tokens or 4096
        )
        self.gateway = RWKVGateway(base_url, api_key, model_name, http_client)
        ModelAPI.__init__(self, model_name, f'{self.gateway.url}/v1', api_key, config)

        self.calls: list[dict] | None = None
        self.trial = 0

    def for_sample(self, trial: int) -> 'RWKVCompatibleAPI':
        """Share the transport but keep a separate journal across all threads for one agent."""
        api = copy(self)
        api.trial = trial
        api.calls = []
        return api

    def completion_params(self, config: GenerateConfig, tools: bool) -> dict[str, Any]:
        """Apply the selected profile to this turn, including repeated trial seeds."""
        seed = self.config.seed if self.config.seed is not None else config.seed
        profile = self.profile.model_copy(update={'max_tokens': self.config.max_tokens or config.max_tokens or 4096})
        settings = profile.generation((42 if seed is None else seed) + self.trial, tools)
        settings.response_schema = config.response_schema
        settings.parallel_tool_calls = config.parallel_tool_calls
        return super().completion_params(settings, tools)

    async def _generate(
        self, input: list[ChatMessage], tools: list[ToolInfo], tool_choice: ToolChoice, config: GenerateConfig
    ) -> ModelOutput:
        tools, tool_choice, config = self.resolve_tools(tools, tool_choice, config)
        messages = openai_chat_messages(
            input, reasoning_format=config.reasoning_history or 'reasoning_field', base_url=self.base_url
        )
        request = {'messages': messages}
        if tools:
            request.update(tools=openai_chat_tools(tools), tool_choice=openai_chat_tool_choice(tool_choice))
        started = time.monotonic()
        try:
            completion, ttft, call = await self.chat(request, config)
        except httpx.HTTPStatusError as error:
            if error.response.status_code == 413:
                handled = ModelOutput.from_content(
                    model=self.model_name,
                    content=error.response.text or str(error),
                    stop_reason='model_length',
                )
                handled.time = time.monotonic() - started
                return handled
            if error.response.status_code != 400:
                raise
            try:
                payload = error.response.json()
            except ValueError:
                payload = None
            err_body = payload.get('error', payload) if isinstance(payload, dict) else None
            msg = err_body.get('message') if isinstance(err_body, dict) else error.response.text
            try:
                handled = openai_handle_bad_request(
                    self.model_name, BadRequestError(msg or str(error), response=error.response, body=err_body)
                )
            except BadRequestError:
                raise error from None
            if isinstance(handled, ModelOutput):
                handled.time = time.monotonic() - started
                return handled
            raise
        output = model_output_from_openai(completion, self.chat_choices_from_completion(completion, tools))
        output.metadata = {**(output.metadata or {}), 'rwkv': [call]}
        output.time = time.monotonic() - started
        output.message.perf_metrics = PerformanceMetrics(
            latency=output.time,
            ttft=ttft,
            input_tokens=output.usage.input_tokens,
            output_tokens=output.usage.output_tokens,
        )
        return output

    async def chat(self, request: dict, config: GenerateConfig) -> tuple[ChatCompletion, float | None, dict]:
        """Run a native or external agent request on the gateway's owned loop."""
        tools = request.get('tools') or []
        body = self.completion_params(config, bool(tools))
        body.update(body.pop('extra_body'))
        for key in ('messages', 'tools', 'tool_choice', 'parallel_tool_calls', 'response_format'):
            if key in request:
                body[key] = request[key]
        logger.info(
            f'RWKV {self.base_url}/chat/completions model={self.model_name} {body["chat_template_kwargs"]} '
            f'max_tokens={body["max_tokens"]} stop=[] tools={len(tools)} seed={body["seed"]}'
        )
        completion, ttft = await self.gateway.complete(body, config.timeout or 14400)
        choice = completion.choices[0]
        raw = completion.model_dump(mode='json', exclude_none=True)
        text, failure = final_text(
            completion.prompt_text,
            choice.message.content or '',
            choice.finish_reason,
            bool(choice.message.tool_calls),
            bool(getattr(choice.message, 'reasoning_content', None)),
        )
        choice.message.content = text
        if failure:
            choice.message.tool_calls = None
        call = {
            'request': body,
            'response': raw,
            'failure': failure,
            'truncated': failure in ('output_limit', 'unterminated_think'),
        }
        if self.calls is not None:
            self.calls.append(call)
        return completion, ttft, call

    def generate(
        self, input: list[ChatMessage], tools: list[ToolInfo], tool_choice: ToolChoice, config: GenerateConfig
    ) -> ModelOutput:
        """Generate one complete answer for a synchronous evaluator worker."""
        return self.gateway.loop.run_sync(self._generate(input, tools, tool_choice, config))

    async def generate_async(
        self, input: list[ChatMessage], tools: list[ToolInfo], tool_choice: ToolChoice, config: GenerateConfig
    ) -> ModelOutput:
        """Submit an agent turn without blocking its event loop."""
        return await self.gateway.loop.run(self._generate(input, tools, tool_choice, config))

    async def aclose(self) -> None:
        """Release the model-specific pool."""
        self.gateway.close()

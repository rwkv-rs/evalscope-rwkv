"""RWKV gateway transport shared by discovery and streaming chat requests."""

import asyncio
import codecs
import json
import math
import random
import socket
import ssl
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from email.utils import parsedate_to_datetime
from typing import TypeVar

import httpx
from httpx._utils import get_environment_proxies
from openai.types.chat import ChatCompletion, ChatCompletionChunk
from pydantic import ValidationError

from evalscope.models.utils.openai import async_collect_stream_response
from evalscope.utils import get_logger
from evalscope.utils.asyncio_runtime import AsyncioLoopThread

logger = get_logger()
T = TypeVar('T')
_jitter = random.SystemRandom()


def _pool(concurrency: int) -> httpx.AsyncClient:
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    options = [(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)]
    for name, value in [('TCP_KEEPIDLE', 60), ('TCP_KEEPINTVL', 15), ('TCP_KEEPCNT', 4)]:
        if hasattr(socket, name):
            options.append((socket.IPPROTO_TCP, getattr(socket, name), value))

    def transport(proxy: str | None = None) -> httpx.AsyncHTTPTransport:
        return httpx.AsyncHTTPTransport(limits=limits, socket_options=options, proxy=proxy)

    # HTTPX disables automatic proxy mounts when given an explicit transport.
    return httpx.AsyncClient(
        transport=transport(),
        mounts={pattern: transport(url) if url else None for pattern, url in get_environment_proxies().items()},
    )


def _retry_after(value: str) -> float:
    try:
        delay = float(value)
    except ValueError:
        try:
            delay = parsedate_to_datetime(value).timestamp() - time.time()
        except (ValueError, OverflowError, TypeError):
            return 0
    return max(0, delay) if math.isfinite(delay) else 0


def _transient(error: Exception) -> bool:
    cause = error
    seen = set()
    while cause is not None and id(cause) not in seen:
        seen.add(id(cause))
        if isinstance(cause, (ssl.SSLError, httpx.InvalidURL, httpx.LocalProtocolError, httpx.UnsupportedProtocol)):
            return False
        cause = cause.__cause__ or cause.__context__
    if isinstance(error, httpx.HTTPStatusError):
        status = error.response.status_code
        return status in (408, 429) or 500 <= status < 600
    return isinstance(error, (TimeoutError, httpx.NetworkError, httpx.TimeoutException, httpx.RemoteProtocolError))


async def _iter_sse_lines(response: httpx.Response) -> AsyncIterator[str]:
    """Yield SSE lines split strictly on CR/LF (never Unicode line separators like U+2028)."""
    decoder = codecs.getincrementaldecoder('utf-8')('replace')
    buffer = ''
    async for raw in response.aiter_bytes():
        buffer += decoder.decode(raw)
        if '\n' not in buffer:
            continue
        lines = buffer.split('\n')
        buffer = lines.pop()
        for line in lines:
            yield line.rstrip('\r')
    buffer += decoder.decode(b'', final=True)
    if buffer:
        yield buffer.rstrip('\r')


async def _completion(response: httpx.Response, started: float) -> tuple[ChatCompletion, float | None]:
    prompt = None
    max_tokens = set()

    if response.headers.get('content-type', '').startswith('application/json'):
        await response.aread()
        try:
            payload = response.json()
            if not isinstance(payload, dict):
                raise httpx.RemoteProtocolError('Invalid RWKV JSON completion payload')
            prompt = payload.get('prompt_text') or payload.get('rendered_prompt')
            for choice in payload.get('choices') or []:
                if choice.get('finish_reason') == 'max_tokens':
                    max_tokens.add(choice['index'])
                    choice['finish_reason'] = 'length'
            result = ChatCompletion.model_validate(payload)
        except (json.JSONDecodeError, ValidationError) as error:
            raise httpx.RemoteProtocolError('Invalid RWKV JSON completion payload') from error
        ttft = time.monotonic() - started
    else:

        async def chunks() -> AsyncIterator[ChatCompletionChunk]:
            nonlocal prompt
            async for line in _iter_sse_lines(response):
                if not line.startswith('data:'):
                    continue
                data = line[5:].strip()
                if data == '[DONE]':
                    return
                event = json.loads(data)
                if not isinstance(event, dict):
                    raise httpx.RemoteProtocolError('Invalid RWKV stream event')
                if event.get('error') or event.get('object') == 'error':
                    error = event.get('error')
                    code = (error if isinstance(error, dict) else event).get('code')
                    if str(code).isdigit() and 400 <= int(code) < 500 and int(code) not in (408, 429):
                        raise ValueError(f'RWKV rejected request with SSE code {code}')
                    raise httpx.RemoteProtocolError('RWKV stream error')
                prompt = event.get('prompt_text') or event.get('rendered_prompt') or prompt
                # The SDK accepts only the OpenAI spelling of this finish reason.
                for choice in event.get('choices', []):
                    if choice.get('finish_reason') == 'max_tokens':
                        max_tokens.add(choice['index'])
                        choice['finish_reason'] = 'length'
                yield ChatCompletionChunk.model_validate(event)

        try:
            result, ttft = await async_collect_stream_response(chunks(), request_start=started)
        except (RuntimeError, json.JSONDecodeError, ValidationError) as error:
            raise httpx.RemoteProtocolError('Invalid or incomplete RWKV stream') from error
    if (
        result.usage is None
        or not result.choices
        or any(c.finish_reason in (None, '', 'error') for c in result.choices)
    ):
        raise httpx.RemoteProtocolError('RWKV stream failed or omitted usage')
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError('RWKV stream missing server-rendered prompt_text')
    for choice in result.choices:
        if choice.index in max_tokens:
            choice.finish_reason = 'max_tokens'
    result.prompt_text = prompt
    return result, ttft


class RWKVGateway:
    """Serialize circuit state on one EvalScope loop shared by sync workers and agent loops."""

    def __init__(self, base_url: str, api_key: str, model: str, client: httpx.AsyncClient | None = None) -> None:
        self.url = base_url.rstrip('/').removesuffix('/chat/completions').removesuffix('/v1')
        self.api_key = api_key
        self.model = model
        self.loop = AsyncioLoopThread('rwkv-http')
        self.client = client or _pool(1)
        self._managed = client is None
        self._ready = asyncio.Event()
        self._ready.set()
        self._retry_at = 0.0
        self._recovered = 0.0
        self._backoff = 1.0

    def close(self) -> None:
        """Release the transport on the loop that owns its connections."""
        try:
            self.loop.run_sync(self.client.aclose())
        finally:
            self.loop.stop()

    async def _request(
        self,
        path: str,
        read: Callable[[httpx.Response, float], Awaitable[T]],
        body: dict | None = None,
        timeout: float = 30,
    ) -> T:
        request_id = uuid.uuid4().hex
        chunk_timeout = min(300, timeout)
        headers = {
            'Authorization': f'Bearer {self.api_key}',
            'X-Request-ID': request_id,
            'X-Litellm-Timeout': str(chunk_timeout),
        }
        while True:
            while not self._ready.is_set():
                await self._ready.wait()
            probe = bool(self._retry_at)
            if probe:
                self._ready.clear()
            response = None
            call_id = ''
            try:
                while (delay := self._retry_at - time.monotonic()) > 0:
                    await asyncio.sleep(delay)
                started = time.monotonic()
                async with asyncio.timeout(timeout):
                    async with self.client.stream(
                        'POST' if body else 'GET',
                        f'{self.url}{path}',
                        json=body,
                        headers=headers,
                        timeout=httpx.Timeout(chunk_timeout, connect=min(30, timeout)),
                    ) as response:
                        raw_call_id = response.headers.get('x-litellm-call-id', '')
                        call_id = raw_call_id.replace(self.api_key, '[redacted]') if self.api_key else raw_call_id
                        if response.is_error:
                            await response.aread()
                        response.raise_for_status()
                        result = await read(response, started)
                if probe:
                    self._recovered = time.monotonic()
                    self._retry_at = 0
                    self._backoff = 1
                logger.info(
                    f'RWKV {path} X-Request-ID={request_id} gateway_call_id={call_id} elapsed={time.monotonic() - started:.2f}s'
                )
                return result
            except Exception as error:
                status = response.status_code if response else None
                cause = f' ({type(error.__cause__).__name__}: {error.__cause__})' if error.__cause__ else ''
                body_text = ''
                if response is not None and response.is_error:
                    body_text = f' body={response.text}'
                detail = ' '.join(f'{error}{cause}{body_text}'.split())[:360]
                if self.api_key:
                    detail = detail.replace(self.api_key, '[redacted]')
                logger.warning(
                    f'RWKV {path} X-Request-ID={request_id} gateway_call_id={call_id} status={status} '
                    f'{type(error).__name__}: {detail}'
                )
                if not _transient(error):
                    raise
                now = time.monotonic()
                if probe or (not self._retry_at and started >= self._recovered):
                    self._retry_at = now + _jitter.uniform(self._backoff / 2, self._backoff)
                    self._backoff = min(60, self._backoff * 2)
                if response and (retry := response.headers.get('retry-after')):
                    self._retry_at = max(self._retry_at, now + _retry_after(retry))
            finally:
                if probe:
                    self._ready.set()

    async def _discover(self) -> int:
        async def capacity(response: httpx.Response, started: float) -> int:
            await response.aread()
            total = 0
            for entry in response.json()['data']:
                info = entry.get('model_info', {})
                if entry['model_name'] != self.model or info.get('blocked'):
                    continue
                value = entry['litellm_params'].get('max_parallel_requests')
                if value is None:
                    value = info.get('max_parallel_requests')
                if type(value) is not int or value <= 0:
                    raise ValueError(f'Invalid max_parallel_requests for {self.model}')
                total += value
            if not total:
                raise ValueError(f'No active deployments for {self.model}')
            return total

        total = await self._request('/model/info', capacity)
        concurrency = (total * 105 + 99) // 100
        if self._managed:
            await self.client.aclose()
            self.client = _pool(concurrency)
        logger.info(f'RWKV {self.model} capacity={total} concurrency={concurrency} TCP keepalive=60/15/4')
        return concurrency

    def discover(self) -> int:
        """Discover active replicas and size the shared pool before launching workers."""
        return self.loop.run_sync(self._discover())

    async def complete(self, body: dict, timeout: float) -> tuple[ChatCompletion, float | None]:
        """Submit one streaming request with an independent wall deadline per attempt."""
        return await self._request('/v1/chat/completions', _completion, body, timeout)

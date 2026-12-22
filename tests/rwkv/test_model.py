import asyncio
import json
import socket
import ssl
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from typing import Callable

import httpx
import pytest

from evalscope.api.messages import ChatMessageUser
from evalscope.api.model import GenerateConfig
from evalscope.api.registry import get_model_api
from evalscope.api.tool import ToolInfo
from evalscope.models import rwkv_transport as transport
from evalscope.models.openai_compatible import OpenAICompatibleAPI
from evalscope.models.rwkv_compatible import RWKVCompatibleAPI, final_text


def stream(
    text: str = '>reason</think>\nAssistant: 42',
    finish: str | None = 'stop',
    usage: bool = True,
    prompt: str | None = 'User: Q\nAssistant: <think',
    tools: bool = False,
) -> httpx.Response:
    deltas = [{'reasoning_content': 'a'}, {'reasoning_content': 'b', 'content': text}]
    if tools:
        deltas += [
            {
                'tool_calls': [
                    {'index': 0, 'id': 'id1', 'type': 'function', 'function': {'name': 'lookup', 'arguments': '{"q":'}}
                ]
            },
            {'tool_calls': [{'index': 0, 'function': {'arguments': '"abc"}'}}]},
        ]
    chunks = [{'choices': [{'index': 0, 'delta': d}]} for d in deltas]
    chunks[0]['rendered_prompt'] = prompt
    chunks[-1]['choices'][0]['finish_reason'] = finish
    if usage:
        chunks.append({'choices': [], 'usage': {'prompt_tokens': 3, 'completion_tokens': 4, 'total_tokens': 7}})
    base = {'id': 'chat1', 'model': 'rwkv', 'object': 'chat.completion.chunk', 'created': 1}
    data = ''.join(f'data: {json.dumps(base | chunk)}\n\n' for chunk in chunks)
    return httpx.Response(200, content=f': heartbeat\n\n{data}data: [DONE]\n\n'.encode())


def model(handler: Callable, **kwargs: str) -> RWKVCompatibleAPI:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return get_model_api('rwkv_api')('rwkv', 'https://unit.test/v1', 'private-key', http_client=client, **kwargs)


@pytest.mark.parametrize(
    'mode,template,tool,expected',
    [
        ('CoT', 'assistant', False, (0.96, 0.9, 0, 1.0, 0.09, 0.994)),
        ('FakeCoT', 'bot', False, (1.0, 0.28, 32, 0.0, 0.0, 1.0)),
        ('CoT', 'function_calling', False, (0.96, 0.9, 0, 0.0, 0.0, 1.0)),
        ('CoT', 'assistant', True, (0.96, 0.9, 0, 0.0, 0.0, 1.0)),
    ],
)
def test_generation(mode: str, template: str, tool: bool, expected: tuple) -> None:
    native = get_model_api('openai_api')
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return stream('>thought</think>', 'tool_calls', tools=True) if tool else stream()

    api = model(handler, cot_mode=mode, prompt_template=template)
    with closing(api.gateway):
        sample = api.for_sample(2)
        config = GenerateConfig(seed=42, max_tokens=24576, stop_seqs=['\n'], stream=False)
        tools = [ToolInfo(name='lookup', description='Search')] if tool else []
        out = sample.generate([ChatMessageUser(content='Q')], tools, 'auto', config)
        assert out.metadata['rwkv'] == sample.calls
        assert not api.calls and api.for_sample(0).calls == []
        (request,) = requests
        assert str(request.url) == 'https://unit.test/v1/chat/completions'
        assert request.headers['Authorization'] == 'Bearer private-key'
        assert request.headers['X-Request-ID']
        assert 0 < request.extensions['timeout']['read'] <= 300
        body = json.loads(request.content)
        assert body['messages'] == [{'role': 'user', 'content': 'Q'}]
        assert body['stop'] == [] and body['max_tokens'] == 24576 and body['seed'] == 44
        assert body['stream'] and body['stream_options'] == {'include_usage': True}
        assert body['return_prompt_text']
        kwargs = {
            'rwkv_generation_prompt': 'open_think',
            'rwkv_prompt_template': 'function_calling' if tool else template,
        }
        if mode == 'FakeCoT':
            kwargs.update(fake_cot_mode=True, rwkv_generation_prompt='fake_think')
        assert body['chat_template_kwargs'] == kwargs
        keys = ('temperature', 'top_p', 'top_k', 'presence_penalty', 'frequency_penalty', 'penalty_decay')
        assert tuple(body[k] for k in keys) == expected
        (call,) = sample.calls
        assert call['request'] == body and call['failure'] is None
        response = call['response']
        assert response['prompt_text'] == 'User: Q\nAssistant: <think'
        assert response['usage']['completion_tokens'] == out.usage.output_tokens == 4
        message = response['choices'][0]['message']
        assert message['reasoning_content'] == 'ab'
        if tool:
            assert body['tools'][0]['function']['name'] == 'lookup'
            assert message['tool_calls'][0]['function']['arguments'] == '{"q":"abc"}'
            assert out.message.tool_calls[0].function.arguments == {'q': 'abc'}
        else:
            assert message['content'].startswith('>reason') and out.completion == '42'
        assert config.stop_seqs == ['\n'] and not config.stream
    assert get_model_api('openai_api') is native is OpenAICompatibleAPI


@pytest.mark.parametrize(
    'options,error',
    [
        ({'finish': None}, httpx.RemoteProtocolError),
        ({'finish': 'error'}, httpx.RemoteProtocolError),
        ({'usage': False}, httpx.RemoteProtocolError),
        ({'prompt': None}, ValueError),
    ],
)
def test_incomplete_stream(options: dict, error: type[Exception]) -> None:
    with pytest.raises(error):
        asyncio.run(transport._completion(stream(**options), time.monotonic()))


@pytest.mark.parametrize(
    'text,finish,reason',
    [
        ('>open', 'stop', 'unterminated_think'),
        ('>open</think>answer<think>again', 'stop', 'unterminated_think'),
        ('>partial', 'length', 'output_limit'),
        ('>partial', 'max_tokens', 'output_limit'),
    ],
)
def test_failure(text: str, finish: str, reason: str) -> None:
    api = model(lambda request: stream(text, finish))
    with closing(api.gateway):
        out = asyncio.run(api.generate_async([ChatMessageUser(content='Q')], [], 'auto', GenerateConfig()))
        assert not out.completion
        (call,) = out.metadata['rwkv']
        assert call['failure'] == reason and call['truncated']
        assert call['response']['choices'][0]['message']['content'] == text


def test_wrappers() -> None:
    assert final_text('Bot✿: </think', '>Bot✿: 42\nUser✿: next', 'stop') == ('42', None)
    assert final_text('', '<think>x</think>\n### Assistant\nA\n### User\nQ', 'stop') == ('A', None)
    assert final_text('', '<think>x</think>\n### Assistant', 'stop') == ('', 'empty_answer')
    assert final_text('', '<think>x</think>\n### Assistant\n', 'stop') == ('', 'empty_answer')
    assert final_text('', '<think>x</think>\nA\n### User', 'stop') == ('A', None)
    assert final_text('User: Q\nAssistant: <think', '42', 'stop', has_reasoning=True) == ('42', None)
    assert final_text('User: Q\nAssistant: <think', '', 'stop', has_reasoning=True) == ('', 'unterminated_think')
    assert final_text('User: Q\nAssistant: <think', '>still thinking', 'stop', has_reasoning=True) == (
        '',
        'unterminated_think',
    )


def test_context_overflow_bad_request_returns_model_length() -> None:
    overflow = {
        'error': {
            'message': "This model's maximum context length is 32768 tokens. However, your prompt contains at least 32769 input tokens.",
            'type': 'BadRequestError',
            'param': 'input_tokens',
            'code': 400,
        }
    }
    api = model(lambda request: httpx.Response(400, json=overflow))
    with closing(api.gateway):
        out = api.generate([ChatMessageUser(content='Q')], [], 'auto', GenerateConfig())
        assert out.stop_reason == 'model_length'
        assert 'maximum context length' in out.completion
    too_large = model(lambda request: httpx.Response(413, text='413 Request Entity Too Large'))
    with closing(too_large.gateway):
        out = too_large.generate([ChatMessageUser(content='Q')], [], 'auto', GenerateConfig())
        assert out.stop_reason == 'model_length'
        assert '413' in out.completion
    other = model(lambda request: httpx.Response(400, json={'error': {'message': 'invalid parameter'}}))
    with closing(other.gateway), pytest.raises(httpx.HTTPStatusError):
        other.generate([ChatMessageUser(content='Q')], [], 'auto', GenerateConfig())


def test_json_completion_fallback() -> None:
    payload = {
        'id': 'chat-json',
        'object': 'chat.completion',
        'created': 1,
        'model': 'rwkv',
        'prompt_text': 'User: Q\nAssistant: <think',
        'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': '>ok</think>\n42'}, 'finish_reason': 'stop'}],
        'usage': {'prompt_tokens': 3, 'completion_tokens': 4, 'total_tokens': 7},
    }
    response = httpx.Response(200, json=payload)
    completion, _ = asyncio.run(transport._completion(response, time.monotonic()))
    assert completion.prompt_text == 'User: Q\nAssistant: <think'
    assert completion.choices[0].message.content == '>ok</think>\n42'


def capacity() -> httpx.Response:
    return httpx.Response(
        200,
        json={
            'data': [
                {'model_name': 'rwkv', 'litellm_params': {'max_parallel_requests': 128}},
                {'model_name': 'rwkv', 'litellm_params': {}, 'model_info': {'max_parallel_requests': 2048}},
                {'model_name': 'rwkv', 'model_info': {'blocked': True}},
                {'model_name': 'unrelated'},
            ]
        },
    )


def test_capacity_and_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    def get(request: httpx.Request) -> httpx.Response:
        assert request.method == 'GET' and request.url.path == '/model/info'
        assert request.headers['authorization'] == 'Bearer key'
        return capacity()

    params = []
    monkeypatch.setattr(transport, 'get_environment_proxies', lambda: {})
    monkeypatch.setattr(httpx, 'AsyncHTTPTransport', lambda **kw: params.append(kw) or httpx.MockTransport(get))
    with closing(transport.RWKVGateway('https://unit.test', 'key', 'rwkv')) as gateway:
        assert gateway.discover() == 2285
        limits = params[-1]['limits']
        assert limits.max_connections == limits.max_keepalive_connections == 2285
        options = params[-1]['socket_options']
        assert (socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1) in options
        for name, value in [('TCP_KEEPIDLE', 60), ('TCP_KEEPINTVL', 15), ('TCP_KEEPCNT', 4)]:
            if hasattr(socket, name):
                assert (socket.IPPROTO_TCP, getattr(socket, name), value) in options


def test_circuit_and_redaction(monkeypatch: pytest.MonkeyPatch) -> None:
    starts, warnings = [], []
    monkeypatch.setattr(transport._jitter, 'uniform', lambda a, b: 0.001)
    monkeypatch.setattr(transport.logger, 'warning', warnings.append)

    async def handler(request: httpx.Request) -> httpx.Response:
        starts.append(time.monotonic())
        if len(starts) == 1:
            return httpx.Response(
                429,
                headers={'Retry-After': '0.05', 'X-Litellm-Call-ID': 'call-private-key'},
                json={'error': 'private-key'},
            )
        if len(starts) == 2:
            await asyncio.sleep(0.03)
            assert len(starts) == 2
        return capacity() if request.method == 'GET' else stream()

    api = model(handler)
    with closing(api.gateway), ThreadPoolExecutor(max_workers=5) as workers:
        discovery = workers.submit(api.gateway.discover)
        futures = [
            workers.submit(api.generate, [ChatMessageUser(content='Q')], [], 'auto', GenerateConfig()) for _ in range(4)
        ]
        assert discovery.result(timeout=3) == 2285
        assert all(f.result(timeout=3).completion == '42' for f in futures)
    assert len(starts) == 6 and starts[1] - starts[0] >= 0.049
    (warning,) = warnings
    assert 'X-Request-ID=' in warning and 'gateway_call_id=call-' in warning and 'private-key' not in warning


def test_wall_deadline_and_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(transport._jitter, 'uniform', lambda a, b: 0)
    responses = iter([None, 408, 503, 'network', 'bad-stream', 'ok'])

    async def handler(request: httpx.Request) -> httpx.Response:
        result = next(responses)
        if result is None:
            await asyncio.sleep(2)
            pytest.fail('Overall timeout did not fire')
        if isinstance(result, int):
            return httpx.Response(result)
        if result == 'network':
            raise httpx.ReadError('disconnected')
        return stream(usage=result == 'ok')

    api = model(handler)
    with closing(api.gateway):
        answer, _ = api.gateway.loop.run_sync(api.gateway.complete({'model': 'rwkv'}, 0.05))
        assert answer.usage.completion_tokens == 4


@pytest.mark.parametrize('error', [401, 400, 413, ssl.SSLError, httpx.InvalidURL, httpx.LocalProtocolError])
def test_terminal_errors(error: int | type[Exception]) -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        assert len(calls) == 1
        if isinstance(error, int):
            return httpx.Response(error)
        raise httpx.ConnectError('connection failure') from error('invalid')

    api = model(handler)
    with closing(api.gateway), pytest.raises((httpx.HTTPStatusError, httpx.ConnectError)):
        api.gateway.discover()


def test_gateway_error_events() -> None:
    for error, exception in [
        ({'code': '401'}, ValueError),
        ({'code': 503}, httpx.RemoteProtocolError),
        ('service unavailable', httpx.RemoteProtocolError),
    ]:
        event = json.dumps({'error': error})
        response = httpx.Response(200, content=f'data: {event}\n\n'.encode())
        with pytest.raises(exception):
            asyncio.run(transport._completion(response, time.monotonic()))


def test_retry_after_date(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(transport.time, 'time', lambda: 1445412477.0)
    assert transport._retry_after('Wed, 21 Oct 2015 07:28:00 GMT') == 3
    assert transport._retry_after('inf') == 0


def test_sse_preserves_unicode_line_separators() -> None:
    prompt = 'User: line1\u2028line2\u2029line3\nAssistant: <think'
    chunk = {
        'id': 'chat-u2028',
        'model': 'rwkv',
        'object': 'chat.completion.chunk',
        'created': 1,
        'prompt_text': prompt,
        'choices': [{'index': 0, 'delta': {'content': '>ok</think>\nA\u2028B'}, 'finish_reason': 'stop'}],
        'usage': {'prompt_tokens': 5, 'completion_tokens': 3, 'total_tokens': 8},
    }
    raw = f'data: {json.dumps(chunk, ensure_ascii=False)}\n\ndata: [DONE]\n\n'.encode('utf-8')
    completion, _ = asyncio.run(transport._completion(httpx.Response(200, content=raw), time.monotonic()))
    assert completion.prompt_text == prompt
    assert completion.choices[0].message.content == '>ok</think>\nA\u2028B'

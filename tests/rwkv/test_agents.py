import json
import socket
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from evalscope.api.messages import ChatMessageTool, ChatMessageUser
from evalscope.api.tool import ToolInfo
from evalscope.rwkv import agents
from tests.rwkv.test_configs import MODELS, SPECS
from tests.rwkv.test_model import model, stream


def test_fixed_port_router_separates_gateway_loops(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    monkeypatch.setenv('RWKV_DOCKER_GATEWAY', '127.0.0.1')
    monkeypatch.setenv('RWKV_DOCKER_GATEWAY_PORT', str(port))
    monkeypatch.delenv('RWKV_DOCKER_GATEWAY_PUBLIC_PORT', raising=False)
    monkeypatch.delenv('RWKV_DOCKER_GATEWAY_BIND', raising=False)
    task = SPECS['deep_swe'].task(MODELS[0], tmp_path, 2, False, False)
    apis = [model(lambda request: stream()).for_sample(i) for i in range(2)]
    with closing(apis[0].gateway), closing(apis[1].gateway), agents.deep_swe_router() as directory:
        with (
            agents.agent_model(apis[0], 'deep_swe', task, directory) as first,
            agents.agent_model(apis[1], 'deep_swe', task, directory) as second,
            httpx.Client(trust_env=False, timeout=10) as client,
            ThreadPoolExecutor(max_workers=2) as pool,
        ):
            urls = [f'{agent.api.base_url}/chat/completions' for agent in (first, second)]
            requests = [
                pool.submit(client.post, url, json={'messages': [{'role': 'user', 'content': str(i)}]})
                for i, url in enumerate(urls)
            ]
            for i, future in enumerate(requests):
                assert future.result(timeout=15).json()['choices'][0]['message']['content'] == '42'
                assert apis[i].calls[0]['request']['messages'][0]['content'] == str(i)
        assert not list(directory.iterdir())
    assert not directory.exists()


def test_agent_turns(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if body['messages'][-1]['role'] == 'tool':
            return stream()
        return stream('>reason</think>', 'tool_calls', tools=True)

    task = SPECS['gdpval'].task(MODELS[0], tmp_path, 10, False, False)
    api = model(handler, prompt_template='function_calling').for_sample(0)
    with closing(api.gateway), agents.agent_model(api, 'gdpval', task) as agent:
        messages = [ChatMessageUser(content='Q')]
        tools = [ToolInfo(name='lookup', description='Query')]
        result = agent.generate(input=messages, tools=tools)
        messages.extend([result.message, ChatMessageTool(content='42', tool_call_id='id1')])
        assert agent.generate(input=messages, tools=tools).completion == '42'
        first, last = api.calls
        assert first['response']['choices'][0]['message']['tool_calls'][0]['id'] == 'id1'
        turn = last['request']['messages']
        assert turn[-2]['tool_calls'][0]['function']['name'] == 'lookup'
        assert turn[-1]['tool_call_id'] == 'id1' and turn[-1]['content'] == '42'


@pytest.mark.parametrize('dataset', sorted(agents.EXTERNAL_CLIENTS))
def test_private_clients(dataset: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv('RWKV_DOCKER_GATEWAY', '172.17.0.1')
    monkeypatch.setenv('JUDGE_MODEL', 'judge')
    monkeypatch.setenv('JUDGE_API_URL', 'https://judge.invalid/v1')
    monkeypatch.setenv('JUDGE_API_KEY', 'private-judge')
    task = SPECS[dataset].task(MODELS[0], tmp_path, 1, False, False)
    host = '172.17.0.1' if dataset == 'deep_swe' else '127.0.0.1'
    app = Mock()
    runner = SimpleNamespace(setup=AsyncMock(), cleanup=AsyncMock(), addresses=[(host, 9090)])
    site = Mock(return_value=SimpleNamespace(start=AsyncMock()))
    monkeypatch.setattr(agents.web, 'Application', lambda **kwargs: app)
    monkeypatch.setattr(agents.web, 'AppRunner', lambda *args, **kwargs: runner)
    monkeypatch.setattr(agents.web, 'TCPSite', site)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == 'judge.invalid':
            assert request.headers['authorization'] == 'Bearer private-judge'
            return httpx.Response(200, json={'result': 'pass'})
        assert request.headers['authorization'] == 'Bearer private-key'
        return stream()

    api = model(handler, prompt_template='function_calling').for_sample(1)
    with closing(api.gateway), agents.agent_model(api, dataset, task) as agent:
        site.assert_called_once_with(runner, host, 0)
        path, chat = app.router.add_post.call_args.args
        token = agent.api.base_url.split('/')[-2]
        assert f'{agent.api.base_url}/chat/completions' == f'http://{host}:9090{path.replace("{token}", token)}'
        assert agent.api.api_key == 'EMPTY'
        data = {'model': api.model_name, 'messages': [{'role': 'user', 'content': 'Q'}], 'max_tokens': 1}
        request = SimpleNamespace(json=AsyncMock(return_value=data), match_info={'token': token})
        response = api.gateway.loop.run_sync(chat(request))
        assert json.loads(response.body)['choices'][0]['message']['content'] == '42'
        if dataset == 'claw_eval':
            data = {**data, 'model': 'judge'}
            judge_response = api.gateway.loop.run_sync(chat(SimpleNamespace(json=AsyncMock(return_value=data))))
            assert json.loads(judge_response.body) == {'result': 'pass'}
        (call,) = api.calls
        assert call['request']['seed'] == 43 and call['request']['max_tokens'] == 4096
        assert 'private-' not in json.dumps(call)
    runner.cleanup.assert_awaited_once()


@pytest.mark.parametrize('dataset', ['deep_swe', 'automation_bench'])
def test_shared_port_isolates_sample_calls(dataset: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv('RWKV_DOCKER_GATEWAY', '172.17.0.1')
    monkeypatch.setenv('RWKV_DOCKER_GATEWAY_BIND', '127.0.0.1')
    monkeypatch.setenv('RWKV_DOCKER_GATEWAY_PORT', '18080')
    monkeypatch.setenv('RWKV_DOCKER_GATEWAY_PUBLIC_PORT', '80')
    task = SPECS[dataset].task(MODELS[0], tmp_path, 2, False, False)
    app = Mock()
    runner = SimpleNamespace(setup=AsyncMock(), cleanup=AsyncMock(), addresses=[('127.0.0.1', 18080)])
    site = Mock(return_value=SimpleNamespace(start=AsyncMock()))
    monkeypatch.setattr(agents.web, 'Application', lambda **kwargs: app)
    monkeypatch.setattr(agents.web, 'AppRunner', lambda *args, **kwargs: runner)
    monkeypatch.setattr(agents.web, 'TCPSite', site)

    base = model(lambda request: stream(), prompt_template='function_calling')
    api0, api1 = base.for_sample(0), base.for_sample(1)
    with closing(base.gateway):
        with agents.agent_model(api0, dataset, task) as m0, agents.agent_model(api1, dataset, task) as m1:
            site.assert_called_once_with(runner, '127.0.0.1', 18080 if dataset == 'deep_swe' else 0)
            prefix = 'http://172.17.0.1/' if dataset == 'deep_swe' else 'http://127.0.0.1:18080/'
            assert m0.api.base_url.startswith(prefix) and m1.api.base_url.startswith(prefix)
            assert m0.api.base_url != m1.api.base_url
            _, dispatch = app.router.add_post.call_args.args
            token0 = m0.api.base_url.split('/')[-2]
            token1 = m1.api.base_url.split('/')[-2]
            payload = {'model': base.model_name, 'messages': [{'role': 'user', 'content': 'Q'}], 'max_tokens': 1}
            req0 = SimpleNamespace(match_info={'token': token0}, json=AsyncMock(return_value=payload))
            req1 = SimpleNamespace(match_info={'token': token1}, json=AsyncMock(return_value=payload))
            r0 = base.gateway.loop.run_sync(dispatch(req0))
            r1 = base.gateway.loop.run_sync(dispatch(req1))
            assert json.loads(r0.body)['choices'][0]['message']['content'] == '42'
            assert json.loads(r1.body)['choices'][0]['message']['content'] == '42'
            assert len(api0.calls) == 1 and len(api1.calls) == 1
            assert api0.calls[0]['request']['seed'] == 42 and api1.calls[0]['request']['seed'] == 43
        runner.cleanup.assert_awaited_once()

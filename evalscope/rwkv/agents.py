"""Route official runners that own an OpenAI client through the same RWKV transport."""

import asyncio
import os
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from uuid import uuid4

from aiohttp import web

from evalscope.api.model import Model
from evalscope.config import TaskConfig
from evalscope.models.openai_compatible import OpenAICompatibleAPI
from evalscope.models.rwkv_compatible import RWKVCompatibleAPI

EXTERNAL_CLIENTS = {'deep_swe', 'claw_eval', 'automation_bench', 'toolathlon'}


async def _handle_chat(api: RWKVCompatibleAPI, task: TaskConfig, request: web.Request) -> web.Response:
    data = await request.json()
    if task.judge.models and data.get('model') == task.judge.models[0].model_id:
        # Claw-Eval writes its configuration to disk. Keep both real credentials in memory.
        judge = task.judge.models[0]
        response = await api.gateway.client.post(
            f'{judge.api_url.rstrip("/")}/chat/completions',
            headers={'Authorization': f'Bearer {judge.api_key.get_secret_value()}'},
            json=data,
            timeout=300,
        )
        return web.Response(
            body=response.content,
            status=response.status_code,
            headers={'Content-Type': response.headers.get('content-type', 'application/json')},
        )
    if data.get('stream'):
        raise web.HTTPBadRequest(text='The agent client must request an assembled completion')
    completion, _, _ = await api.chat(data, task.generation_config)
    return web.json_response(completion.model_dump(mode='json', exclude_none=True, exclude={'prompt_text'}))


def _format_base_url(host: str, port: int, route: str) -> str:
    authority = host if port == 80 else f'{host}:{port}'
    return f'http://{authority}{route}'


class _SharedProxy:
    """Multiplex concurrent Docker-sandboxed samples onto one fixed gateway port."""

    def __init__(self, bind_host: str, bind_port: int) -> None:
        self.bind_host = bind_host
        self.bind_port = bind_port
        self.lock = asyncio.Lock()
        self.routes: dict[str, tuple[RWKVCompatibleAPI, TaskConfig]] = {}
        self.runner: web.AppRunner | None = None
        self.port: int = bind_port

    async def register(self, token: str, api: RWKVCompatibleAPI, task: TaskConfig) -> int:
        async with self.lock:
            if self.runner is None:
                app = web.Application(client_max_size=0)

                async def dispatch(request: web.Request) -> web.Response:
                    entry = self.routes.get(request.match_info['token'])
                    if entry is None:
                        raise web.HTTPNotFound()
                    return await _handle_chat(entry[0], entry[1], request)

                app.router.add_post('/{token}/v1/chat/completions', dispatch)
                runner = web.AppRunner(app, access_log=None)
                await runner.setup()
                try:
                    await web.TCPSite(runner, self.bind_host, self.bind_port).start()
                except Exception:
                    await runner.cleanup()
                    raise
                self.runner = runner
                self.port = runner.addresses[0][1]
            self.routes[token] = (api, task)
            return self.port

    async def unregister(self, token: str) -> bool:
        async with self.lock:
            self.routes.pop(token, None)
            if self.routes or self.runner is None:
                return False
            runner = self.runner
            self.runner = None
            await runner.cleanup()
            return True


_SHARED_PROXIES: dict[tuple[int, str, int], _SharedProxy] = {}


async def _start(api: RWKVCompatibleAPI, task: TaskConfig) -> tuple[Callable[[], Awaitable[None]], str]:
    token = uuid4().hex
    route = f'/{token}/v1'
    is_deep_swe = task.datasets == ['deep_swe']
    # Pier's client runs inside Docker. Bind to its host bridge address for that job only.
    public_host = os.environ['RWKV_DOCKER_GATEWAY'] if is_deep_swe else '127.0.0.1'
    bind_host = (os.environ.get('RWKV_DOCKER_GATEWAY_BIND') or public_host) if is_deep_swe else '127.0.0.1'
    bind_port = int(os.environ.get('RWKV_DOCKER_GATEWAY_PORT') or 0) if is_deep_swe else 0
    public_port_env = os.environ.get('RWKV_DOCKER_GATEWAY_PUBLIC_PORT') if is_deep_swe else None

    if bind_port:
        key = (id(asyncio.get_running_loop()), bind_host, bind_port)
        proxy = _SHARED_PROXIES.get(key)
        if proxy is None:
            proxy = _SharedProxy(bind_host, bind_port)
            _SHARED_PROXIES[key] = proxy
        actual_port = await proxy.register(token, api, task)

        async def cleanup_shared() -> None:
            if await proxy.unregister(token):
                _SHARED_PROXIES.pop(key, None)

        public_port = int(public_port_env) if public_port_env else actual_port
        return cleanup_shared, _format_base_url(public_host, public_port, route)

    async def chat(request: web.Request) -> web.Response:
        return await _handle_chat(api, task, request)

    app = web.Application(client_max_size=0)
    app.router.add_post(f'{route}/chat/completions', chat)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    await web.TCPSite(runner, bind_host, 0).start()
    public_port = int(public_port_env) if public_port_env else runner.addresses[0][1]
    return runner.cleanup, _format_base_url(public_host, public_port, route)


@contextmanager
def agent_model(api: RWKVCompatibleAPI, dataset: str, task: TaskConfig) -> Iterator[Model]:
    """Bind external calls to one sample even across threads and subprocesses."""
    if dataset not in EXTERNAL_CLIENTS:
        yield Model(api, task.generation_config)
        return
    loop = api.gateway.loop
    cleanup, url = loop.run_sync(_start(api, task))
    try:
        local = OpenAICompatibleAPI(api.model_name, url, 'EMPTY', max_retries=0, timeout=14400)
        try:
            # The official client consumes a complete response. Only the gateway hop streams.
            yield Model(local, task.generation_config.model_copy(update={'stream': False}))
        finally:
            local.client.close()
            loop.run_sync(local.aclose())
    finally:
        loop.run_sync(cleanup())

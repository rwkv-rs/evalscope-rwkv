"""Route official runners that own an OpenAI client through the same RWKV transport."""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from uuid import uuid4

from aiohttp import web

from evalscope.api.model import Model
from evalscope.config import TaskConfig
from evalscope.models.openai_compatible import OpenAICompatibleAPI
from evalscope.models.rwkv_compatible import RWKVCompatibleAPI

EXTERNAL_CLIENTS = {'deep_swe', 'claw_eval', 'automation_bench', 'toolathlon'}


async def _start(api: RWKVCompatibleAPI, task: TaskConfig) -> tuple[web.AppRunner, str]:
    async def chat(request: web.Request) -> web.Response:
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

    app = web.Application(client_max_size=0)
    route = f'/{uuid4().hex}/v1'
    app.router.add_post(f'{route}/chat/completions', chat)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    # Pier's client runs inside Docker. Bind to its host bridge address for that job only.
    host = os.environ['RWKV_DOCKER_GATEWAY'] if task.datasets == ['deep_swe'] else '127.0.0.1'
    await web.TCPSite(runner, host, 0).start()
    return runner, f'http://{host}:{runner.addresses[0][1]}{route}'


@contextmanager
def agent_model(api: RWKVCompatibleAPI, dataset: str, task: TaskConfig) -> Iterator[Model]:
    """Bind external calls to one sample even across threads and subprocesses."""
    if dataset not in EXTERNAL_CLIENTS:
        yield Model(api, task.generation_config)
        return
    loop = api.gateway.loop
    runner, url = loop.run_sync(_start(api, task))
    try:
        local = OpenAICompatibleAPI(api.model_name, url, 'EMPTY', max_retries=0, timeout=14400)
        try:
            # The official client consumes a complete response. Only the gateway hop streams.
            yield Model(local, task.generation_config.model_copy(update={'stream': False}))
        finally:
            local.client.close()
            loop.run_sync(local.aclose())
    finally:
        loop.run_sync(runner.cleanup())

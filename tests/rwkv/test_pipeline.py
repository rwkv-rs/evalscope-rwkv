import json
from pathlib import Path

import httpx
import pytest

from evalscope.api.dataset import DatasetDict, MemoryDataset, Sample
from evalscope.api.evaluator.cache import ReviewResult
from evalscope.benchmarks.browsecomp.browsecomp_adapter import BrowseCompAdapter
from evalscope.config import TaskConfig
from evalscope.models import rwkv_transport
from evalscope.rwkv import scoreboard
from evalscope.rwkv.runner import evaluate, validate_calls
from tests.rwkv.test_configs import MODELS, SPECS
from tests.rwkv.test_model import stream

MODEL = MODELS[0]
SPEC = SPECS['browsecomp']


@pytest.fixture
def run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[TaskConfig, list]:
    requests = []

    def dataset(self: BrowseCompAdapter) -> tuple[DatasetDict, None]:
        samples = [Sample(input=f'Q{i}', target='42', id=i, group_id=i) for i in range(63)]
        return DatasetDict({'default': MemoryDataset(samples)}), None

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == 'GET':
            return httpx.Response(
                200,
                json={
                    'data': [
                        {'model_name': MODEL.model_name, 'litellm_params': {'max_parallel_requests': 4}},
                    ]
                },
            )
        requests.append(request)
        text, finish = [('Exact Answer: 42', 'stop'), ('Exact Answer: 41', 'stop'), ('42', 'length')][len(requests) % 3]
        return stream(f'>work</think>\n{text}', finish, prompt='rendered <think')

    monkeypatch.setattr(BrowseCompAdapter, 'load', dataset)
    monkeypatch.setattr(rwkv_transport, '_pool', lambda size: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    monkeypatch.setenv('RWKV_INFERENCE_API_KEY', 'test-inference-key')
    task = SPEC.task(MODEL, tmp_path, 63, False, False)
    report = evaluate(MODEL, SPEC, task)
    assert report.execution_summary.succeeded == len(requests) == 63
    assert report.score == pytest.approx(1 / 3, abs=0.0001)
    return task, requests


def test_cache_and_details(run: tuple, tmp_path: Path) -> None:
    task, requests = run
    score = scoreboard.build_score(MODEL, SPEC, task)
    assert score.score == pytest.approx(1 / 3, abs=0.0001) and score.truncation_rate == 1 / 3
    assert score.num_samples == 63 and score.avg_k == 1
    assert score.sampling_config['max_generated_tokens'] == 4096
    for key in scoreboard.BUCKETS:
        bucket = getattr(score, key)
        assert len(bucket) == 20
        for detail in bucket:
            assert detail.messages[0] == {'role': 'user', 'content': 'rendered <think'}
            assert detail.messages[1]['content'].startswith('>work</think>')
            assert detail.ground_truth == '42' and detail.is_passed == (key == 'passed_details')
            assert detail.answer == {'passed_details': '42', 'wrong_details': '41', 'failed_details': '-'}[key]
    pred = next(tmp_path.glob('predictions/*/*.jsonl'))
    original = pred.read_bytes()
    for rerun in (False, True):
        task = SPEC.task(MODEL, tmp_path, 63, True, rerun)
        assert evaluate(MODEL, SPEC, task).score == score.score
        assert len(requests) == 63 and pred.read_bytes() == original
    assert all(b'test-inference-key' not in p.read_bytes() for p in tmp_path.rglob('*') if p.is_file())
    row = json.loads(original.splitlines()[0])
    request = row['model_output']['metadata']['rwkv'][0]['request']
    for key, invalid in [('stop', ['\n']), ('max_tokens', 100), ('seed', 3), ('temperature', 0)]:
        original_param, request[key] = request[key], invalid
        with pytest.raises(ValueError, match='Incompatible'):
            validate_calls(row, task)
        request[key] = original_param
    pred.write_bytes(original.replace(b'"prompt_text": "rendered <think"', b'"prompt_text": ""', 1))
    with pytest.raises(ValueError, match='Incompatible'):
        evaluate(MODEL, SPEC, task)


def test_agent_details() -> None:
    review = ReviewResult.model_validate(
        {
            'index': 0,
            'target': ['gold'],
            'sample_score': {
                'sample_id': 0,
                'score': {
                    'value': {'coverage_score': 0.8, 'pass': 1},
                    'main_score_name': 'coverage_score',
                    'extracted_prediction': '42',
                    'metadata': {'verifier': 'ok'},
                },
            },
        }
    )
    tools = [{'id': 'id', 'function': {'name': 'calculate', 'arguments': '{"x":7}'}}]
    messages = [
        {'role': 'user', 'content': '6*7'},
        {'role': 'assistant', 'tool_calls': tools},
        {'role': 'tool', 'tool_call_id': 'id', 'content': '42'},
        {'role': 'assistant', 'content': '42'},
    ]
    row = {'messages': messages, 'agent_trace': {'steps': [1, 2]}}
    calls = [
        {
            'truncated': False,
            'request': {'messages': messages[:n]},
            'response': {'prompt_text': f'prompt{n}', 'choices': [{'finish_reason': reason, 'message': messages[n]}]},
        }
        for n, reason in [(1, 'tool_calls'), (3, 'stop')]
    ]
    bucket, detail, hit_limit = scoreboard._detail(row, review, calls)
    assert bucket == 'passed_details' and not hit_limit
    assert [m['role'] for m in detail.messages] == ['user', 'assistant', 'tool', 'assistant']
    assert json.loads(detail.messages[1]['tool_calls']) == tools
    assert detail.messages[2]['tool_call_id'] == 'id'
    assert json.loads(detail.messages[-1]['agent_trace']) == row['agent_trace']
    assert json.loads(detail.messages[-1]['rwkv']) == calls
    assert json.loads(detail.messages[-1]['execution'])['verifier'] == 'ok'
    calls[0]['truncated'] = True
    calls[0]['response']['choices'][0]['finish_reason'] = 'length'
    bucket, detail, hit_limit = scoreboard._detail(row, review, calls)
    assert bucket == 'failed_details' and hit_limit and not detail.is_passed and detail.answer == '-'
    # Workspace-verified agent pass without text extracted_prediction or populated row.messages.
    calls[0]['truncated'] = False
    calls[0]['response']['choices'][0]['finish_reason'] = 'tool_calls'
    review.sample_score.score.extracted_prediction = ''
    bucket, detail, hit_limit = scoreboard._detail({'messages': [], 'agent_trace': {'steps': [1]}}, review, calls)
    assert bucket == 'passed_details' and not hit_limit and detail.is_passed and detail.answer == '[completed]'
    assert detail.messages[0] == {'role': 'user', 'content': 'prompt1'}


def test_compact_rwkv_calls_lossless_prefix_dedup() -> None:
    prefix_prompt = 'P' * 400
    base_msgs = [{'role': 'user', 'content': 'X' * 100_000}]
    calls = [
        {
            'truncated': False,
            'request': {'messages': base_msgs + [{'role': 'assistant', 'content': f'r{i}'} for i in range(turn)]},
            'response': {
                'prompt_text': prefix_prompt + ''.join(f'step{i}' for i in range(turn + 1)),
                'choices': [{'finish_reason': 'stop', 'message': {'role': 'assistant', 'content': f'r{turn}'}}],
            },
        }
        for turn in range(4)
    ]
    compacted = scoreboard._compact_rwkv_calls(calls)
    assert len(compacted) == len(calls)
    # First and last turns retain full verbatim request messages and server-rendered prompt_text.
    assert compacted[0] == calls[0]
    assert compacted[-1] == calls[-1]
    # Intermediate turns deduplicate repeated prefixes losslessly.
    assert compacted[1]['request']['messages_prefix_from_prev'] == len(calls[0]['request']['messages'])
    assert compacted[1]['response']['prompt_text_prefix_from_prev'] == len(calls[0]['response']['prompt_text'])
    # Reconstruct every turn losslessly and verify exact equality with the original calls.
    rebuilt_msgs: list = []
    rebuilt_prompt = ''
    for idx, item in enumerate(compacted):
        req_msgs = item['request']['messages']
        if (k := item['request'].get('messages_prefix_from_prev')) is not None:
            req_msgs = rebuilt_msgs[:k] + req_msgs
        prompt = item['response']['prompt_text']
        if (p := item['response'].get('prompt_text_prefix_from_prev')) is not None:
            prompt = rebuilt_prompt[:p] + prompt
        assert req_msgs == calls[idx]['request']['messages']
        assert prompt == calls[idx]['response']['prompt_text']
        rebuilt_msgs, rebuilt_prompt = req_msgs, prompt


def test_upload(run: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    task, _ = run
    client = httpx.Client
    payload = scoreboard.build_score(MODEL, SPEC, task).model_dump(mode='json')
    paths = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers['authorization'] == f'Bearer {target}-key'
        assert str(request.url).startswith(f'https://{target}.invalid/api/')
        path = request.url.path.split('/')[-1]
        paths.append(path)
        if path == 'add_benchmarks':
            assert json.loads(request.content) == dict(
                name=SPEC.selector, field=SPEC.field, framework='evalscope', num_samples=63, avg_k=1
            )
            return httpx.Response(200, json={})
        if path == 'upload':
            assert json.loads(request.content) == payload
            return httpx.Response(status)
        if path == 'scores':
            assert request.method == 'GET'
            rounded = {**payload, 'score': round(payload['score'], 6)}
            return httpx.Response(
                200, json=[{'id': 1, 'is_expired': True, **payload}, {'id': 2, 'is_expired': False, **rounded}]
            )
        assert path == 'details' and json.loads(request.content) == [2]
        return httpx.Response(200, json=[{'score_id': 2, **{k: payload[k] for k in scoreboard.BUCKETS}}])

    monkeypatch.setattr(httpx, 'Client', lambda **kw: client(transport=httpx.MockTransport(handler), **kw))
    for target, suffix, status in [('test', '_TEST', 200), ('production', '', 409)]:
        monkeypatch.setenv(f'SCOREBOARD_API_BASE_URL{suffix}', f'https://{target}.invalid/api/')
        monkeypatch.setenv(f'SCOREBOARD_PUBLICATION_TOKEN{suffix}', f'{target}-key')
        result = scoreboard.publish(MODEL, SPEC, task, target)
        assert result['id'] == 2
    assert paths == ['add_benchmarks', 'upload', 'scores', 'details'] * 2


def test_scoreboard_sanitizes_nul_bytes() -> None:
    msg = scoreboard._message({'role': 'tool', 'content': 'bin\x00data', 'meta': {'k': 'a\x00b'}})
    assert msg['content'] == 'bin\\x00data'
    assert '\\u0000' not in json.dumps({'content': msg['content']})
    assert '\x00' not in msg['meta']
    assert scoreboard._clean_pg_text('ok\x00end') == 'ok\\x00end'

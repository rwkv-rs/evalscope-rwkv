"""Publish complete EvalScope reports with their persisted sample evidence."""

import json
import math
import os
from pathlib import Path
from typing import Literal

import httpx
from pydantic import BaseModel, Field, PositiveInt

from evalscope.api.evaluator.cache import ReviewResult
from evalscope.config import TaskConfig, load_task_config_snapshot
from evalscope.report import Report

from .configs import Benchmark, Endpoint
from .runner import validate_calls

BUCKETS = ('passed_details', 'wrong_details', 'failed_details')
_COMPACT_CALLS_BYTES = 262_144


def _common_prefix_len(left: str, right: str) -> int:
    limit = min(len(left), len(right))
    if not limit:
        return 0
    if left[:limit] == right[:limit]:
        return limit
    lo, hi = 0, limit
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if left[:mid] == right[:mid]:
            lo = mid
        else:
            hi = mid - 1
    return lo


def _compact_rwkv_calls(calls: list[dict]) -> list[dict]:
    """Losslessly deduplicate repeated multi-turn prefixes for Scoreboard upload payloads."""
    if len(calls) <= 2 or len(json.dumps(calls, ensure_ascii=False)) <= _COMPACT_CALLS_BYTES:
        return calls
    compacted: list[dict] = []
    prev_messages: list = []
    prev_prompt = ''
    last = len(calls) - 1
    for idx, call in enumerate(calls):
        request = dict(call['request'])
        response = dict(call['response'])
        messages = request.get('messages') or []
        prompt = response.get('prompt_text') or ''
        if 0 < idx < last:
            shared_msgs = 0
            for prev_msg, cur_msg in zip(prev_messages, messages):
                if prev_msg != cur_msg:
                    break
                shared_msgs += 1
            if shared_msgs:
                request['messages_prefix_from_prev'] = shared_msgs
                request['messages'] = messages[shared_msgs:]
            shared_prompt = _common_prefix_len(prev_prompt, prompt)
            if shared_prompt >= 256:
                response['prompt_text_prefix_from_prev'] = shared_prompt
                response['prompt_text'] = prompt[shared_prompt:]
        compacted.append({**call, 'request': request, 'response': response})
        prev_messages = messages
        prev_prompt = prompt
    return compacted


class Detail(BaseModel):
    """One native sample review and its exact model input and output."""

    messages: list[dict[str, str]]
    answer: str
    ground_truth: str
    is_passed: bool


class Score(BaseModel):
    """Scoreboard upload contract."""

    model: dict
    benchmark_name: str
    field: str
    cot_mode: str
    sampling_config: dict
    num_samples: PositiveInt
    avg_k: PositiveInt
    score: float = Field(ge=0, le=1)
    truncation_rate: float = Field(ge=0, le=1)
    passed_details: list[Detail]
    wrong_details: list[Detail]
    failed_details: list[Detail]


def _clean_pg_text(value: str) -> str:
    # PostgreSQL TEXT/JSONB rejects NUL bytes (\x00), which binary tool outputs can contain.
    return value.replace('\x00', '\\x00') if '\x00' in value else value


def _message(message: dict) -> dict[str, str]:
    # The Scoreboard message schema accepts string values. Encode structured fields losslessly.
    return {
        k: _clean_pg_text(v if isinstance(v, str) else json.dumps(v, ensure_ascii=False))
        for k, v in message.items()
        if v is not None
    }


def _detail(row: dict, review: ReviewResult, calls: list[dict]) -> tuple[str, Detail, bool]:
    score = review.sample_score.score
    truncated = any(call['truncated'] for call in calls)
    answer = (score.extracted_prediction or '').strip()
    metadata = score.metadata or {}
    is_agent = len(calls) > 1 or bool(row.get('agent_trace')) or bool(calls[0]['request'].get('tools'))
    passed_raw = score.value.get('pass', score.value.get('success', score.main_value)) == 1
    failed = (
        truncated
        or (not answer and not (is_agent and passed_raw))
        or not score.status.is_usable
        or bool(metadata.get('extraction_failure') or metadata.get('error'))
    )
    passed = not failed and passed_raw
    bucket = 'failed_details' if failed else 'passed_details' if passed else 'wrong_details'
    if not is_agent:
        response = calls[0]['response']
        messages = [
            _message({'role': 'user', 'content': response['prompt_text']}),
            _message(response['choices'][0]['message']),
        ]
    else:
        messages = [_message(message) for message in row.get('messages') or []]
        if not messages:
            response = calls[-1]['response']
            messages = [
                _message({'role': 'user', 'content': calls[0]['response']['prompt_text']}),
                _message(response['choices'][0]['message']),
            ]
        messages[-1].update(
            _message({'agent_trace': row.get('agent_trace'), 'rwkv': _compact_rwkv_calls(calls), 'execution': metadata})
        )
    targets = review.target or []
    truth = json.dumps(targets, ensure_ascii=False) if len(targets) > 1 else next(iter(targets), '')
    hit_limit = any(c['response']['choices'][0]['finish_reason'] in ('length', 'max_tokens') for c in calls)
    return (
        bucket,
        Detail(
            messages=messages,
            answer=_clean_pg_text('-' if failed else (answer or '[completed]')),
            ground_truth=_clean_pg_text(truth),
            is_passed=passed,
        ),
        hit_limit,
    )


def build_score(endpoint: Endpoint, spec: Benchmark, task: TaskConfig) -> Score:
    """Join predictions with reviews by subset and local ID, retaining native report aggregation."""
    root = Path(task.work_dir)
    snapshot = load_task_config_snapshot(str(root / 'configs/task_config.yaml'))
    if not snapshot or snapshot.get('rwkv') != {'model': endpoint.model_dump(), 'benchmark': spec.model_dump()}:
        raise ValueError('Scoreboard identity does not match persisted configuration')
    if snapshot['evaluation_identity']['benchmarks'][spec.dataset]['review_pending']:
        raise ValueError('Cannot publish a pending review')
    report = Report.from_json(str(root / 'reports' / task.model_id / f'{spec.dataset}.json'))
    summary = report.execution_summary
    if (
        not summary
        or summary.incomplete
        or summary.errored
        or not summary.succeeded
        or report.model_name != task.model_id
        or report.dataset_name != spec.dataset
    ):
        raise ValueError('Incomplete or mismatched report')
    details = {key: [] for key in BUCKETS}
    truncated = count = 0
    for subset, totals in summary.subsets.items():
        name = f'{spec.dataset}_{subset}.jsonl'
        with (root / 'reviews' / task.model_id / name).open() as rows:
            reviews = {r.index: r for r in map(ReviewResult.model_validate_json, rows)}
        if set(reviews) != set(range(totals.requested)):
            raise ValueError(f'Incomplete reviews for {subset}')
        with (root / 'predictions' / task.model_id / name).open() as rows:
            for row in map(json.loads, rows):
                calls = validate_calls(row, task)
                review = reviews.pop(row['index'])
                bucket, detail, cut = _detail(row, review, calls)
                if len(details[bucket]) < 20:
                    details[bucket].append(detail)
                truncated += cut
                count += 1
    if count != summary.requested or count % spec.repeats:
        raise ValueError('Missing predictions or incomplete repeat group')
    config = spec.generation(task.seed)
    sampling = dict(
        max_generated_tokens=config.max_tokens,
        temp=config.temperature,
        top_k=config.top_k,
        top_p=config.top_p,
        presence_penalty=config.presence_penalty,
        frequency_penalty=config.frequency_penalty,
        penalty_decay=config.extra_body['penalty_decay'],
        seed=config.seed,
    )
    return Score(
        model=endpoint.identity(),
        benchmark_name=spec.selector,
        field=spec.field,
        cot_mode=spec.cot_mode,
        sampling_config=sampling,
        num_samples=count // spec.repeats,
        avg_k=spec.repeats,
        score=spec.score(report),
        truncation_rate=truncated / count,
        **details,
    )


def add_benchmarks(client: httpx.Client, score: Score) -> dict:
    """Register one configured selector and field."""
    result = client.post(
        'add_benchmarks',
        json={
            'name': score.benchmark_name,
            'field': score.field,
            'framework': 'evalscope',
            'num_samples': score.num_samples,
            'avg_k': score.avg_k,
        },
    )
    result.raise_for_status()
    return result.json()


def _matches_row(row: dict, payload: dict) -> bool:
    for key, expected in payload.items():
        if key in BUCKETS:
            continue
        actual = row.get(key)
        if (
            isinstance(expected, (int, float))
            and not isinstance(expected, bool)
            and isinstance(actual, (int, float))
            and not isinstance(actual, bool)
        ):
            if not math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-6):
                return False
        elif actual != expected:
            return False
    return True


def upload(client: httpx.Client, score: Score) -> dict:
    """Confirm the active row and all detail buckets, including after a duplicate response."""
    payload = score.model_dump(mode='json')
    result = client.post('upload', json=payload)
    if result.status_code != 409:
        result.raise_for_status()
    scores = client.get('scores')
    scores.raise_for_status()
    matches = [row['id'] for row in scores.json() if not row['is_expired'] and _matches_row(row, payload)]
    if len(matches) != 1:
        raise ValueError('Could not verify a unique active Scoreboard row')
    details = client.post('details', json=matches)
    details.raise_for_status()
    if details.json() != [{'score_id': matches[0], **{key: payload[key] for key in BUCKETS}}]:
        raise ValueError(f'Scoreboard details differ for score {matches[0]}')
    return {'id': matches[0], 'score': score.score, 'truncation_rate': score.truncation_rate}


def publish(endpoint: Endpoint, spec: Benchmark, task: TaskConfig, target: Literal['test', 'production']) -> dict:
    """Register and upload using environment-specific credentials."""
    score = build_score(endpoint, spec, task)
    suffix = '_TEST' if target == 'test' else ''
    url = os.environ[f'SCOREBOARD_API_BASE_URL{suffix}'].rstrip('/').removesuffix('/api') + '/api'
    token = os.environ[f'SCOREBOARD_PUBLICATION_TOKEN{suffix}']
    with httpx.Client(
        base_url=f'{url}/',
        headers={'Authorization': f'Bearer {token}'},
        timeout=httpx.Timeout(600.0, connect=30.0),
    ) as client:
        add_benchmarks(client, score)
        return upload(client, score)

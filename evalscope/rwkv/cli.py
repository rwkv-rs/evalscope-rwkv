"""Run independent native evaluation queues for configured RWKV models."""

import argparse
import multiprocessing
from contextlib import nullcontext
from pathlib import Path
from time import strftime

from .agents import deep_swe_router
from .configs import Benchmark, Endpoint, read_benchmarks, read_models
from .runner import evaluate


def _queue(
    endpoint: Endpoint, specs: list[Benchmark], args: argparse.Namespace, root: Path, route_dir: Path | None = None
) -> None:
    failures = []
    for spec in specs:
        directory = root / endpoint.model_name / spec.selector
        try:
            resume = bool(args.use_cache and (directory / 'configs/task_config.yaml').exists())
            if args.rerun_review and not resume:
                raise ValueError('Review rerun requires an existing prediction cache')
            task = spec.task(endpoint, directory, args.limit, resume, args.rerun_review)
            if not args.upload_only:
                report = evaluate(endpoint, spec, task, route_dir)
                print(
                    f'{endpoint.model_name} {spec.selector} score={spec.score(report)} output={directory}', flush=True
                )
            if not args.no_upload:
                from .scoreboard import publish

                result = publish(endpoint, spec, task, args.scoreboard)
                print(f'{spec.selector} uploaded id={result.get("id")}', flush=True)
        except Exception as error:
            failures.append(spec.selector)
            print(f'{endpoint.model_name} {spec.selector} failed ({type(error).__name__}): {error}', flush=True)
    if failures:
        raise SystemExit(f'Failed selectors for {endpoint.model_name}: {", ".join(failures)}')


def main() -> None:
    """Run the selected queues or publish verified results from disk."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', type=Path, default=Path('configs/models.toml'))
    parser.add_argument('--benchmarks', type=Path, default=Path('configs/benchmarks.toml'))
    parser.add_argument('--only', help='Comma-separated selectors')
    parser.add_argument('--model-name', action='append')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--scoreboard', choices=['test', 'production'], default='test')
    paths = parser.add_mutually_exclusive_group()
    paths.add_argument('--use-cache', type=Path)
    paths.add_argument('--work-dir', type=Path)
    parser.add_argument('--rerun-review', action='store_true')
    upload = parser.add_mutually_exclusive_group()
    upload.add_argument('--no-upload', action='store_true')
    upload.add_argument('--upload-only', action='store_true')
    args = parser.parse_args()
    if (args.upload_only or args.rerun_review) and not args.use_cache:
        parser.error('--upload-only and --rerun-review require --use-cache')
    if args.upload_only and args.rerun_review:
        parser.error('--upload-only cannot rerun reviews')
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    endpoints = read_models(args.models)
    specs = read_benchmarks(args.benchmarks)
    if args.model_name:
        if set(args.model_name) - {m.model_name for m in endpoints}:
            parser.error('Unknown --model-name')
        endpoints = [m for m in endpoints if m.model_name in args.model_name]
    if args.only:
        selectors = [item.strip() for item in args.only.split(',') if item.strip()]
        if not selectors or set(selectors) - {s.selector for s in specs}:
            parser.error('Unknown benchmark selector')
        specs = [s for s in specs if s.selector in selectors]
    root = args.use_cache or args.work_dir or Path('outputs/rwkv') / strftime('%Y%m%d_%H%M%S')
    if len(endpoints) == 1:
        return _queue(endpoints[0], specs, args, root)
    pier = not args.upload_only and any(spec.dataset == 'deep_swe' for spec in specs)
    with deep_swe_router() if pier else nullcontext() as route_dir:
        workers = [
            multiprocessing.get_context('spawn').Process(target=_queue, args=(m, specs, args, root, route_dir))
            for m in endpoints
        ]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join()
    if any(w.exitcode for w in workers):
        raise SystemExit(1)

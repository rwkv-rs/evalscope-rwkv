# AGENTS.md

EvalScope — LLM evaluation framework with a registry-based plugin architecture. This file is the contract for AI coding agents working in this repo.

## RWKV integration objectives

Use this repository to evaluate RWKV models on EvalScope's supported benchmarks (Coding, Agent, Math, Knowledge/QA, Reasoning, Instruction Following, and Long Context; excluding multimodal VLM benchmarks unless explicitly requested), integrating through EvalScope's native evaluation pipeline, model APIs, benchmark adapters, and result formats, and publishing verified scores and details to Scoreboard (`https://eval.rwkv.rs/test` for smoke validation and `https://eval.rwkv.rs` for production). Preserve the behavior and scores of other models and the upstream EvalScope pipeline. Use an existing EvalScope implementation as the prototype for new code; retain its generic names and conventions, and use `RWKV` names for model-specific counterparts.

Isolate RWKV-specific model APIs, prompts, decoding defaults, scoring policies, Scoreboard publication, and configuration in dedicated RWKV subclasses and modules (registered via EvalScope's native registries or private RWKV entry points) rather than mutating shared upstream registries, benchmark adapters, metric singletons, or default prompt functions in place. Native tasks and models loaded before and after RWKV configuration must retain unchanged behavior. Keep any external deployment or relay scripts (for example under `temp/`) outside EvalScope's core package and prototype rules.

Ignore the LightEval requirement for RWKV multiple-choice candidate sequence-likelihood (`LOGPROBS` / `/v1/completions`) scoring; EvalScope evaluates RWKV models via `/v1/chat/completions` generative and agentic rollouts.

This repository owns its EvalScope integration, evaluation results, and Scoreboard publication for EvalScope-registered benchmarks. Inference service lifecycle, weights, `wkv_mode`, endpoint manifests, and Scoreboard server code belong to their respective external projects. Do not modify those projects from this checkout. The current `openai_api` implementation in `evalscope/models/openai_compatible.py` uses chat completions.

## RWKV evaluation contract

These rules apply to RWKV evaluation work and do not change native EvalScope behavior for other models.

- Obtain explicit user approval before a score-affecting change to prompts, evaluation mode, stop behavior, token budgets, answer extraction, scoring, expected-score handling, or aggregation. A request for that specific change is approval; a cleanup or refactor alone is not.
- Use the benchmark's native dataset, splits, sample and target mapping, tools, execution environment, metrics, and aggregation. Record the benchmark contract and the EvalScope prototype before implementation. Follow the evaluation-version rules below when semantics change.
- For generation, use `/v1/chat/completions` with the configured RWKV chat template (`assistant`, `bot`, or `function_calling`) and `chat_template_kwargs`: `rwkv_prompt_template`, `rwkv_generation_prompt` (`open_think` for CoT/Open Think; `fake_think` for FakeCoT/Fake Think), and `fake_cot_mode: true` for FakeCoT/Fake Think. Pass `return_prompt_text: true` so the backend returns the server-rendered prompt (`prompt_text` / `rendered_prompt`). CoT/FakeCoT must not inherit an answer-only newline stop; let the model finish through its own stop/EOS protocol. Verify the actual request endpoint, prompt, reasoning mode, tool calls, and stop behavior in logs.
- Preserve the actual request messages, raw response, and captured server-rendered prompt; fail closed rather than silently substituting reconstructed messages when a server-rendered prompt is expected from the endpoint. For Agent tasks retain the full trajectory, tool calls, observations, and execution outcomes; do not reconstruct inputs or discard structured tool calls when preparing results.
- Before grading generated text, remove RWKV reasoning and assistant-message wrappers; an unterminated `<think>` trace is failed or truncated, not a completed answer. For LiveCodeBench, extract the final fenced program. Keep the raw response and extraction-failure reason alongside the extracted code or final answer.
- Configure generated-token budgets explicitly per model and task: 4096 for normal generation and 24576 for high-difficulty reasoning, unless the user or benchmark specifies otherwise. These are output-token budgets, not total context limits; do not subtract prompt tokens or infer server context from them. A response reaching the output limit without a completed answer is truncated. Record declared context metadata separately from any measured server context limit.
- Verify that the `assistant`, `bot`, and `function_calling` RWKV prompt templates match the selected weights and server. For Open Think use temperature `0.96`, top-p `0.90`, top-k disabled (`-1`, or `0` where the client schema requires `>= 0`), presence penalty `1.0`, frequency penalty `0.09`, and penalty decay `0.994`; for Fake Think use temperature `1.0`, top-p `0.28`, top-k `32`, and disable penalties (`presence_penalty 0.0`, `frequency_penalty 0.0`, `penalty_decay 1.0`); for Open Think with function calling use temperature `0.96`, top-p `0.90`, top-k disabled (`-1` or `0`), and disable penalties. Apply these settings only to the corresponding RWKV mode, and verify the server accepts them.

### Benchmark onboarding and validation

Before adding or changing an RWKV Coding or Agent benchmark configuration, document the dataset revision, subset and split; sample fields and targets; metric and aggregation; reasoning mode; actual request endpoint; prompt and template; stop conditions and output budget; extraction, execution, failure, and truncation semantics. For Agent tasks also record the tools, environment, step limits, and success criteria. Audit every affected subset and selector. Include hermetic tests of those contracts and confirm non-RWKV behavior remains unchanged before and after RWKV configuration.

Before declaring an added or modified RWKV benchmark design complete, run a ten-question smoke evaluation with both the 1.5B and 2.9B models, upload the smoke results to the Scoreboard test environment (`https://eval.rwkv.rs/test`), and inspect the populated EvalScope reports, predictions, reviews, and Scoreboard test dashboard details (starting a run or passing unit tests alone is not acceptance). Verify actual requests, prompts, modes, budgets, and truncation. Inspect correct, incorrect, and failed outputs: ignore model capability errors, but fix confirmed extraction, grading, or tool-parsing defects (including overly lenient graders) within the authorized scope; for Agent tasks inspect trajectories, tool calls, and execution outcomes. If wait time is unexpectedly long, check for repeated dataset reads, inference saturation, synchronous or racy grading/sandbox execution, and incremental per-sample persistence. Compare scores with similarly sized Qwen3.5 models (e.g. `Qwen3.5-2B`) under comparable conditions as a sanity check.

Derive evaluation identity from configuration (`served-model-name` / exact weight version, declared `ctx_len`, and preview vs release status) rather than hardcoding a specific release series name. Record the exact model and weight version, benchmark and evaluation version, sample count, repeats and k-metrics, mode, request type, prompt template, decoding settings, output budget, declared context metadata, score, and truncation rate. Truncation rate is the number of samples reaching the output limit without a completed answer divided by the total sample count. Keep credentials in the environment or root-only files, never in source, logs, or command arguments.

When correcting results, retain the original predictions and review details, reuse compatible predictions for review-only changes, and rerun only affected model/benchmark pairs. Verify the corrected scores, requests, budgets, and truncation rates.

### Throughput, transport, and resumption

- Use `rwkv-szx-4090x4-ip129` for live evaluations and `https://i.rwkvos.com` as the inference API. Confirm the active deployments, endpoints, and capacities before a run:
  - **Resident pool (`115`)**: `1.5B_bsz128`, `2.9B_bsz512`, `7.2B_bsz384`, `13.3B_bsz448 (PP2)`.
  - **Extra pool (`129`, one model at a time)**: DP4 for `1.5B_bsz512`, `2.9B_bsz512`, and `7.2B_bsz384`; DP2 + PP2 for `13.3B_bsz448` (`bsz` is per serving replica).
- Prefer dynamic concurrency discovery over hardcoded per-model concurrency: query gateway `GET /model/info`, sum `max_parallel_requests` across active (non-blocked) deployments matching the configured `model_name`, and set request concurrency slightly above the sum of active resident and extra pool `max-num-seqs` (e.g. ~105% of active capacity, counting DP replicas while PP stages share capacity). Recalculate both affected models when the extra pool moves, and balance traffic using actual load.
- When relaying the `129` extra pool through the `irwkv` project: call `GET /model/info` to identify its old deployment, `POST /model/delete` with its `id`, switch `irwkv-129@<size>.service`, verify weights and health, then call `POST /model/new` (using the extra pool's own credentials and served model) to join the group matching the configured `served-model-name`. Confirm gateway worker refresh and update concurrency; keep `115` resident entries unchanged.
- Aim for GPU utilization of at least 97% and VRAM headroom below 10%; measure actual utilization, running and waiting requests, and token-throughput deltas for each pool. Report an inference-side performance issue rather than assuming configured concurrency proves saturation. Investigate HTTP transport bottlenecks without reducing requested producer concurrency unless the user approves.
- Use SSE streaming (`stream=True` with `stream_options={"include_usage": True}`) for long RWKV generative rollouts so multi-minute CoT generations avoid silent HTTP/proxy timeouts while preserving server-rendered `prompt_text`, `reasoning_content`, tool calls, `finish_reason`, and `usage` from stream chunks. Enforce both a per-chunk read timeout and an overall per-response wall deadline; fail closed if the stream ends without `finish_reason` or `usage`, or returns `finish_reason="error"`.
- Size shared HTTP client connection pools (`max_connections` and `max_keepalive_connections`) to match request concurrency, enable TCP keepalive (e.g. idle 60s, interval 15s, count 4), and scope client/SDK caches to that transport.
- Use a thread-safe per-client shared retry cooldown and single-probe half-open circuit breaker across generation and capacity-discovery requests. Retry only transient transport or gateway errors (`408`, `429`, `5xx`, network/timeout/stream-protocol errors; never SSL, invalid URL, or non-retryable `4xx`), honor `Retry-After`, log `X-Request-ID` and gateway call IDs with credentials redacted, and avoid retry storms during gateway outages without capping concurrency or failing long runs on transient errors.
- For production runs covering all four model pools, run them concurrently in independent processes with independent benchmark queues, failure handling, and resumption; never serialize models or impose a cross-model benchmark barrier. Scoped reruns need only the affected model/benchmark pairs. If transient evaluation units are used, restart pools independently and remove those units after the work. They must not become a permanent scheduler or manage inference services.
- Reuse EvalScope's per-sample prediction and review caches (`evalscope/api/evaluator/cache.py`), `use_cache`, and `rerun_review` for interruption recovery. Persist completed rollouts promptly to disk so an interruption loses only in-flight requests, resume missing work, and reuse compatible predictions for review-only changes. Verify cache compatibility (model identity, seed, output budget, captured prompt/metadata, and split-local sample IDs) before reuse; prefer a scoped temporary migration (e.g. in `/tmp`) over rerunning unaffected work when requirements or fixes change.
- Before stopping or restarting a producer (including during extra-pool relay), inspect its PID arguments, cgroup, unit metadata, and output path and confirm it owns the affected results. Leave inference, gateway, and unrelated evaluations running.

### RWKV references

- [RWKV-7 NumPy implementation](https://github.com/BlinkDL/RWKV-LM/blob/main/RWKV-v7/rwkv_v7_numpy.py) and [RWKV-7 Qwen3.5 runner](https://github.com/BlinkDL/RWKV-LM/blob/main/RWKV-v7/run_rwkv7_qwen35.py).
- [Albatross inference engine](https://github.com/BlinkDL/Albatross).
- [transformers-rwkv](https://github.com/rwkv-rs/transformers-rwkv/tree/rwkv) and [RWKV-7 transformer weights](https://huggingface.co/rwkv-rs/rwkv7-g1-st) for model-specific prompt templates.
- [RWKV-7 released weights](https://huggingface.co/BlinkDL/rwkv7-g1/tree/main) and [test weights](https://huggingface.co/BlinkDL/temp-latest-training-models/tree/main). Weight naming convention: `{arch_version}-{data_version}-{param_size}-{release_date}-{ctx_len}.pth` (e.g. `rwkv7-g1h-7.2b-20260710-ctx10240.pth`, with `arch_version` in `rwkv7`/`rwkv7a`/`rwkv7b` and `param_size` in `0.1b`, `0.4b`, `1.5b`, `2.9b`, `7.2b`, `13.3b`). Identify weights by their complete version and distinguish declared weight context from measured server limits. The default inference `wkv_mode` is `fp32io16`.

## Setup

Use `uv` to manage this repository's dedicated `./.venv`; do not use another project's environment or share this environment with other projects. Activate it before running the development commands below.

```bash
uv venv .venv
source .venv/bin/activate
uv pip install -e .    # basic install
make dev               # dev + perf + docs extras + pre-commit
```

Python ≥ 3.11. Dependencies: `requirements/framework.txt` + `pyproject.toml [project.optional-dependencies]` (extras: `opencompass`, `vlmeval`, `rag`, `perf`, `app`, `aigc`, `sandbox`, `service`, `dev`, `docs`, `all`, plus per-benchmark extras).

## Build, lint, test

```bash
make lint                                                                       # apply Ruff fixes/formatting and run all pre-commit checks
make lint-imports                                                               # architecture contracts (import direction, see .importlinter)
pytest tests/cli/test_all.py::TestRun::test_ci_lite -v -s -p no:warnings        # CI smoke test
pytest tests/perf/test_perf_basic.py::TestPerfBasic::test_multi_parallel_sweep -v -s    # perf
```

Commits failing `make lint` are rejected on `main`.

Choose validation for the changed behavior: targeted tests for code changes, perf tests for perf changes,
and diff/link/format checks for documentation-only or instruction-only edits. Run the Submission checks
before committing. After relevant checks pass, repeat or broaden them only for new changes, failures,
or unresolved concerns. Local checks and fixes within the requested scope do not need repeated approval.

## Docs generation

Benchmark detail pages (`docs/{zh,en}/benchmarks/<name>.md`) and meta cache (`evalscope/benchmarks/_meta/<name>.json`) are **auto-generated** from each adapter's `BenchmarkMeta.description` + dataset statistics. Do not hand-edit those files.

Every `BenchmarkMeta.description` must be English Markdown with these sections in this order:

1. `## Overview`: benchmark purpose and scope.
2. `## Task Description`: bullet fields for `Task Type`, `Input`, `Output`, and `Domain` (use a more precise fourth field such as `Modalities` or `Grading` only when `Domain` does not apply).
3. `## Key Features`: dataset scale/source, evaluated capabilities, and version-specific behavior.
4. `## Evaluation Notes`: metrics, scoring procedure, runtime/dependency requirements, and compatibility limits.

Do not replace these required headings with benchmark-specific headings. Add extra sections only when the four required sections are insufficient.

When you add a benchmark or change its `BenchmarkMeta.description`, run:

```bash
make docs-pipeline BENCHMARK="<name1> <name2>" FORCE=1   # update _meta JSON + translate descriptions to zh
make docs-generate                                        # render .md files from _meta
```

Targets: `docs-update` (meta only), `docs-update-stats` (+ dataset statistics), `docs-translate` (zh), `docs-pipeline` (stats + translate), `docs-generate` (.md), `docs` (full Sphinx HTML build).

Conventions:
- `BENCHMARK="a b c"` selects benchmarks; omit for `--all`.
- `FORCE=1` appends `--force` to recompute even if data is cached.
- `WORKERS=N` parallelism (default 4).
- `--translate` calls an LLM; needs `DASHSCOPE_API_KEY` (or equivalent) in env.

## Quick eval

This Coding example requires the `sandbox` extra and a working Docker engine.

```bash
evalscope eval --model Qwen/Qwen2.5-0.5B-Instruct --datasets humaneval --limit 5 \
  --sandbox '{"enabled": true, "engine": "docker"}'
```

```python
from evalscope import TaskConfig, run_task
from evalscope.config import SandboxTaskConfig

task_config = TaskConfig(
    model='Qwen/Qwen2.5-0.5B-Instruct',
    datasets=['humaneval'],
    limit=5,
    sandbox=SandboxTaskConfig(enabled=True, engine='docker'),
)
run_task(task_config)
```

## Code style (enforced)

- **Line width 120**, 4-space indent, LF endings, trailing newline at EOF.
- **Quotes**: single quotes, enforced by the Ruff formatter.
- **Linting**: Ruff's `E`, `F`, and `W` rules for maintained source files.
- **Imports**: Ruff's `I` rules, with `evalscope` detected as first-party and standard import sections.
- **f-strings** for formatting (no `%` or `.format()` unless necessary).
- **Type hints required** on every function signature.
- **English only** for comments and docstrings.
- **Public APIs need docstrings**; internal helpers only when intent is non-obvious.
- `# TODO:` prefix for pending work.

| Element | Style |
| --- | --- |
| Class | `PascalCase` |
| Function / variable | `snake_case` |
| Constant | `UPPER_SNAKE_CASE` |
| Private | `_leading_underscore` |
| Handler function | `handle_` prefix |
| Benchmark adapter file | `<name>_adapter.py` |

**Ruff ignore list** (`pyproject.toml`): `E501, F401`. Do not expand — new ignores must be justified in the PR.

## Design rules

- **Early returns** over nested conditionals.
- **Minimal changes**: only touch code related to the current task; no drive-by cleanup.
- **Pydantic-first**: cross-module data contracts use Pydantic models. Use `TaskConfig` / `Arguments` for configuration — never raw dicts at module boundaries.
- **Web API responses**: successful JSON responses consumed by the dashboard use models from `evalscope/service/api_models/` and `json_response()`. Regenerate frontend contracts with `cd evalscope/web && npm run contracts:generate`; never hand-edit generated artifacts or add parallel response schemas.
- **Reuse existing patterns**: new benchmarks / models / metrics go through existing registries and adapter base classes — no parallel mechanisms.
- **Import direction**: `.importlinter` encodes the allowed direction between packages, checked by `make lint-imports` (a local check — it is not part of CI). Its `ignore_imports` lists are an explicit debt inventory of dependencies that exist today; do not append to them to silence a new violation. Nothing in the core (`api`, `evaluator`, `report`, `metrics`, `models`, `perf`) may import `evalscope.benchmarks` — that contract has no exemptions.
- **DRY** but don't over-abstract just to remove minor duplication.

## Tests

- Live under `tests/`; files `*test*.py`, classes `Test*`, functions `test_*`.
- New benchmark / model / metric **must** ship a minimal runnable test (pattern: `tests/cli/test_all.py::TestRun::test_ci_lite`).
- Mock external services — no reliance on real network / paid APIs.

## Architecture pointers

Use the relevant source pointers below when the task touches that area; this is not a required reading list:

| Topic | Source of truth |
| --- | --- |
| Main flow | `evalscope/run.py` → `evalscope/evaluator/evaluator.py` |
| Config schema | `evalscope/config.py` (`TaskConfig`) |
| Registries | `evalscope/api/registry.py` |
| Benchmark contract | `evalscope/api/benchmark/benchmark.py` (`DataAdapter`, `BenchmarkMeta`) |
| Model layer | `evalscope/api/model/model.py`, `evalscope/models/model_apis.py` |
| CLI dispatch | `evalscope/cli/` |
| Cache schema | `evalscope/api/evaluator/cache.py` |
| Web API response contracts | `evalscope/service/api_models/`, `evalscope/service/responses.py`, `evalscope/web/src/api/generated/` |

**Registry decorators**: `@register_benchmark`, `@register_model_api`, `@register_metric`, `@register_aggregation`, `@register_filter`, `@register_evaluator`.

**Coding and Agent adapters**: extend `DefaultDataAdapter`, `AgentAdapter`, or `AgentLoopAdapter` as appropriate. Reuse `CodeExecutionSandboxMixin` for sandboxed code evaluation, `evalscope/api/agent/` for agent loops and tool execution, and `LLMJudgeMixin` when a judge is needed.

**Non-native backends** live under `evalscope/backend/` (OpenCompass, VLMEvalKit, RAGEval) and are dispatched from `run.py` with their own BackendManager.

## Adding a benchmark

1. Create `evalscope/benchmarks/<name>/<name>_adapter.py`.
2. Extend the appropriate adapter, such as `DefaultDataAdapter` for Coding or `AgentLoopAdapter` for an agent loop, and override `record_to_sample()` (and optionally `sample_to_fewshot()`, `extract_answer()`). Reuse the sandbox and agent interfaces for execution.
3. Reuse the standard dataset flow (`load_subset()` and existing `DataLoader` implementations) for shuffle, limit, repeats, filtering, conversion, and indexing. Override the full `load()` flow only when the standard loaders cannot represent the source format, and keep custom loading limited to benchmark-specific parsing or validation.
4. Use `download_dataset_file()` or `download_dataset_snapshot()` for benchmark media and raw files; do not duplicate hub resolution, cache, path-safety, or download state inside an adapter.
5. Decorate with `@register_benchmark(BenchmarkMeta(name=..., ...))`.
6. Auto-discovered by globbing `evalscope/benchmarks/*/**/*_adapter.py`. Adapter modules are **loaded on demand**: `evalscope/benchmarks/_index.json` maps benchmark name → adapter module so a run imports only the adapters it uses. That file is **generated, never hand-edited** — run `make docs-update-index` (also run by `docs-update` / `docs-update-stats` / `docs-pipeline`) after adding, renaming or moving a benchmark. A name missing from the index still resolves by falling back to loading every adapter, so a stale index costs time, not correctness; `tests/api/test_benchmark_registry_contract.py` fails when it is out of date (run it locally — CI does not collect `tests/api/`).
7. Add a smoke test.

### Evaluation versioning

`BenchmarkMeta.evaluation_version` is the published version of a benchmark's evaluation semantics. New benchmarks
must declare their initial version explicitly. Raise the minor version when data, sample conversion, default prompt,
choice/target mapping, default scoring/judge, or aggregation semantics change; raise the major version for a rename
or task-definition replacement. Documentation, tests, and pure refactors do not change it.

## Adding a judge-scored benchmark

An adapter must **never** call `self.llm_judge.judge()` or parse a judge reply itself — that debt is fenced off by `tests/api/judge/test_gates.py`, which scans every file under `evalscope/benchmarks/` (helpers included, so moving a parser into `utils.py` does not evade it). Score through the JSON output contract in `evalscope/api/judge/` instead:

1. Pick a `scoring_policy` (`JUDGE_ONLY` or `JUDGE_DEFAULT`). Judge scoring always goes through the contract; there is no opt-in flag and no legacy path.
2. **Single verdict per sample:** implement `judge_definition(context)` and return `JudgeDefinition.labels(...)` for a label mapping or `JudgeDefinition.numeric(...)` for a 0-1 rating. A generic `prompt_template` must state grading criteria only: `OutputContract.instruction()` appends the reply format. An adapter that preserves an official fixed output template may keep that format instruction instead, provided its `OutputContract` schema matches the official template.
3. **Custom shape (multiple cases, ratings, rubrics):** `judge_definition(context)` declares a Pydantic `schema_model`, wraps it in `OutputContract`, and returns `JudgeDefinition.workflow(...)`:
   - `cases` contains one `JudgeCase(case_id, output_contract, metadata)` per thing to judge.
   - `request(case, placement, completed, context)` renders messages and appends `case.output_contract.instruction()` so the prompt and parser cannot drift. An official fixed output template may be used instead when its required fields and constraints match the case's `OutputContract` schema.
   - `reduce(verdicts, context)` folds parsed verdicts into `{metric: value}`. Read a verdict's context from `CaseVerdict.metadata`, never by parsing `case_id`.
   - Optional `expand`, `fallback`, and `finalize` callbacks handle staged cases, rule fallbacks, and score finalization. They may be nested functions or private adapter helpers, but are passed only through the returned definition.
4. **Rule short-circuit:** if deterministic scoring settles the sample before judge I/O, return `JudgeDefinition.skip(score, reason='...')`. The non-empty reason is persisted in `Score.metadata` as `judge_skipped=True` and `judge_skip_reason`; the web review panel displays it as rule-based scoring.
5. The executor owns request execution, position swap, repeats, multi-judge aggregation and fail-closed exclusion. Transport retries belong to the model implementation; a reply that fails the contract is not automatically retried and excludes the sample from the metric — never scored 0 or full credit — so a metric's `num` can be below the sample count.
6. Add a scripted-judge test in `tests/api/judge/test_migrated_adapters.py` covering a valid verdict, a parse failure (prose / malformed), and a transport `[ERROR]`. The valid verdict must score; each failure must exclude, not silently score. A judge double must carry the surface the definition reads (`score_type`, `score_mapping`, `build_prompt`), and be injected through the `llm_judge` setter rather than a private attribute.

## Conventions & gotchas

- `eval_type`: `openai_api`, `openai_responses_api`, `systemone_api`, `autotrust_api`, `anthropic_api`, `litellm`, `llm_ckpt`, `mock_llm`, `text2image`, `text2speech`, `image_editing`, `custom`. Deprecated aliases: `server` → `openai_api`, `checkpoint` → `llm_ckpt`.
- `limit`: `int` = count, `float` = fraction.
- `repeats`: duplicates items for k-metrics. `generation_config.n` is deprecated and mapped.
- Use `generation_config` for runtime params. `TaskConfig.timeout` / `stream` are deprecated — forwarded with a warning.
- `dataset_args` merges into `BenchmarkMeta._update()` (supports `local_path`, `filters` OrderedDict prepended).
- Models are memoized by `(name, eval_type, config, base_url, api_key, args)`.
- Use `@thread_safe` for model creation, `run_in_threads_with_progress` for concurrent eval.
- Outputs land in `outputs/<timestamp>/{logs,predictions,reviews,reports,configs}/` (see `OutputsStructure`). `use_cache` resumes runs; `rerun_review` recomputes scores only.
- `evalscope app` CLI command is **deprecated** (see `evalscope/cli/start_app.py`) — use `evalscope service` for the Web dashboard.

## Sync upstream

When syncing with upstream EvalScope, first align RWKV changes with the existing implementation patterns, preserve non-RWKV behavior, and remove obsolete one-off wrappers and dead tests. After the sync, verify that the branch is not behind upstream and that any RWKV commits remain ahead as intended.

## Submission

```bash
make dev      # once
make lint     # apply fixes and run all checks before every commit
pytest tests/cli/test_all.py::TestRun::test_ci_lite -v -s -p no:warnings
```

## Pull request review

Before reviewing or re-reviewing a pull request, read the [pull request review guide](.github/PR_REVIEW.md) and follow its rules.

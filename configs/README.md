# RWKV evaluation contracts

The prototypes are `OpenAICompatibleAPI.generate`, `collect_stream_response` and its async counterpart,
`run.evaluate_model`, `DefaultEvaluator`, `CacheManager` and each registered adapter in
[the benchmark index](../evalscope/benchmarks/_index.json). Use the adapter's native system and user prompts,
sample fields, split, filters, tools, verifier and report primary metric. Versions below refer to the native
evaluation version. Unlisted dataset revisions follow the registered hub default. An omitted subset is
`default`. Metrics are means unless specified. An execution target denotes a verifier rather than a gold string.

Each turn uses `POST https://i.rwkvos.com/v1/chat/completions`, Open Think, SSE with usage, an empty stop
list and server EOS. A means `assistant`, F means `function_calling` with penalties disabled. A uses 24576
output tokens for the code and math problems and HLE, 4096 elsewhere. F uses 4096 per turn. Context metadata
never reduces these budgets. Retain the rendered prompt, request, original response, tools, observations and
outcome. Remove reasoning and assistant wrappers before passing text to the native extractor. Length stops
and open reasoning without an answer fail extraction. Count a truncated rollout once across turns. Reject
missing prompt, finish or usage and incomplete runs. Keep excluded judge cases out of scores.

| Selector and version | Source, subset and split | Prompt, target, execution and primary metric |
| --- | --- | --- |
| live_code_bench v1.2 | evalscope/livecodebench_code_generation_lite_parquet, release_v6 test | A. question_content and starter format → final fenced Python program. Native local public/private tests, 6 s timeout, accuracy pass@1. Empty fence or failed tests fail. |
| scicode v1.2 | evalscope/SciCode test | A. problem_id, dependencies and one prompt per sub_steps entry. Docker scicode-benchmark with HDF5 fixtures. All code tests on all steps required for main_problem_pass_rate. Also report subproblem rate. |
| swe_bench_pro v1.1 | ScaleAI/SWE-bench_Pro test | F. problem_statement → git diff. SWE toolcall Bash, 250 steps, per-instance Docker image and SWE-bench_Pro-os scripts. Resolved tests give accuracy. |
| swe_bench_verified_agentic v1.0 | princeton-nlp/SWE-bench_Verified test | F. problem_statement → patch. SWE toolcall Bash, 250 steps, instance container, SWE-bench harness regression and fix tests, accuracy. |
| swe_bench_multilingual_agentic v1.0 | SWE-bench/SWE-bench_Multilingual test | F. Same patch protocol and 250 steps with the multilingual harness and language-specific images. |
| nl2repobench v1.0 | evalscope/NL2RepoBench-Index at baa9dcd0c6b6bce38f8cafdd6f29879422891fdf, test, all repository IDs in tasks.json | F. instance_id → pinned start.md specification. Bash only, 300 steps, E2B agent and separate Docker-capable E2B grader. Hidden pytest test_pass_rate and resolved. |
| terminal_bench_v2 v1.1 | Harbor terminal-bench/terminal-bench-2 latest, test | A. Harbor task config → Terminus-2 shell commands, Docker, 200 turns. Official verifier reward, accuracy. |
| terminal_bench_v2_1 v1.1 | Harbor terminal-bench/terminal-bench-2-1 latest, test | A. Same task protocol, Docker and 200 turns, 2.1 verifier. |
| terminal_bench_v4_1 v1.0 | evalscope/terminal-bench v4.1.0 test | A. Harbor ≥0.28 and <1, Terminus-2 shell and artifacts, 200 turns, 1800 s agent timeout, native verifier timeout and Docker verifier accuracy. |
| deep_swe v1.0 | evalscope/deep-swe test | F. instruction → patch in Pier mini-swe-agent via LiteLLM chat, Docker, Pier task limits and verifier reward, accuracy. |
| swe_atlas_qna v1.1 | ScaleAI/SWE-Atlas-QnA test | F. prompt → reference_answer and rubrics, repository sandbox, Bash, 250 steps, judge resolve_rate and rubric_pass_rate. |
| mcp_atlas v1.0 | ScaleAI/MCP-Atlas train | F. PROMPT and ENABLED_TOOLS → GTFA_CLAIMS. MCP-Atlas service, enabled servers only, 100 steps and 100 calls. Judge coverage ≥0.75 gives a pass. |
| browsecomp v1.0 | evalscope/browse_comp test | A. Decrypt problem and answer with canary. Native single turn without web tools. Extract Exact Answer and apply normalized rule match, is_correct. |
| skillsbench v1.0 | local SkillsBench tasks directory, default, no hub split | F. Task instruction, no-skill, native Bash, 10 steps, per-task Dockerfile. Verifier reward.txt → normalized_score. |
| claw_eval v1.0 | claw-eval/Claw-Eval test, general and multi_turn. Runner d3f02d4938ab0832377d90535013def2b1a2fdc0 | F. Task ID → official tools, fixtures, turn limits and Docker sandbox. Official judge_score. claw_eval:pass_hat_k uses three trials per task and the native pass_hat_k aggregate. |
| automation_bench v1.0 | zapier/AutomationBench a321764ace3cfbe42289e6a13abef2f0f4f56fad, test, sales, marketing, operations, support, finance, hr | F. prompt → answer and simulated SaaS end state, api tools, 50 turns, Python ≥3.13 and verifiers 0.1.12.dev2. All scored assertions required for pass_rate. |
| toolathlon v1.1 | Toolathlon-Verified bundled task list, test, service protocol 1.3 | F. One private-mode job holds the selected tasks. Official remote tools, containers, step limits and scorer. Use service accuracy and retain job evidence. |
| draco v1.0 | evalscope/DRACO 70b096532524446da5e914694b0658a655131a33 test, all ten DOMAIN_SUBSETS | F. problem → answer with cited sources. Native agent, search and page retrieval MCP, 30 steps. Weighted judge normalized_score. |
| gdpval v1.0 | openai-mirror/gdpval train | F. prompt and reference files → final text or deliverables. Docker, Bash and Python, 250 steps. submission_ready measures artifact readiness. |
| job_bench v1.1 | evalscope/job-bench main, job_bench:easy selects easy | F. prompt and reference files → deliverables graded against rubric_json. Bash and Python, Docker, 250 steps. Weighted judge normalized_score. |
| researchrubrics v1.0 | evalscope/researchrubrics train | F. prompt → Markdown report against rubrics. Native Bash with network, 50 steps then finalization. Judge compliance_score with native aggregation. |
| aime26 v1.2 | evalscope/aime26 test | A. problem → answer or solution. Boxed math parser, integer-only comparison, accuracy. |
| hmmt26 v1.2 | evalscope/hmmt_feb_2026 train | A. problem → answer, HMMT extraction and numeric accuracy. |
| imo_answerbench v1.2 | evalscope/imo-answerbench train, Algebra, Combinatorics, Geometry, Number theory | A. Problem → Short Answer, Category partition. Native rule strategy, boxed math parser, numeric accuracy. |
| hle v1.0 | cais/hle test, all eight categories | A. question and type-specific system prompt → answer. Text-only via include_multi_modal=false. Judge accuracy. |
| health_bench_professional v1.0 | evalscope/HealthBench-Professional de2a232eec6ea7f7806d369f71b99ec9883a4769 test | A. conversation.messages → rubric_items. Physician reply withheld. Judge overall_score_length_adjusted, clipped mean. |
| longbench_v2 v1.0 | ZhipuAI/LongBench-v2 train, short, medium, long | A. Full context, question and choice_A through choice_D → answer letter. Native choice extraction and accuracy. |
| openai_mrcr v1.1 | openai-mirror/mrcr train, 2, 4 and 8 needles | A. JSON prompt history → answer with random_string_to_prepend. Native prefix check and sequence ratio, overall mrcr_score and token bins. |
| aa_lcr v1.1 | evalscope/AA-LCR test | A. Category and set documents plus question → answer. Official text files and judge accuracy. |

## Running a queue

Run from the checkout on `rwkv-szx-4090x4-ip129` in the activated project virtual environment.
Install the RWKV dependencies with `timeout 600s uv pip install -e '.[rwkv,sandbox]'`.
Install the selected adapters' native extras and datasets on that same host.
Export `RWKV_INFERENCE_API_KEY` in the producer environment. The model manifest holds the environment
variable name. The shared gateway client discovers capacity before each benchmark and uses a 300-second
chunk timeout and a four-hour wall deadline per generation attempt.

```bash
timeout 2h python -m evalscope.rwkv --models configs/models.toml --benchmarks configs/benchmarks.toml \
    --model-name rwkv7-g1n-1.5b --model-name rwkv7-g1n-2.9b --only aime26,hmmt26,imo_answerbench \
    --limit 10 --work-dir outputs/check --no-upload
```

Each selected model runs its own ordered queue in a separate process. Without filters, the runner selects
all models and selectors. Each selector writes its own EvalScope run under
`<root>/<model_name>/<selector>/`. A limit counts questions across subsets in native order, distributing
them round-robin and keeping full repeat groups. Toolathlon applies the limit inside its one service job.
The default seed is 42 and repeated trials use successive seeds.

Use `--use-cache outputs/check` in place of `--work-dir outputs/check` with the same limit and selection to
resume. Add `--rerun-review` to refresh reviews from compatible predictions. The native review cache tracks
pending reruns. The config snapshot holds the model identity, resolved benchmark, native evaluation version
and fingerprint. Prediction metadata under `model_output.metadata.rwkv` retains every request and raw
assembled completion, including the server-rendered prompt. Review metadata records extraction failures.

## Runtime requirements

- Judge runs use `JUDGE_MODEL`, `JUDGE_API_URL` (OpenAI-compatible base ending in `/v1`) and `JUDGE_API_KEY`.
  Claw-Eval uses its official judge. Its per-sample client routes both the model and judge locally so the
  official runner's configuration file contains placeholder credentials. Use a distinct judge model ID.
- Install the pinned Claw-Eval or AutomationBench packages listed in the adapters for their respective runs.
  AutomationBench requires Python 3.13 or newer. DeepSWE uses Pier inside Docker. Set `RWKV_DOCKER_GATEWAY`
  to the host bridge address reachable from that Docker environment. Inference credentials stay on the host.
- SkillsBench needs `SKILLSBENCH_TASKS_DIR`. NL2RepoBench needs `E2B_API_KEY` and `E2B_GRADER_TEMPLATE`.
  DRACO needs the MCP extra and `SEARCH_MCP_URL` for search and page retrieval. MCP-Atlas uses its own
  service at the adapter's configured URL. Toolathlon uses the official private-mode service.
- LiveCodeBench uses the native local program executor. Use an isolated evaluation host. ResearchRubrics
  also runs commands on the host with network access.

### Docker throughput

The gateway connection pool follows discovered model capacity. Live Docker trials per model are bounded
separately by `RWKV_SANDBOX_POOL_SIZE` and gateway concurrency. The default is 16 for GDPval, SkillsBench,
the three SWE-bench selectors and DeepSWE. Terminal-Bench defaults to 48 for v2, 32 for v2.1 and 24 for
v4.1. These are per-process ceilings. Size the combined workload against available CPU, RAM, Docker
bridge subnet pools (Harbor and Pier create 1–2 compose networks per live trial; expand
`default-address-pools` in `/etc/docker/daemon.json` when running >15–30 concurrent compose trials)
and image storage before running several models together. SciCode uses the variable for its native grading pool
and keeps generation independent. AutomationBench uses its Python environment without a Docker pool.

Each worker prepares the image for its own sample before starting a trial. Up to eight image pulls or
builds run per process. Producers on one host share per-image file locks under the EvalScope cache and
recheck Docker after acquiring a lock. SkillsBench, GDPval and DeepSWE require Docker Buildx.
Buildx reads the Docker CLI proxy settings and receives proxy environment overrides by name.
The Pro checkout is locked across RWKV processes during clone, fetch and checkout. A matching
pinned HEAD skips those Git operations. Harbor and Pier use the base images named by their tasks.
DeepSWE also shares images built from identical agent Dockerfiles generated by Pier across models.
With a fixed `RWKV_DOCKER_GATEWAY_PORT`, launch all DeepSWE
models in one CLI invocation so the parent can route that port to each sample's private Unix socket.

## Scoreboard

The default upload target is test. Set `SCOREBOARD_API_BASE_URL_TEST` and
`SCOREBOARD_PUBLICATION_TOKEN_TEST` in the publishing process. For an inspected production run,
select `--scoreboard production` and use `SCOREBOARD_API_BASE_URL` and `SCOREBOARD_PUBLICATION_TOKEN`.
Base URLs may include the trailing `/api` path. To publish after inspection, run the following command
on the host with the saved results.

```bash
timeout 5m python -m evalscope.rwkv --model-name rwkv7-g1n-1.5b --model-name rwkv7-g1n-2.9b \
    --only aime26,hmmt26,imo_answerbench --limit 10 --use-cache outputs/check --upload-only --scoreboard test
```

Registration uses the selector, field, framework, question count and repeat count. Publication takes the
score from the native report, including the explicit `pass_hat_k` metric for `claw_eval:pass_hat_k`.
Each bucket retains up to 20 details. Agent message fields containing nested data use JSON strings so
the Scoreboard string-valued message schema preserves tool calls, traces and execution evidence.
The truncation rate counts samples with a generation stopped at the output budget. A trace still open
at EOS is recorded as an extraction failure. The publisher verifies the active row and all detail buckets.

## Long-context smoke selection

Keep the full registered splits in the main manifest. For the 32,768-token deployments, the test run used
two separately named selections in the saved smoke manifest. `openai_mrcr:16k` uses the adapter's
`extra_params.max_context_size = 16384` filter with its native tokenizer. The first ten qualifying records
all had two needles. `longbench_v2:short` uses the first ten short records in source order with at most
70,000 context characters supplied through a local dataset mirror. No selected prompt was cropped.

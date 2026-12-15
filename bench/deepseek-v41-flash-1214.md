# DeepSeek V4.1 Flash 1214 benchmark and fleet handoff

The candidate is DeepSeek AI's public MIT-licensed
[DeepSeek-V4.1-Flash-1214 at `1589ebaad349c28fa53ee02584ff0b48c1728522`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522).
Its pinned config declares `DeepseekV41ForCausalLM`, `deepseek_v41`, and FP8
quantization. The pinned model card documents the encoding and says DeepSeek used
Claude Code for its coding benchmarks. AINode's vendored harness tasks measure a
different workload from the publisher's tasks. The existing AINode
`deepseek-v4-flash-dspark` recipe and historical results are reference material.
The fleet operator must establish the current serving artifact from the live owner.

## Before allocating an isolated run

- Helm confirms through AINode Hands whether there is a run or reservation for this
  checkpoint. Reuse its evidence or coordinate a paired run with its owner.
- The fleet operator supplies the current serving repository, exact revision or
  snapshot digest, served alias, owner and launch settings. Reproduce that baseline
  on the isolated pool. A fleet-wide model listing confirms alias visibility but
  cannot establish the loaded artifact or owner by itself.
- The fleet operator reserves matched existing GPU capacity, verifies storage and
  memory headroom, and supplies the isolated AINode proxy and authenticated access
  to inference and telemetry. Confirm the endpoint can reach only the intended
  benchmark instances. Keep the harness away from client data, paid provider
  endpoints and the operator's personal profile.
- AINode Hands confirms the benchmark path, the Claude Code adapter and CLI version,
  and an engine image pinned by digest that supports the candidate's architecture,
  tokenizer, chat template, reasoning and tool parsing. Check the exact loaded
  revision on the engine owner. If engine versions must differ, record both and
  treat any delta as a comparison of the two serving configurations.

## Offline interpreter preflight

The worktree's system Python failed with `No module named pytest`. The harness
runs hidden tests with the Python that starts `scripts/ainode-bench.py`. Installing
pytest for a different interpreter or seeing a successful harness dry run leaves
that dependency unchecked. The following setup was verified with CPython 3.12.3,
uv 0.12.24, pytest 9.2.0 and Claude Code 2.1.331. Run it from the repository root
with an approved Python 3.12.3 installation. The package install can use the
operator's approved wheel cache. The subsequent preflight and dry run are offline.

```bash
uv venv --python /usr/bin/python3 .venv
uv pip install --python .venv/bin/python \
  pytest==9.2.0 iniconfig==2.3.1 packaging==26.4 pluggy==1.7.0 pygments==2.21.0
PY="$PWD/.venv/bin/python"
"$PY" --version
"$PY" -m pytest --version
"$PY" - <<'PYCODE'
from ainode.bench.harness.runner import preflight_test_interpreter

reason = preflight_test_interpreter()
if reason:
    raise SystemExit(reason)
print("Harness interpreter preflight passed")
PYCODE
env -u AINODE_API_KEY "$PY" scripts/ainode-bench.py harness \
  --endpoint http://203.0.113.16:3000/v1 \
  --model deepseek-ai/DeepSeek-V4.1-Flash-1214 --label offline-plan \
  --harness claude --claude-effort medium --tasks 10 --attempts 2 --timeout 900 \
  --dry-run
```

Check that each printed hidden-test command uses `.venv/bin/python -m pytest`.
To repeat the repository regression tests, install the dev extras into the same
environment and run the selected tests through that interpreter.

```bash
uv pip install --python "$PY" -e '.[dev]' 'pytest==9.2.0'
"$PY" -m pytest -q --disable-warnings tests/test_bench.py tests/test_bench_auth.py \
  tests/test_bench_harness.py tests/test_bench_agentic.py \
  tests/test_catalog_provenance.py tests/test_bench_table.py
```

## Paired measurement

Run the following from the same AINode checkout for each variant on the same
isolated placement, using its exact served model ID in `MODEL` and a unique
`LABEL` per variant and repetition. `BASE` is the isolated proxy base without
`/v1`. Supply the credential through the approved `AINODE_API_KEY` environment
and keep shell tracing disabled. Run the harness command with `--dry-run` first.

```bash
"$PY" scripts/ainode-bench.py harness \
  --endpoint "$BASE/v1" --ainode "$BASE" --model "$MODEL" --label "$LABEL" \
  --harness claude --claude-effort medium --tasks 10 --attempts 2 --timeout 900

"$PY" scripts/ainode-bench.py \
  --url "$BASE" --ainode "$BASE" --model "$MODEL" --label "$LABEL" \
  --only single,prefill,sustained,concurrency,reasoning \
  --depths 4000,16000,32000 --streams 1,2,4,8,16 \
  --max-tokens 200 --sustained-tokens 1500 --reasoning-tokens 600 --no-think
```

Use the same GPU type and count, interconnect, TP layout, context ceiling, cache
policy, memory utilization limit and batch limits where supported. The throughput
CLI sends the listed output caps, requests streaming usage, and sets both
`enable_thinking` and `thinking` to false except in the reasoning section, which
tests false and true. It omits `temperature`, `top_p`, `top_k`, `min_p`, and
request `seed`. In its JSON, `settings.temperature: null` means omitted. The Claude
adapter requests medium effort and caps each invocation at 12 turns. It provides
no temperature, sampling, seed or token-cap CLI override. The harness's
`--max-output-tokens` and `--context-window` values do not configure Claude Code.

For the isolated throughput runs, propose pinning shared effective server
defaults to temperature 1.0, top-p 1.0, top-k disabled and min-p 0, using the
engine's supported generation-default controls. When both pinned vLLM builds
support these options, the proposed isolated launch settings are
`--generation-config vllm --override-generation-config '{"temperature":1.0,"top_p":1.0,"top_k":-1,"min_p":0.0}'`
and engine `--seed 0`. Confirm that the builds interpret `top_k=-1` as disabled.
The request seed stays omitted. Record the engine seed or RNG policy separately
and retain all repetitions. Before timing either protocol, verify settings from
the pinned server config and a
sanitized field-only summary of synthetic smoke requests. For Claude, record the
actual client-sent max tokens, sampling fields and effort mapping, then resolve
omitted fields against the server defaults. Record requested values, omissions,
effective values, source and unsupported options for each arm. Mark unknown
effective values as unknown. If one side cannot honor a proposed setting, agree
on a supported common value before repeating both arms. If the settings cannot
be matched or verified, report the measurements as specific to the observed
serving configurations and leave the replacement gate open.

Proposed run design for Helm and operator approval:

1. Run three paired repetitions on the same isolated allocation, with baseline
   then candidate in pairs one and three and candidate then baseline in pair two.
   After each bind, confirm routing and record 60 seconds of idle memory. Before
   each timed arm, run one single-request, one 4K prefill and one four-stream
   warmup with the same synthetic workload class and output caps on each arm.
   Exercise one untimed Messages tool round trip before harness scoring. Discard
   warmup results and use fresh prompts for timed requests. Start timing after
   30 seconds without benchmark requests. Repeat both arms of any pair affected
   by infrastructure faults, retaining the original failure evidence.
2. Keep each raw JSON privately with run labels `pair-01-baseline` and
   `pair-01-candidate` (increment the pair number). Capture sanitized stdout for
   missing sections and failures. For each pair, keep a manifest of UTC start and
   end, run order, AINode git SHA, dependency versions, Claude version, exact
   snapshots, engine digests, launch settings, effective decoding settings,
   synthetic task slugs in order, observed prompt and generated token counts,
   and whether usage came from server counters or a fallback. Record settings
   that differ and hash each preserved evidence file with SHA-256. Record package
   versions without editable-install paths and keep the commands with placeholders
   for endpoints and keys.
3. Sample used and total GPU memory every second on every rank, including the
   idle and active windows. Align memory, request and benchmark timestamps in
   UTC. Keep per-rank sample counts and peaks. The CLI tracks one selected node.
   Use operator telemetry for the other ranks, request status and errors,
   observed token usage, and finish reasons. Missing rank samples or truncated
   or incomplete streams leave the affected gate unresolved.
4. Keep raw records in the operator's approved private location. Publish only
   sanitized evidence according to [the benchmark schema](SCHEMA.md). Exclude
   endpoints, credentials, private identifiers, captured environments and
   local paths. Keep the measured numerics intact.

### Proposed acceptance gates

These are proposals for Helm and the fleet operator to sign off before the run.
No numerical fleet policy was available in the repository. Compare medians
over the three paired candidate/baseline ratios for each performance point.
Report each individual pair and actual prompt depth alongside the summary.

| Metric | Proposed gate |
| --- | --- |
| Quality | Across 30 task runs per arm, candidate pass@1 and pass@2 each meet or exceed the baseline count. Confirm the synthetic Messages tool round trip succeeds on both. |
| Errors | Zero transport errors, 429s, 5xx responses, harness infrastructure failures, crashes or timeouts in the measured runs. Every concurrency row completes all requested streams with server token usage. Report task assertion failures as quality verdicts. |
| TTFT | Candidate median ratio is at most 1.10 for short single-stream, each prefill depth, and each concurrency level's median TTFT. Compare matched observed prompt sizes and record the actual sizes. |
| Throughput | Candidate median ratio is at least 0.95 for single-stream and sustained decode and aggregate throughput at each concurrency level. |
| Memory | Candidate peak used memory on each rank is at most 105% of the paired baseline peak and at most 90% of that rank's reported total. Zero OOMs or engine restarts. Report idle and active peaks separately. |
| Soak | Keep the baseline available through a 30-minute candidate soak. Run a synthetic streamed request and Messages tool round trip every five minutes, with zero failed probes, OOMs or engine restarts, and keep memory within the same limit. At the end, require short-stream TTFT at most 110% and decode at least 95% of the paired baseline medians. |

## Replacement and rollback for the fleet operator

After Helm accepts the paired results and the operator approves a change window,
capture the baseline revision, engine digest, launch flags, placement, aliases
and routing target. Retain the baseline weights and engine image. Stage the
candidate under a distinct alias, leaving the stable route on the baseline.
Use the operator's supported launch workflow for the confirmed topology.

Check `GET /api/health` for AINode liveness, authenticated `GET /api/status`
on the owner for the intended ready instance and placement, and authenticated
`GET /v1/models` on the proxy for alias visibility. Smoke-test a synthetic
streamed chat completion and the Claude Code Messages/tool-call path through the
same proxy. Verify the candidate owner received the requests and check error
rates, TTFT and per-rank memory against the agreed limits. Switch the stable
route only after the checks pass. Keep the baseline available during the soak.

If bind, routing, tool parsing, health or agreed performance limits fail, route
back to the baseline immediately. If it was released, relaunch from the recorded
baseline snapshot and engine digest, wait for bind, and restore the stable alias.
Repeat the proxy health and synthetic inference checks on the restored route.
Drain and release the candidate only after the baseline is serving again.

Helm's operations lookup remains open. The fleet operator has yet to confirm the
live baseline and served alias, compatible pinned engine, sanctioned harness,
authenticated isolated endpoint or matched GPU reservation. The system-Python
pytest failure was reproduced and the isolated interpreter preflight passed.
No live benchmark or replacement was started.

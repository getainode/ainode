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

## Paired measurement

Run the following from the same AINode checkout for each variant on the same
isolated placement, using its exact served model ID in `MODEL` and a unique
`LABEL` per variant and repetition. `BASE` is the isolated proxy base without
`/v1`. Supply the credential through the approved `AINODE_API_KEY` environment
and keep shell tracing disabled. Run the harness command with `--dry-run` first.

```bash
python3 scripts/ainode-bench.py harness \
  --endpoint "$BASE/v1" --ainode "$BASE" --model "$MODEL" --label "$LABEL" \
  --harness claude --claude-effort medium --tasks 10 --attempts 2 --timeout 900

python3 scripts/ainode-bench.py \
  --url "$BASE" --ainode "$BASE" --model "$MODEL" --label "$LABEL" \
  --only single,prefill,sustained,concurrency,reasoning \
  --depths 4000,16000,32000 --streams 1,2,4,8,16 \
  --max-tokens 200 --sustained-tokens 1500 --reasoning-tokens 600 --no-think
```

Use the same GPU type and count, interconnect, TP layout, context ceiling, cache
policy, memory utilization limit and batch limits where supported. Record any
differences, the template and parser settings, actual prompt and output token
counts, AINode commit, engine and driver versions, and harness version. The
performance pass requests thinking off except in the reasoning section, which
measures both states. Confirm both engines honor the thinking switch and the
harness effort before scoring. If a requested setting is unsupported, agree on a
common setting and rerun both arms. Use the same warmup for both. Alternate order
across at least three paired repetitions and record the order.

Report harness pass@1, pass@2, crashes, timeouts and task wall time together.
Report single-stream and sustained decode, TTFT at each observed prompt depth,
and aggregate throughput and median TTFT at each concurrency. Include successful
stream counts and any rejected or truncated requests. Capture used and total GPU
memory on every rank at idle after bind and during the timed sections. The CLI
telemetry follows one selected node, so use synchronized operator telemetry for
the other ranks and report per-rank sample counts and cadence. Missing rank
telemetry leaves distributed memory incomplete. Preserve raw records privately
and apply [the benchmark schema](SCHEMA.md) before sharing results publicly.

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

The fleet operator still needs to supply the baseline identity, compatible engine,
confirmed harness and benchmark reservation, isolated endpoint and matched GPU
allocation. No live measurements are attached to this handoff.

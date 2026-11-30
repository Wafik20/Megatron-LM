# Native disk checkpoint switching validation

`elastic_pretrain.py` is a deterministic boundary-validation driver. Its step
phases are **not** the elapsed-time scheduler or a carbon experiment. The online
scheduler, profiler, and Phase A/B direct-transfer implementation remain unchanged.
Their shared legacy helper entrypoints retain their previous behavior.

## Supported scope

Use dense BF16 GPT with the local transformer implementation, FP32 ordinary
native distributed AdamW, fixed global batch and sequence length, and native
noninterleaved TP/PP/DP. Use `torch_dist` synchronous checkpoints with optimizer
and RNG enabled. Ownership-changing saves select the native fully-reshardable
optimizer format. The existing `--distrib-optim-fully-reshardable-mem-efficient`
option is a separately labeled measurement mode, not a fallback.

A switch requires initialized moments and a valid positive native Adam step on
every locally owned optimizer shard. Empty-owner ranks are valid. Lazy or partial
state fails collectively before saving or retirement; it is not initialized by a
dummy step. Step zero constructs the first selected phase directly. MBS-only
changes recalculate native microbatches without checkpointing; identical effective
layouts are no-ops.

MoE, CP, GTP rematerialization, VPP, precision-aware/quantized optimizers, optimizer
CPU offload, CUDA graphs, overlap, reruns, variable batches/sequences, finetuning,
model-only restoration and forced scheduler overrides are outside this fixture.
The driver starts a new attempt; durable restart acceptance is deferred.

## Schedule and scratch

```json
[
  {"phase": 1, "start_step": 0, "end_step": 2, "tp": 1, "pp": 1,
   "micro_batch_size": 1, "order": "tp-cp-ep-dp-pp"},
  {"phase": 2, "start_step": 2, "end_step": 4, "tp": 2, "pp": 1,
   "micro_batch_size": 1, "order": "tp-cp-ep-dp-pp"}
]
```

Pass `--elastic-schedule schedule.json --elastic-ckpt-dir /shared/scratch
--elastic-work-dir /shared/results` plus normal native model/training arguments.
The checkpoint directory is mandatory for multiple phases. Rank zero broadcasts
an attempt-unique child path. Every rank writes and reads visibility sentinels
before model construction. Multi-node scratch must be visible from every node;
visibility does not guarantee future storage availability.

Every native full-state roundtrip gets a new `switch_<serial>` root, including
repeated switches at the same iteration. Existing roots are rejected. Native
iteration directories and tracker/completion semantics remain authoritative.
Successful and failed snapshots are retained; there is no automatic retry,
cleanup, alternate backend, or return to source training after a failure.
Explicit native `--save`/`--save-interval` retain ordinary saving and final-save
behavior, separate from transient switch snapshots.

## Lifecycle and continuity

One `Runtime` record owns all phase-local model, optimizer, scheduler, config,
iterator, schedule, process-group and PP communicator references. `run_phase`
returns before teardown. The native roundtrip saves first, releases its owners
and model-bound config callbacks, clears native global buffers, and then calls
ordered native subgroup retirement while preserving WORLD. Destination setup
uses a fresh checkpointing context. Native load must validate version-1
`elastic_switch` metadata and full progress restoration before readiness.

The actual model config supplies native loss scaling, timers and gradient
finalization. Native `train_step` receives the current iteration, target groups
and communicator. Sample progress uses its ninth return value; attempted,
successful and skipped updates are separate counters. Native exit requests stop
the phase rather than continuing training.

The fixture data stream partitions committed global sample identities across
DP and MBS. Its closed-form token generation consumes no model RNG. This is not
an indexed-data pipeline. After reconstruction, unchanged ownership restores
cloned Python/NumPy/torch/CUDA/tracker RNG. Changed ownership uses the approved
SHA-256 `scheduled-native-rng-v1` native reseeding policy and advances activation
serial once. No iterator construction follows final RNG activation.

## Validation commands

In the existing NeMo 26.08 environment, from the repository root:

```bash
python -m torch.distributed.run --standalone --max-restarts=0 --nproc-per-node=1   -m pytest -q tests/unit_tests/resharding/test_disk_checkpoint_switch.py::test_driver_same_layout_1gpu
```

The root validation report records actual collected/executed test IDs and
results. Select matching size-specific IDs for two/four GPUs; do not count
uncollected, missing or skipped cases as passes. Native optimizer and process-
group regressions are separate gates. Tests may hold canonical CPU reference
state outside the measured path; these oracle runs are not memory measurements.

## Measurements and limits

Rank files and a rank-zero gathered summary are written under the work directory.
Each transition records source/target ordered memberships, snapshot path/bytes,
optimizer export flags, stage, native construction/load timings, ready latency,
and first-resumed-step time. CUDA allocated/reserved baseline, peak and final
values, device free/used observations, Linux process RSS/high-water RSS, node
meminfo and cgroup memory files are recorded where available. RSS is sampled at
**50 ms**; sampling is not a hard peak bound. Missing Linux/cgroup files are null.
Do not sum process RSS and call it node physical memory. Measurements include
serialization work; full tensor gathers are not used for telemetry.

Page-cache conditions are uncontrolled. No privileged cache eviction is used;
warm timings do not measure physical-disk performance. Neither native export
mode has a low-memory guarantee. No direct-transfer scratch cap or admission
reserve applies here. OOM is a failed measured case, never a reason to disable
state restoration.

This patch does not establish production indexed-data continuity, elapsed-time
scheduling, convergence/carbon acceptance, multi-node switching or supervisor
containment. Multi-node acceptance requires an actual shared-filesystem
ownership-changing run. Larger-model and first-step memory measurements remain
explicit acceptance gates. See the implementation report for missing telemetry
and runtime validation blockers; documentation is not evidence of passing tests.

## Native source provenance

The driver reuses current-fork `setup_model_and_optimizer`, synchronous
`save_checkpoint`/`load_checkpoint`, native tensor factories and distributed
optimizer fully-reshardable checkpointing. Bootstrap follows the current
profiler's args/config/runtime-service initialization. Derived TP/PP/DP/GTP
argument refresh follows the online updater without importing its policy.
The optional checkpoint context bridge and opt-in ordered native group teardown
leave ordinary checkpoint callers and default group teardown unchanged.

## Elapsed native indexed-data entrypoint

`scheduled_pretrain_gpt.py` calls native `pretrain` and `train`; it is not the
step fixture loop. The optional native controller yields only at a completed
native step boundary, lets the native train frame return, then uses the same
single-owner disk lifecycle. Native progress, optimizer/scheduler updates,
checkpoint/exit handling and final save remain native.

Additional CLI inputs:

```text
--time-schedule schedule.json
--consumed-token-target INTEGER
--switch-checkpoint-dir /shared/scratch
--scheduled-work-dir /shared/results
[--trace-start-timestamp 2026-01-01T00:00:00Z]
```

Provide ordinary GPT/indexed-data arguments with explicit `--global-batch-size`
and `--seq-length`; the token target fixes `train-iters` exactly. Conflicting
native workload inputs fail. Time entries require exactly `start_s,end_s,tp,dp,
pp,order,micro_batch_size`; contiguous finite intervals begin at zero and are
end-exclusive. All five native order axes are explicit. This mode rejects
mock data and requires `--dataloader-type single --num-workers 0 --eval-iters 0
--eval-interval 1000 --log-interval 1`, no user callbacks and the documented dense synchronous scope.
An explicit evaluation interval is required even with zero evaluation iterations:
the native dataset sample-budget calculation reads it.
Use a real compatible indexed `.bin/.idx` prefix and tokenizer. No custom loader
or synthetic batch provider is used by this entrypoint.

Rank zero selects from an origin captured before initialization. Every rank
verifies identical frozen schedule/objective and decision serials. Initial
selection occurs before model construction. After a native reconstruction,
final RNG activation includes native generation preparation, then elapsed time
is checked again before any step. Expired targets never receive forced training;
if a lazy Adam model expires before natural initialization, the switch fails
terminally rather than fabricating state. Use an explicitly recorded generous
startup interval for the first short experiment, not a shifted schedule.

Outputs distinguish never-selected expired intervals from selected intervals
that trained or had zero steps. Token completion wins over further switching;
after schedule end the final layout remains with a warning. Historical trace
mapping, if provided, is one-for-one UTC metadata only: no carbon integration
or coverage claim is made. Full recovery, full feature/evaluation coverage and
supervisor/energy/carbon acceptance remain separate gates. This entrypoint and
native handoff require their own runtime acceptance; fixture passes alone do
not establish end-to-end correctness.

### Verified two-GPU indexed-data launch

The real elapsed native run completed 4,096 steps / 2,097,152 tokens per rank
with two disk ownership changes and one MBS-only change. Maximum-rank disk ready
times were 6.215849719941616 s forward and 6.828907931223512 s reverse. These are
short-run observations, not a performance guarantee. The MBS-only change did not
save/load a switch checkpoint. The initial launch failed before training without
an explicit eval interval; the working retry below includes it.

Inside the existing NeMo 26.08 container allocation, from the mounted fork root:

```bash
env CUDA_DEVICE_MAX_CONNECTIONS=1 UV_PROJECT_ENVIRONMENT=/opt/venv UV_CACHE_DIR=/workspace/project/.uv-cache uv run --no-sync python -m torch.distributed.run --standalone --max-restarts=0 --nproc-per-node=2 scheduled_pretrain_gpt.py --time-schedule /workspace/project/native_checkpoint_spec/implementation/native_time_fixtures/tp_dp_mbs_schedule_retry1.json --consumed-token-target 2097152 --switch-checkpoint-dir /workspace/project/native_checkpoint_spec/implementation/native_time_retry1/checkpoints --scheduled-work-dir /workspace/project/native_checkpoint_spec/implementation/native_time_retry1/results --num-layers 4 --hidden-size 128 --num-attention-heads 4 --ffn-hidden-size 512 --seq-length 64 --max-position-embeddings 64 --global-batch-size 8 --lr 0.001 --min-lr 0.0001 --lr-decay-style linear --lr-decay-iters 4096 --tokenizer-type GPT2BPETokenizer --vocab-file /opt/data/tokenizers/megatron/gpt2-vocab.json --merge-file /opt/data/tokenizers/megatron/gpt2-merges.txt --data-path /workspace/project/native_checkpoint_spec/implementation/indexed_data/dclm_text_document --data-cache-path /workspace/project/native_checkpoint_spec/implementation/native_time_retry1/data_cache --split 100,0,0 --dataloader-type single --num-workers 0 --eval-iters 0 --log-interval 1 --bf16 --use-distributed-optimizer --transformer-impl local --attention-backend unfused --rerun-mode disabled --position-embedding-type learned_absolute --hidden-dropout 0 --attention-dropout 0 --no-gradient-accumulation-fusion --no-masked-softmax-fusion --no-bias-gelu-fusion --no-bias-dropout-fusion --ckpt-format torch_dist --dist-ckpt-optim-fully-reshardable --seed 1234 --eval-interval 1000
```

The schedule file uses elapsed ends 120/140/160/180 seconds; after 180 seconds
the final layout is retained until the token objective. Paths are the verified
site-specific mounts and must be adapted explicitly elsewhere. Full Slurm
command, source hashes, attempt records and limits are in
`native_checkpoint_spec/implementation/native_time_results.md` in the companion
scheduler repository. The exit-0 run retained native NCCL shutdown warnings;
no full containment, carbon/convergence or per-token identity-trace claim follows.

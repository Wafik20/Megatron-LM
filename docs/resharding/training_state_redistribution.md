# Incremental training-state redistribution

## Current scope: Phase A storage binding

The opt-in deferred path builds native dense BF16 DDP layout without parameter or gradient payload, binds final parameter buffers, and adopts FP32 distributed AdamW masters/moments. It does not yet implement rank-to-rank state migration or schedule replay. Normal eager construction is unchanged by default.

The initial fixture uses local-layer GPT with learned absolute positions, LayerNorm, vanilla attention and no dropout. Deferred DDP requires trainable plain meta BF16 parameters, one optimizer instance, CP=EP=1, no sequence parallelism, GTP, communication overlap, quantization, extra gradient buffers, registered NCCL user buffers or CPU offload. Unsupported combinations are rejected rather than sent through a fallback.

## Construction and activation order

1. Build native GPT inside `torch.device("meta")`, with `init_model_with_meta_device=True` and `perform_initialization=False`. Cast norm parameters to BF16 as the native low-precision wrapper does. The outer device context is necessary even though TP weights and biases honor the flag.
2. Create native `DistributedDataParallel(..., defer_allocation=True)` with explicit process groups. `buffers_by_key` exposes native buffer keys and their padded layout. Parameter/gradient payload and hooks remain absent.
3. Allocate each final contiguous BF16 CUDA parameter buffer and fill its payload. Call `bind_param_buffer(key, tensor)` to replace meta Parameters, registered aliases and native layout-map keys with final-buffer-backed Parameters. Do not call `to_empty` on the complete model.
4. After all parameter binding, call native `get_megatron_optimizer(..., pg_collection=..., use_gloo_process_groups=False, defer_state_allocation=True)`. Its normal return is a `ChainedOptimizer`; the supported fixture has one `DistributedOptimizer` child. Ownership derives from native offsets/counts without allocating gradients.
5. For every locally owned final Parameter, call the child's `bind_received_shard(param, master=..., exp_avg=..., exp_avg_sq=..., step=...)`. Payloads are one-dimensional contiguous FP32 CUDA tensors with the exact native owned length. The tensors become final state by identity, not by cloning. Moments may be absent only for genuinely lazy state. Torch AdamW uses a CPU scalar step; native TE/Apex group steps belong in control metadata.
6. Complete all payload writes and synchronize before activation. Call DDP `activate_deferred_buffers()` to allocate gradients and install native buckets/hooks, then child `activate_received_state(control)`. Control has native `state_dict()` common-state shape plus the migration-only boolean `state_initialized`. Missing coverage, inconsistent lazy state or overlapping mutable optimizer storage must fail before training.
7. Use destination groups throughout native optimizer, forward/backward and gradient finalization. For changed pipeline layouts, explicitly select the destination schedule and supply the matching P2P communicator. Same-layout tests do not establish changed-TP/PP correctness.

Caller synchronization is required before retirement. DDP retirement removes callbacks and makes the old wrapper inert; it must not itself free payload that a transfer still needs. Releasing actual backing allocations after their last consumer is Phase B work. A bucket view does not independently own its parent allocation.

## Tests

From the fork root in its supported CUDA environment, run tests through the distributed runner, for example:

```bash
python -m torch.distributed.run --standalone --max-restarts=0 --nproc-per-node=1   -m pytest tests/unit_tests/resharding/test_training_state_nccl.py
python -m torch.distributed.run --standalone --max-restarts=0 --nproc-per-node=2   -m pytest tests/unit_tests/resharding/test_training_state_nccl.py
```

Use `CUDA_DEVICE_MAX_CONNECTIONS=1` on the supported pre-Blackwell non-FSDP fixture. The unit-test harness expects its actual test data under `/opt/data`; use the native fixture setup, not a dummy directory. Record executed case counts: the current repository session hook treats no-tests-collected as a successful command status.

The Phase A integration cases cover genuinely lazy and warmed native TE FusedAdam state, pointer-preserving adoption, exact same-layout resumed loss/state, and CUDA allocated/peak bytes by construction stage. Source/reference buffers and payload clones are intentionally outside a production migration path. These tiny tests are **not** evidence of tight-memory NCCL redistribution or actual source-storage reclamation.

Phase B may begin only after Phase A tests pass. It must add direct NCCL model/optimizer transfer, last-consumer backing-storage retirement and measured memory feasibility for representative topology changes before full schedule-loop integration. No Phase C implementation is included here.

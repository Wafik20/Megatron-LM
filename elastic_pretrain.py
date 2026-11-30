#!/usr/bin/env python3
# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
# Modifications: Wafik Tawfik (wat29@pitt.edu) — elastic parallelism reconfiguration

"""
elastic_pretrain.py
-------------------
In-process elastic 3D parallelism reconfiguration for GPT training.

Single torchrun launch, switches (TP, PP) configurations between training phases
without restarting processes. Eliminates process spawn, import, CUDA init, and
JIT compilation overhead on every reconfiguration.

Usage:
    CUDA_DEVICE_MAX_CONNECTIONS=1 torchrun --nproc_per_node=4 elastic_pretrain.py \
        --elastic-schedule schedule.json \
        [standard megatron args: --num-layers, --hidden-size, etc.]

Schedule JSON format:
    [
        {"phase": 1, "start_step": 0,   "end_step": 100, "tp": 1, "pp": 1},
        {"phase": 2, "start_step": 100, "end_step": 200, "tp": 2, "pp": 2}
    ]

Reconfiguration sequence between phases:
    save checkpoint -> free GPU memory -> destroy NCCL groups ->
    reinitialize parallel state -> RECONFIGURE microbatch calculator ->
    rebuild model/optimizer -> load+reshard checkpoint
"""

import argparse
import copy
import gc
import hashlib
import json
import os
import random
import resource
import socket
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.distributed as dist

from gpt_builders import gpt_builder
from model_provider import model_provider

# ═══════════════════════════════════════════════════════════════
# Schedule
# ═══════════════════════════════════════════════════════════════

def load_and_validate_schedule(path, n_gpus, num_layers, num_attention_heads):
    with open(path) as stream:
        raw = json.load(stream)
    if not raw or raw[0]["start_step"] != 0:
        raise ValueError("Schedule must start at step zero")
    phases = []
    for i, entry in enumerate(raw):
        phase = dict(entry)
        tp, pp = phase["tp"], phase["pp"]
        if (not isinstance(tp, int) or not isinstance(pp, int) or min(tp, pp) < 1
                or n_gpus % (tp * pp) or num_layers % pp or num_attention_heads % tp):
            raise ValueError(f"Invalid phase topology: {phase}")
        if phase["end_step"] < phase["start_step"]:
            raise ValueError("Phase ends before it starts")
        if i and phase["start_step"] != phases[-1]["end_step"]:
            raise ValueError("Non-contiguous phase schedule")
        phase.update(phase=phase.get("phase", i + 1), dp=n_gpus // (tp * pp))
        phases.append(phase)
    return phases


# ═══════════════════════════════════════════════════════════════
# Microbatch calculator reset
# ═══════════════════════════════════════════════════════════════

def schedule_needs_reshard(path):
    """
    Return True if any phase boundary in the schedule changes (TP, PP).

    Used to decide whether to request a fully-reshardable optimizer checkpoint.
    Reshardable saves require an allgather of the full optimizer state onto
    each rank, which can OOM on tight-memory configs (e.g. LLaMA-3B on DP=4
    with only 46 GB/GPU — the 10+ GB allgather temp buffer on top of training
    state exceeds the ceiling). We only pay that cost when an actual reshard
    is coming.

    Note: this runs BEFORE initialize_megatron, so we parse the raw JSON
    without any of the validation in load_and_validate_schedule.
    """
    with open(path) as f:
        raw = json.load(f)
    for i in range(1, len(raw)):
        if raw[i].get('tp') != raw[i-1].get('tp') \
                or raw[i].get('pp') != raw[i-1].get('pp'):
            return True
    return False


def default_node_local_ckpt_dir():
    """Pick a node-local directory for temporary elastic checkpoints."""
    scratch_base = (
        os.environ.get('SLURM_TMPDIR')
        or os.environ.get('TMPDIR')
        or os.environ.get('TMP')
        or os.environ.get('TEMP')
        or '/tmp'
    )
    job_id = os.environ.get('SLURM_JOB_ID') or os.environ.get('SLURM_JOBID')
    suffix = f"elastic_training_{job_id}" if job_id else "elastic_training"
    return os.path.join(scratch_base, suffix, 'elastic_ckpt')


def destroy_model_parallel_with_nccl_cleanup():
    """
    Enhanced destroy_model_parallel that actually destroys NCCL process groups.

    Stock Megatron only destroys Gloo groups and nulls NCCL group references,
    leaking NCCL communicators. We collect group objects before stock destroy
    nulls them, then explicitly destroy each one.
    """
    from megatron.core import parallel_state as mpu

    nccl_group_names = [
        '_MODEL_PARALLEL_GROUP',
        '_TENSOR_MODEL_PARALLEL_GROUP',
        '_PIPELINE_MODEL_PARALLEL_GROUP',
        '_DATA_PARALLEL_GROUP',
        '_DATA_PARALLEL_GROUP_WITH_CP',
        '_DATA_PARALLEL_GROUP_WITH_CP_AG',
        '_CONTEXT_PARALLEL_GROUP',
        '_EMBEDDING_GROUP',
        '_POSITION_EMBEDDING_GROUP',
        '_TENSOR_AND_DATA_PARALLEL_GROUP',
        '_TENSOR_AND_DATA_PARALLEL_GROUP_WITH_CP',
        '_TENSOR_AND_CONTEXT_PARALLEL_GROUP',
        '_EXPERT_MODEL_PARALLEL_GROUP',
        '_EXPERT_TENSOR_PARALLEL_GROUP',
        '_EXPERT_TENSOR_AND_MODEL_PARALLEL_GROUP',
        '_EXPERT_TENSOR_MODEL_PIPELINE_PARALLEL_GROUP',
        '_EXPERT_DATA_PARALLEL_GROUP',
        '_INTRA_PARTIAL_EXPERT_DATA_PARALLEL_GROUP',
        '_INTER_PARTIAL_EXPERT_DATA_PARALLEL_GROUP',
        '_INTRA_DISTRIBUTED_OPTIMIZER_INSTANCE_GROUP',
    ]

    groups_to_destroy = set()
    for name in nccl_group_names:
        group = getattr(mpu, name, None)
        if group is not None:
            groups_to_destroy.add(group)

    pg_list = getattr(mpu, '_global_process_group_list', None)
    if pg_list:
        for g in pg_list:
            if g is not None:
                groups_to_destroy.add(g)

    mpu.destroy_model_parallel()

    world_pg = dist.GroupMember.WORLD
    pg_map = dist.distributed_c10d._world.pg_map

    destroyed = 0
    for group in groups_to_destroy:
        if group == world_pg:
            continue
        if pg_map.get(group, None) is None:
            continue
        try:
            dist.destroy_process_group(group)
            destroyed += 1
        except Exception as e:
            if dist.get_rank() == 0:
                print(f"  [cleanup] Warning: failed to destroy group: {e}")

    if dist.get_rank() == 0:
        print(f"  [cleanup] Destroyed {destroyed} NCCL process groups")


def free_model_memory(model, optimizer, opt_param_scheduler):
    del model
    del optimizer
    del opt_param_scheduler

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    if dist.get_rank() == 0:
        alloc = torch.cuda.memory_allocated() / 1e9
        reserved = torch.cuda.memory_reserved() / 1e9
        print(f"  [memory] After cleanup: allocated={alloc:.2f}GB, reserved={reserved:.2f}GB")


def reconfigure_microbatches_for_phase(args, rank):
    """
    Refresh Megatron's num_microbatches_calculator singleton for the new phase.

    CRITICAL: without this call, phase 2 keeps phase 1's num_microbatches value
    because the calculator is a process-wide singleton initialized at first
    Megatron startup. When switching from e.g. DP=4,PP=1 (num_mb=2) to
    DP=1,PP=4 (num_mb=8), the stale value of 2 causes the pipeline to run with
    only 2 microbatches flowing through 4 stages — leaving GPUs idle in the
    pipeline bubble and producing silently-faster-but-less-work iterations.

    reconfigure_num_microbatches_calculator is the same helper Megatron uses
    internally for rampup schedules; it rebuilds the singleton in-place
    without disturbing the rest of the framework.
    """
    from megatron.core import num_microbatches_calculator as mbc
    from megatron.core import parallel_state as mpu

    dp_world = mpu.get_data_parallel_world_size()
    mbc.reconfigure_num_microbatches_calculator(
        rank=rank,
        step_batch_size_schedule=args.step_batch_size_schedule,
        seq_length=args.seq_length,
        global_batch_size=args.global_batch_size,
        micro_batch_size=args.micro_batch_size,
        data_parallel_size=dp_world,
    )

    if rank == 0:
        print(f"  [reconfig] microbatch calculator -> "
              f"num_microbatches = {mbc.get_num_microbatches()} "
              f"(global={args.global_batch_size}, micro={args.micro_batch_size}, "
              f"dp={dp_world})",
              flush=True)


# ═══════════════════════════════════════════════════════════════
# Mock Data + Forward Step (matching pretrain_gpt.py signatures)
# ═══════════════════════════════════════════════════════════════

def deterministic_sample_ids(consumed, dp_rank, dp_size, mbs, microbatch):
    """Native single-sampler order, independent of the target DP/MBS split."""
    start = consumed + microbatch * dp_size * mbs + dp_rank * mbs
    return list(range(start, start + mbs))


def fixture_data_iterator():
    from megatron.core import parallel_state as mpu
    from megatron.training import get_args
    args = get_args()
    consumed, microbatch = None, 0
    while True:
        if consumed != args.consumed_train_samples:
            consumed, microbatch = args.consumed_train_samples, 0
        yield deterministic_sample_ids(consumed, mpu.get_data_parallel_rank(),
                                       mpu.get_data_parallel_world_size(),
                                       args.micro_batch_size, microbatch)
        microbatch += 1


def fixture_get_batch(data_iterator, vp_stage: Optional[int] = None):
    from megatron.training import get_args
    args = get_args()
    ids = next(data_iterator)
    # Closed-form fixture data consumes no model RNG and is keyed by sample identity.
    samples = torch.tensor(ids, device=torch.cuda.current_device(), dtype=torch.long)[:, None]
    positions = torch.arange(args.seq_length + 1, device=samples.device)[None, :]
    data = (samples * 104729 + positions * 15485863 +
            int(args.seed)) % args.padded_vocab_size
    tokens, labels = data[:, :-1].contiguous(), data[:, 1:].contiguous()
    return (tokens, labels, torch.ones_like(tokens, dtype=torch.float), None,
            positions[:, :-1].expand_as(tokens).contiguous(), None)


def get_batch(data_iterator, vp_stage: Optional[int] = None):
    """Generate a mock training batch."""
    from megatron.training import get_args
    args = get_args()

    device = torch.cuda.current_device()
    seq_len = args.seq_length
    mbs = args.micro_batch_size
    vocab = args.padded_vocab_size

    tokens = torch.randint(0, vocab, (mbs, seq_len), dtype=torch.long, device=device)
    labels = torch.randint(0, vocab, (mbs, seq_len), dtype=torch.long, device=device)
    loss_mask = torch.ones(mbs, seq_len, dtype=torch.float, device=device)
    attention_mask = None
    position_ids = torch.arange(seq_len, dtype=torch.long, device=device) \
                        .unsqueeze(0).expand(mbs, -1).contiguous()
    packed_seq_params = None

    return tokens, labels, loss_mask, attention_mask, position_ids, packed_seq_params


def infinite_data_iterator():
    while True:
        yield None


def fixture_forward_step(data_iterator, model, return_schedule_plan: bool = False):
    """Forward step matching pretrain_gpt.py signature."""
    from megatron.core.utils import get_attr_wrapped_model
    from megatron.training import get_timers
    timers = get_timers()

    timers('batch-generator', log_level=2).start()
    vp_stage = get_attr_wrapped_model(model, "vp_stage")
    tokens, labels, loss_mask, attention_mask, position_ids, packed_seq_params = fixture_get_batch(
        data_iterator, vp_stage
    )
    timers('batch-generator').stop()

    output_tensor = model(
        tokens, position_ids, attention_mask, labels=labels,
        loss_mask=loss_mask, packed_seq_params=packed_seq_params
    )

    return output_tensor, partial(loss_func, loss_mask, model=model)


def loss_func(loss_mask: torch.Tensor, output_tensor: torch.Tensor, model=None):
    """Loss function matching pretrain_gpt.py: returns (loss, num_tokens, report)."""
    losses = output_tensor.view(-1).float()
    loss_mask = loss_mask.view(-1).float()
    loss = torch.sum(losses * loss_mask)

    num_tokens = loss_mask.sum().clone().detach().to(torch.int)
    report = {'lm loss': torch.cat([loss.clone().detach().view(1), num_tokens.view(1)])}

    return loss, num_tokens, report


def forward_step(data_iterator, model, return_schedule_plan: bool = False):
    """Forward step matching pretrain_gpt.py signature."""
    from megatron.core.utils import get_attr_wrapped_model
    from megatron.training import get_timers
    timers = get_timers()

    timers('batch-generator', log_level=2).start()
    vp_stage = get_attr_wrapped_model(model, "vp_stage")
    tokens, labels, loss_mask, attention_mask, position_ids, packed_seq_params = get_batch(
        data_iterator, vp_stage
    )
    timers('batch-generator').stop()

    output_tensor = model(
        tokens, position_ids, attention_mask, labels=labels,
        loss_mask=loss_mask, packed_seq_params=packed_seq_params
    )

    return output_tensor, partial(loss_func, loss_mask, model=model)


# ═══════════════════════════════════════════════════════════════
# Loss gathering across pipeline stages
# ═══════════════════════════════════════════════════════════════

def get_loss_for_logging(loss_dict):
    """
    Extract scalar loss value, broadcasting from the last PP stage to all ranks.

    train_step returns the loss on the last pipeline-parallel rank only; other
    PP ranks receive an empty loss_dict. In a PP=1 config every rank is the last
    stage so this is a no-op, but with PP>1 rank 0 would print 0.0 without this
    broadcast. We broadcast within the pipeline group so every rank in the
    pipeline (and transitively global rank 0, which is PP-rank-0 of its pipeline)
    sees the correct value.
    """
    from megatron.core import parallel_state as mpu

    lm_loss_tensor = loss_dict.get('lm loss', None)
    device = torch.cuda.current_device()

    if lm_loss_tensor is not None and torch.is_tensor(lm_loss_tensor):
        local_loss = lm_loss_tensor.detach().float().view(1)
    else:
        local_loss = torch.zeros(1, device=device, dtype=torch.float32)

    if mpu.get_pipeline_model_parallel_world_size() > 1:
        torch.distributed.broadcast(
            local_loss,
            src=mpu.get_pipeline_model_parallel_last_rank(),
            group=mpu.get_pipeline_model_parallel_group(),
        )

    return local_loss.item()


# ═══════════════════════════════════════════════════════════════
# Parallel-state verification diagnostic
# ═══════════════════════════════════════════════════════════════

def verify_parallel_state(model, expected_tp, expected_pp, expected_dp, rank):
    """
    Print what Megatron ACTUALLY built vs what the schedule asked for.
    """
    from megatron.core import num_microbatches_calculator as mbc
    from megatron.core import parallel_state as mpu

    actual_tp = mpu.get_tensor_model_parallel_world_size()
    actual_pp = mpu.get_pipeline_model_parallel_world_size()
    actual_dp = mpu.get_data_parallel_world_size()
    actual_num_mb = mbc.get_num_microbatches()

    def count_decoder_layers(m):
        inner = m
        for attr in ('module', 'module'):
            if hasattr(inner, attr):
                inner = getattr(inner, attr)
            else:
                break
        layers = getattr(getattr(inner, 'decoder', None), 'layers', None)
        if layers is None:
            return -1
        try:
            return len(layers)
        except TypeError:
            return sum(1 for _ in layers)

    models = model if isinstance(model, list) else [model]
    layers_per_chunk = [count_decoder_layers(m) for m in models]
    total_local_layers = sum(l for l in layers_per_chunk if l >= 0)

    total_params = 0
    for m in models:
        total_params += sum(p.numel() for p in m.parameters() if p.requires_grad)

    my_info = torch.tensor(
        [rank, actual_tp, actual_pp, actual_dp, total_local_layers, total_params // 1_000_000],
        device=torch.cuda.current_device(), dtype=torch.long,
    )
    world_size = dist.get_world_size()
    gathered = [torch.zeros_like(my_info) for _ in range(world_size)]
    dist.all_gather(gathered, my_info)

    if rank == 0:
        ok_tp = (actual_tp == expected_tp)
        ok_pp = (actual_pp == expected_pp)
        ok_dp = (actual_dp == expected_dp)
        tag_tp = "✓" if ok_tp else "✗"
        tag_pp = "✓" if ok_pp else "✗"
        tag_dp = "✓" if ok_dp else "✗"

        print(f"  [verify] Parallel sizes  "
              f"TP: {actual_tp}{tag_tp}(want {expected_tp})  "
              f"PP: {actual_pp}{tag_pp}(want {expected_pp})  "
              f"DP: {actual_dp}{tag_dp}(want {expected_dp})  "
              f"|  num_microbatches = {actual_num_mb}",
              flush=True)

        print(f"  [verify] Per-rank layer & param counts:")
        for g in gathered:
            r, tp_, pp_, dp_, nlayers, nparams_m = [x.item() for x in g]
            print(f"  [verify]   rank {r}: {nlayers:>3} decoder layers, "
                  f"~{nparams_m}M params", flush=True)

        from megatron.training import get_args
        args = get_args()
        expected_per_rank = args.num_layers // actual_pp
        any_rank_full = any(g[4].item() == args.num_layers for g in gathered) \
                        and actual_pp > 1
        if any_rank_full:
            print(f"  [verify] ⚠ WARNING: PP={actual_pp} but some rank holds all "
                  f"{args.num_layers} layers. Reshard may not have applied!",
                  flush=True)

        expected_num_mb = args.global_batch_size // (args.micro_batch_size * actual_dp)
        if actual_num_mb != expected_num_mb:
            print(f"  [verify] ⚠ WARNING: num_microbatches = {actual_num_mb} "
                  f"but expected {expected_num_mb} for "
                  f"global={args.global_batch_size} / "
                  f"(micro={args.micro_batch_size} × dp={actual_dp}). "
                  f"Microbatch calculator may be stale!",
                  flush=True)


# ═══════════════════════════════════════════════════════════════
# Args Helpers
# ═══════════════════════════════════════════════════════════════

def update_args_for_phase(args, phase, ckpt_dir, is_first_phase=False):
    from megatron.core.model_parallel_config import resolve_tensor_parallel_weight_shards
    from megatron.core.tensor_parallel.gtp_parallel_layout import (
        resolve_tensor_parallel_sequence_shards,
    )

    tp, pp = phase['tp'], phase['pp']
    args.tensor_model_parallel_size, args.pipeline_model_parallel_size = tp, pp
    args.tensor_parallel_num_weight_shards, args.gtp_weight_remat_size = (
        resolve_tensor_parallel_weight_shards(tp, None, 1))
    args.tensor_parallel_num_sequence_shards, args.gtp_remat_num_sequence_shards = (
        resolve_tensor_parallel_sequence_shards(tp, None, 1, args.sequence_parallel))
    args.expert_tensor_parallel_size = tp
    args.expert_tensor_parallel_num_weight_shards, args.expert_gtp_weight_remat_size = (
        resolve_tensor_parallel_weight_shards(tp, None, 1))
    args.transformer_pipeline_model_parallel_size = pp
    args.data_parallel_size = args.world_size // (tp * pp)
    args.batch_parallel_size = args.data_parallel_size
    args.micro_batch_size = phase.get('micro_batch_size', args.micro_batch_size)
    args.use_tp_pp_dp_mapping = phase['order'] == 'tp-cp-ep-pp-dp'
    args.load = None if is_first_phase else ckpt_dir
    # Refresh adapters, not the one-shot services or mutable train state.
    from megatron.training.argument_utils import pretrain_cfg_container_from_args
    from megatron.training.global_vars import get_run_config, is_run_config_initialized
    if is_run_config_initialized():
        fresh = pretrain_cfg_container_from_args(args)
        current = get_run_config()
        for name in ('train', 'dist', 'ddp', 'optimizer', 'checkpoint'):
            if hasattr(current, name):
                setattr(current, name, getattr(fresh, name))


def validate_scope(args):
    """Fail closed for the dense local-layer BF16 validation fixture."""
    forbidden = ('no_save_optim', 'no_load_optim', 'no_save_rng', 'no_load_rng',
                 'finetune', 'async_save', 'override_opt_param_scheduler',
                 'use_checkpoint_args', 'use_tp_pp_dp_mapping_from_checkpoint',
                 'overlap_grad_reduce', 'overlap_param_gather', 'tp_comm_overlap',
                 'use_precision_aware_optimizer', 'optimizer_cpu_offload',
                 'use_torch_fsdp2', 'use_megatron_fsdp', 'fp16', 'fp8', 'fp4',
                 'enable_cuda_graph', 'external_cuda_graph', 'moe_use_upcycling',
                 'skip_train', 'use_legacy_models', 'use_dist_ckpt_deprecated')
    bad = [name for name in forbidden if getattr(args, name, False)]
    for name in ('context_parallel_size', 'expert_model_parallel_size',
                 'gtp_weight_remat_size', 'gtp_remat_num_sequence_shards',
                 'expert_gtp_weight_remat_size', 'num_distributed_optimizer_instances'):
        if getattr(args, name, 1) != 1:
            bad.append(name)
    for name in ('num_experts', 'virtual_pipeline_model_parallel_size',
                 'step_batch_size_schedule', 'rampup_batch_size', 'pretrained_checkpoint',
                 'recompute_granularity', 'cuda_graph_impl', 'ckpt_convert_format'):
        value = getattr(args, name, None)
        if value not in (None, False, 'none'):
            bad.append(name)
    if not args.bf16 or not args.use_distributed_optimizer or args.optimizer != 'adam':
        bad.append('requires BF16 distributed AdamW')
    if args.ckpt_format != 'torch_dist' or args.transformer_impl != 'local':
        bad.append('requires torch_dist and local transformer implementation')
    if str(getattr(args, 'rerun_mode', 'disabled')).lower() not in ('disabled', 'rerunmode.disabled'):
        bad.append('rerun_mode')
    if bad:
        raise ValueError('Unsupported disk-switch validation controls: ' + ', '.join(bad))


def normalize_phase(args, phase):
    target = dict(phase)
    target.setdefault('order', 'tp-cp-ep-pp-dp' if args.use_tp_pp_dp_mapping else 'tp-cp-ep-dp-pp')
    target.setdefault('micro_batch_size', args.micro_batch_size)
    tp, pp, mbs = target['tp'], target['pp'], target['micro_batch_size']
    if min(tp, pp, mbs) < 1 or args.world_size % (tp * pp):
        raise ValueError('Invalid target topology/batch')
    target['dp'] = args.world_size // (tp * pp)
    if (args.num_layers % pp or args.num_attention_heads % tp
            or args.global_batch_size % (mbs * target['dp'])):
        raise ValueError('Target must divide fixed model and global batch')
    if getattr(args, 'group_query_attention', False) and args.num_query_groups % tp:
        raise ValueError('Target TP must divide query groups')
    if sorted(target['order'].split('-')) != ['cp', 'dp', 'ep', 'pp', 'tp']:
        raise ValueError('Order must be a native TP/CP/EP/DP/PP permutation')
    return target


def collective_check(error):
    errors = [None] * dist.get_world_size()
    dist.all_gather_object(errors, error)
    if any(errors):
        raise RuntimeError('; '.join(f'rank {i}: {e}' for i, e in enumerate(errors) if e))


def agree_target(target):
    targets = [None] * dist.get_world_size()
    dist.all_gather_object(targets, target)
    if any(item != target for item in targets):
        raise ValueError('Ranks disagree on target phase')


def validate_optimizer_state(optimizer):
    """Require learned ordinary FP32 Adam state for every owned native shard."""
    error = None
    try:
        optimizers = getattr(optimizer, 'chained_optimizers', [optimizer])
        for wrapper in optimizers:
            if wrapper.is_stub_optimizer:
                continue
            inner = wrapper.optimizer
            for group in inner.param_groups:
                for param in group['params']:
                    if not param.numel():
                        continue
                    state = inner.state.get(param, {})
                    for key in ('exp_avg', 'exp_avg_sq'):
                        value = state.get(key)
                        if value is None or value.shape != param.shape or value.dtype != torch.float32:
                            raise ValueError('unsupported-state: lazy/partial Adam moments on owned shard')
                    step = state.get('step', group.get('step'))
                    if torch.is_tensor(step):
                        step = step.item()
                    if step is None or step < 1 or int(step) != step:
                        raise ValueError('unsupported-state: missing/invalid native Adam step')
                    if param.dtype != torch.float32:
                        raise ValueError('unsupported-state: master must be FP32')
    except Exception as exc:
        error = str(exc)
    collective_check(error)


@dataclass
class Runtime:
    model: object
    optimizer: object
    scheduler: object
    config: object
    forward_backward_func: object
    pg_collection: object
    p2p_communicator: object
    data_iterator: object


def build_runtime(args, checkpointing_context=None):
    from megatron.core.distributed import finalize_model_grads
    from megatron.core.enums import ModelType
    from megatron.core.pipeline_parallel import get_forward_backward_func
    from megatron.core.pipeline_parallel.p2p_communication import P2PCommunicator
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.rerun_state_machine import RerunDataIterator
    from megatron.core.utils import get_model_config
    from megatron.training import get_timers
    from megatron.training.training import setup_model_and_optimizer

    groups = ProcessGroupCollection.use_mpu_process_groups()
    model, optimizer, scheduler = setup_model_and_optimizer(
        model_type=ModelType.encoder_or_decoder,
        model_provider_func=partial(model_provider, gpt_builder),
        checkpointing_context=checkpointing_context, pg_collection=groups)
    sync_train_state(args)
    config = get_model_config(model[0])
    config.grad_scale_func = optimizer.scale_loss
    config.timers = get_timers()
    if config.finalize_model_grads_func is None:
        config.finalize_model_grads_func = finalize_model_grads
    return Runtime(model, optimizer, scheduler, config, get_forward_backward_func(),
                   groups, P2PCommunicator(groups.pp, config),
                   RerunDataIterator(iter(fixture_data_iterator())))


def release_runtime(runtime):
    """Mutate the single owner; the phase runner must have returned already."""
    if runtime.config is not None:
        for field in ('grad_scale_func', 'finalize_model_grads_func', 'no_sync_func',
                      'grad_sync_func', 'param_sync_func', 'timers'):
            setattr(runtime.config, field, None)
    for name in runtime.__dataclass_fields__:
        setattr(runtime, name, None)
    from megatron.core import parallel_state as mpu
    mpu.destroy_global_memory_buffer()
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


def observed_layout(phase):
    from megatron.core import parallel_state as mpu
    local = {name: dist.get_process_group_ranks(group) for name, group in (
        ('tp', mpu.get_tensor_model_parallel_group()),
        ('pp', mpu.get_pipeline_model_parallel_group()),
        ('dp', mpu.get_data_parallel_group()))}
    membership = [None] * dist.get_world_size()
    dist.all_gather_object(membership, local)
    for item in membership:
        for name in ('tp', 'pp', 'dp'):
            if len(item[name]) != phase[name]:
                raise RuntimeError('Observed target group size mismatch')
    # Validate rank ordering, not just group cardinality.
    generator = mpu.RankGenerator(tp=phase['tp'], ep=1, dp=phase['dp'],
                                 pp=phase['pp'], cp=1, order=phase['order'])
    for name in ('tp', 'pp', 'dp'):
        expected = generator.get_ranks(name)
        for rank, item in enumerate(membership):
            if item[name] != next(group for group in expected if rank in group):
                raise RuntimeError('Observed target ordered membership mismatch')
    return {key: phase[key] for key in ('tp', 'pp', 'dp', 'order')} | {'memberships': membership}


def make_boundary_record(args, source_layout, switch_serial, counters, rng_activation_serial):
    return copy.deepcopy(dict(
        schema_version=1, switch_serial=switch_serial, iteration=args.iteration,
        consumed_train_samples=args.consumed_train_samples,
        consumed_valid_samples=args.consumed_valid_samples, **counters,
        seed=args.seed, data_seed=args.seed, rng_activation_serial=rng_activation_serial,
        source_layout=source_layout, global_batch_size=args.global_batch_size,
        seq_length=args.seq_length))


def capture_rng():
    from megatron.core.tensor_parallel.random import get_cuda_rng_tracker
    return copy.deepcopy((random.getstate(), np.random.get_state(), torch.get_rng_state(),
                          torch.cuda.get_rng_state(), get_cuda_rng_tracker().get_states()))


def activate_rng(args, captured, changed, serial, memberships):
    from megatron.core.tensor_parallel.random import get_cuda_rng_tracker
    from megatron.training.initialize import _set_random_seed
    if not changed:
        py, numpy, cpu, cuda, tracker = captured
        random.setstate(py)
        np.random.set_state(numpy)
        torch.set_rng_state(cpu)
        torch.cuda.set_rng_state(cuda)
        get_cuda_rng_tracker().set_states(tracker)
        return
    encoded = json.dumps(['scheduled-native-rng-v1', args.seed, args.consumed_train_samples,
                          serial, memberships], separators=(',', ':')).encode('utf-8')
    headroom = 100 * (args.world_size - 1) + 10 * (args.world_size - 1) + 2718 + args.world_size - 1
    if headroom >= 2**32 - 1:
        raise ValueError('World size exceeds RNG seed range')
    seed = 1 + int.from_bytes(hashlib.sha256(encoded).digest(), 'big') % (2**32 - 1 - headroom)
    _set_random_seed(seed, data_parallel_random_init=args.data_parallel_random_init)


def create_attempt_directory(root):
    path = [str(Path(root).resolve() / ('attempt_' + uuid.uuid4().hex)) if dist.get_rank() == 0 else None]
    dist.broadcast_object_list(path, src=0)
    directory = Path(path[0])
    error = None
    try:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f'visibility_rank_{dist.get_rank()}').write_text(str(dist.get_rank()))
    except OSError as exc:
        error = str(exc)
    collective_check(error)
    dist.barrier()
    try:
        for rank in range(dist.get_world_size()):
            if (directory / f'visibility_rank_{rank}').read_text() != str(rank):
                raise ValueError('Shared checkpoint sentinel mismatch')
    except (OSError, ValueError) as exc:
        error = str(exc)
    collective_check(error)
    return str(directory)


def memory_sample():
    def read(path):
        try:
            return Path(path).read_text().strip()
        except OSError:
            return None
    status = read('/proc/self/status') or ''
    rss = next((int(line.split()[1]) * 1024 for line in status.splitlines()
                if line.startswith('VmRSS:')), None)
    free, total = torch.cuda.mem_get_info()
    return dict(cuda_allocated=torch.cuda.memory_allocated(), cuda_reserved=torch.cuda.memory_reserved(),
                device_free=free, device_used=total-free, host_rss=rss,
                host_high_water_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                node_meminfo=read('/proc/meminfo'),
                cgroup={name: read('/sys/fs/cgroup/' + name) for name in
                        ('memory.current', 'memory.peak', 'memory.max', 'memory.stat')})


class SwitchMeasurement:
    """50 ms RSS samples are observations, not a physical-node peak bound."""
    def __init__(self):
        self.stop = threading.Event()
        self.samples = []
        self.thread = threading.Thread(target=self._sample, daemon=True)
        self.thread.start()

    def _sample(self):
        while not self.stop.is_set():
            try:
                status = Path('/proc/self/status').read_text()
                rss = next(int(line.split()[1]) * 1024 for line in status.splitlines()
                           if line.startswith('VmRSS:'))
                self.samples.append([time.perf_counter(), rss])
            except (OSError, StopIteration):
                pass
            self.stop.wait(0.05)

    def finish(self):
        self.stop.set()
        self.thread.join()
        return self.samples


def switch_runtime(runtime, args, source, target, attempt_dir, switch_serial, counters,
                   rng_activation_serial):
    """Select no-op/MBS-only or the native ownership-changing roundtrip."""
    validate_scope(args)
    target = normalize_phase(args, target)
    agree_target(target)
    changed = any(source[key] != target[key] for key in ('tp', 'pp', 'order'))
    if not changed:
        if source['micro_batch_size'] != target['micro_batch_size']:
            args.micro_batch_size = target['micro_batch_size']
            update_args_for_phase(args, target, args.load)
            reconfigure_microbatches_for_phase(args, dist.get_rank())
            from megatron.core.rerun_state_machine import RerunDataIterator
            runtime.data_iterator = RerunDataIterator(iter(fixture_data_iterator()))
        return runtime, rng_activation_serial, {'kind': 'mbs-only' if source['micro_batch_size'] != target['micro_batch_size'] else 'noop'}
    return checkpoint_roundtrip(runtime, args, source, target, attempt_dir, switch_serial,
                                counters, rng_activation_serial)


def checkpoint_roundtrip(runtime, args, source, target, attempt_dir, switch_serial, counters,
                         rng_activation_serial, *, runtime_builder=None,
                         rng_activation_callback=None):
    """Native full-state roundtrip, also valid for unchanged ownership.

    Terminal on failure. Call only after the phase runner's frame has returned.
    """
    from megatron.core import parallel_state as mpu
    from megatron.training.checkpointing import get_checkpoint_tracker_filename, save_checkpoint

    validate_scope(args)
    target = normalize_phase(args, target)
    agree_target(target)
    changed = any(source[key] != target[key] for key in ('tp', 'pp', 'order'))
    dist.barrier()
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    metrics = dict(stage='quiesce', checkpoint_path=str(Path(attempt_dir) / f'switch_{switch_serial}'),
                   baseline=memory_sample(), source=observed_layout(source), target=target,
                   timings={}, sample_interval_seconds=0.05,
                   cache_conditions='uncontrolled; no page-cache eviction',
                   optimizer_fully_reshardable=True,
                   memory_efficient_export=args.distrib_optim_fully_reshardable_mem_efficient)
    monitor = SwitchMeasurement()
    # Kept through first resumed step by the driver, never a payload owner.
    metrics['_monitor'] = monitor
    checkpoint = metrics['checkpoint_path']
    saved_save = args.save
    try:
        torch.cuda.synchronize()
        dist.barrier()
        validate_optimizer_state(runtime.optimizer)
        captured = capture_rng()
        record = make_boundary_record(args, metrics['source'], switch_serial, counters, rng_activation_serial)
        metrics['timings']['quiesce_seconds'] = time.perf_counter() - start
        metrics['stage'] = 'save'
        tick = time.perf_counter()
        error = None
        if dist.get_rank() == 0:
            try:
                Path(checkpoint).mkdir(parents=True, exist_ok=False)
            except OSError as exc:
                error = str(exc)
        collective_check(error)
        args.save = checkpoint
        args.dist_ckpt_optim_fully_reshardable = True
        try:
            save_checkpoint(args.iteration, runtime.model, runtime.optimizer, runtime.scheduler,
                            args.num_floating_point_operations_so_far,
                            checkpointing_context={'elastic_switch_save': copy.deepcopy(record)})
        except Exception as exc:
            error = str(exc)
        collective_check(error)
        dist.barrier()
        if not Path(get_checkpoint_tracker_filename(checkpoint)).is_file():
            error = 'Synchronous save returned without native checkpoint tracker'
        collective_check(error)
        metrics['timings']['save_seconds'] = time.perf_counter() - tick
        metrics['stage'] = 'release'
        tick = time.perf_counter()
        release_runtime(runtime)
        mpu.destroy_model_parallel(destroy_process_groups=True)
        metrics['timings']['release_seconds'] = time.perf_counter() - tick
        metrics['stage'] = 'group_rebuild'
        tick = time.perf_counter()
        update_args_for_phase(args, target, checkpoint)
        mpu.initialize_model_parallel(tensor_model_parallel_size=target['tp'],
                                      pipeline_model_parallel_size=target['pp'],
                                      order=target['order'],
                                      distributed_timeout_minutes=args.distributed_timeout_minutes,
                                      create_gloo_process_groups=args.use_gloo_process_groups)
        reconfigure_microbatches_for_phase(args, dist.get_rank())
        metrics['target'] = observed_layout(target)
        metrics['timings']['group_rebuild_seconds'] = time.perf_counter() - tick
        metrics['stage'] = 'construction_load'
        context = {'elastic_switch_expected': copy.deepcopy(record), 'elastic_switch_validated': False,
                   'elastic_switch_timings': {}}
        builder = build_runtime if runtime_builder is None else runtime_builder
        runtime = builder(args, context)
        metrics['timings'].update(context['elastic_switch_timings'])
        metrics['stage'] = 'validation'
        tick = time.perf_counter()
        collective_check(None if context['elastic_switch_validated'] else 'Native full restore not validated')
        validate_optimizer_state(runtime.optimizer)
        metrics['state_checks'] = 'native metadata/progress and initialized owned Adam state passed'
        del context
        rng_activation_serial += int(changed)
        dist.barrier()
        if rng_activation_callback is None:
            activate_rng(args, captured, changed, rng_activation_serial, metrics['target']['memberships'])
            metrics['timings']['ready_seconds'] = time.perf_counter() - start
            metrics['ready'] = memory_sample()
            metrics['stage'] = 'ready'
        else:
            rng_activation_callback(captured, changed, rng_activation_serial,
                                    metrics['target']['memberships'])
            metrics['_transition_start'] = start
            metrics['timings']['reconstructed_seconds'] = time.perf_counter() - start
            metrics['stage'] = 'reconstructed'
        metrics['timings']['validation_seconds'] = time.perf_counter() - tick
        return runtime, rng_activation_serial, metrics
    except Exception as exc:
        metrics['stage_error'] = repr(exc)
        metrics['rss_samples'] = monitor.finish()
        metrics.pop('_monitor', None)
        metrics['final'] = memory_sample()
        Path(attempt_dir, f'failed_switch_{switch_serial}_rank_{dist.get_rank()}.json').write_text(
            json.dumps(metrics, indent=2))
        raise
    finally:
        args.save = saved_save
        from megatron.training.global_vars import get_run_config, is_run_config_initialized

        if is_run_config_initialized():
            get_run_config().checkpoint.save = saved_save


def finish_switch_measurement(metrics, first_step_seconds=None):
    if '_monitor' not in metrics:
        return
    metrics['rss_samples'] = metrics.pop('_monitor').finish()
    metrics['first_resumed_step_seconds'] = first_step_seconds
    metrics['final'] = memory_sample()
    metrics['cuda_peak_allocated'] = torch.cuda.max_memory_allocated()
    metrics['cuda_peak_reserved'] = torch.cuda.max_memory_reserved()
    metrics['checkpoint_bytes'] = sum(p.stat().st_size for p in Path(metrics['checkpoint_path']).rglob('*')
                                      if p.is_file())


def sync_train_state(args):
    from megatron.training.global_vars import get_train_state
    state = get_train_state()
    if state is not None:
        for name in ('iteration', 'consumed_train_samples', 'consumed_valid_samples',
                     'num_floating_point_operations_so_far'):
            setattr(state, name, getattr(args, name))


def run_phase(runtime, args, phase, counters, pending_measurement=None):
    """Own training locals only until return; never tears down or switches."""
    from megatron.training.checkpointing import save_checkpoint
    from megatron.training.training import num_floating_point_operations, train_step
    result = {'phase': phase, 'steps': [], 'should_exit': False, 'exit_code': 0}
    while args.iteration < phase['end_step']:
        tick = time.perf_counter()
        (losses, skipped, should_checkpoint, should_exit, exit_code, grad_norm,
         num_zeros, max_attn_logit, samples) = train_step(
            fixture_forward_step, runtime.data_iterator, runtime.model, runtime.optimizer,
            runtime.scheduler, runtime.config, runtime.forward_backward_func,
            iteration=args.iteration, pg_collection=runtime.pg_collection,
            p2p_communicator=runtime.p2p_communicator)
        if should_exit:
            # Native rerun/exit requests return before a completed step.
            if should_checkpoint and args.save:
                save_checkpoint(args.iteration, runtime.model, runtime.optimizer, runtime.scheduler,
                                args.num_floating_point_operations_so_far)
            result.update(should_exit=True, exit_code=exit_code)
            break
        args.iteration += 1
        args.consumed_train_samples += samples
        counters['attempted_steps'] += 1
        counters['skipped_steps'] += int(skipped)
        counters['successful_steps'] += 1 - int(skipped)
        args.num_floating_point_operations_so_far += num_floating_point_operations(args, samples)
        sync_train_state(args)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - tick
        if pending_measurement is not None:
            finish_switch_measurement(pending_measurement, elapsed)
            pending_measurement = None
        result['steps'].append({'iteration': args.iteration, 'seconds': elapsed,
                                'loss': get_loss_for_logging(losses), 'skipped': int(skipped)})
        if args.save and (should_checkpoint or (args.save_interval and args.iteration % args.save_interval == 0)):
            save_checkpoint(args.iteration, runtime.model, runtime.optimizer, runtime.scheduler,
                            args.num_floating_point_operations_so_far)
    return result


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--elastic-schedule', required=True)
    parser.add_argument('--elastic-work-dir', default='/tmp/elastic_training')
    parser.add_argument('--elastic-ckpt-dir')
    elastic, native_argv = parser.parse_known_args()
    raw = json.loads(Path(elastic.elastic_schedule).read_text())
    if len(raw) > 1 and not elastic.elastic_ckpt_dir:
        parser.error('--elastic-ckpt-dir is required for multi-phase validation')
    if not raw:
        parser.error('empty schedule')
    # Select the initial phase before native validation materializes derived topology.
    sys.argv = [sys.argv[0]] + native_argv + [
        '--tensor-model-parallel-size', str(raw[0]['tp']),
        '--pipeline-model-parallel-size', str(raw[0]['pp'])]
    if 'micro_batch_size' in raw[0]:
        sys.argv += ['--micro-batch-size', str(raw[0]['micro_batch_size'])]
    from megatron.training.argument_utils import pretrain_cfg_container_from_args
    from megatron.training.arguments import parse_and_validate_args
    from megatron.training.checkpointing import save_checkpoint
    from megatron.training.global_vars import initialize_runtime_services, set_run_config
    from megatron.training.initialize import initialize_megatron
    args = parse_and_validate_args()
    validate_scope(args)
    if args.load:
        raise ValueError('This deterministic milestone starts a new attempt; recovery is deferred')
    schedule = load_and_validate_schedule(elastic.elastic_schedule, args.world_size,
                                          args.num_layers, args.num_attention_heads)
    schedule = [normalize_phase(args, phase) for phase in schedule]
    torch.cuda.set_device(int(os.environ.get('LOCAL_RANK', args.local_rank or 0)))
    set_run_config(pretrain_cfg_container_from_args(args))
    initialize_runtime_services(args, training=True)
    initialize_megatron(allow_no_cuda=False, training=True, model_parallel_order=schedule[0]['order'])
    attempt = create_attempt_directory(elastic.elastic_ckpt_dir or elastic.elastic_work_dir)
    update_args_for_phase(args, schedule[0], None, is_first_phase=True)
    args.iteration = 0
    counters = dict(attempted_steps=0, successful_steps=0, skipped_steps=0)
    serial = 0
    initial = time.perf_counter()
    runtime = build_runtime(args)
    observed_layout(schedule[0])
    initial = time.perf_counter() - initial
    transitions, results = [], []
    pending = None
    for index, phase in enumerate(schedule):
        if index:
            if pending is not None:
                finish_switch_measurement(pending)
            runtime, serial, pending = switch_runtime(runtime, args, schedule[index-1], phase,
                                                       attempt, index, counters, serial)
            transitions.append(pending)
        result = run_phase(runtime, args, phase, counters, pending)
        results.append(result)
        if result['should_exit']:
            break
    if pending is not None:
        finish_switch_measurement(pending)
    if args.save and not results[-1]['should_exit']:
        save_checkpoint(args.iteration, runtime.model, runtime.optimizer, runtime.scheduler,
                        args.num_floating_point_operations_so_far)
    output = dict(attempt=attempt, initial_build_seconds=initial, counters=counters,
                  phases=results, transitions=transitions, software=dict(torch=torch.__version__,
                  cuda=torch.version.cuda, device=torch.cuda.get_device_name(), host=socket.gethostname()),
                  limits='deterministic fixture only; no indexed-data/carbon/multinode acceptance')
    work = Path(elastic.elastic_work_dir)
    work.mkdir(parents=True, exist_ok=True)
    name = Path(attempt).name
    (work / f'{name}_rank_{dist.get_rank()}.json').write_text(json.dumps(output, indent=2))
    summaries = [None] * dist.get_world_size()
    dist.all_gather_object(summaries, output)
    if dist.get_rank() == 0:
        (work / f'{name}_summary.json').write_text(json.dumps(summaries, indent=2))
    dist.barrier()
    if results[-1]['should_exit']:
        raise SystemExit(results[-1]['exit_code'])


if __name__ == '__main__':
    main()

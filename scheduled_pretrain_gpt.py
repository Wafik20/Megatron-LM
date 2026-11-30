#!/usr/bin/env python3
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Thin elapsed-schedule entrypoint for native GPT pretrain/train."""

import time
from datetime import datetime, timezone

_ENTRY_MONOTONIC = time.monotonic()
_ENTRY_UTC = datetime.now(timezone.utc)

import argparse
import json
import os
import sys
from dataclasses import replace
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--time-schedule', required=True)
    parser.add_argument('--consumed-token-target', required=True, type=int)
    parser.add_argument('--switch-checkpoint-dir', required=True)
    parser.add_argument('--scheduled-work-dir', required=True)
    parser.add_argument('--trace-start-timestamp')
    scheduled, native_argv = parser.parse_known_args()

    # Read only the workload inputs needed before native validation/bootstrap.
    workload_parser = argparse.ArgumentParser(add_help=False)
    workload_parser.add_argument('--global-batch-size', type=int, required=True)
    workload_parser.add_argument('--seq-length', type=int, required=True)
    workload_parser.add_argument('--train-iters', type=int)
    workload_parser.add_argument('--train-samples', type=int)
    workload, _ = workload_parser.parse_known_args(native_argv)

    from megatron.training.time_schedule import (
        AttemptClock,
        normalize_schedule,
        validate_token_target,
    )
    raw = json.loads(Path(scheduled.time_schedule).read_text())
    world = int(os.environ.get('WORLD_SIZE', '1'))
    schedule = normalize_schedule(raw, world_size=world, global_batch_size=workload.global_batch_size)
    budget = validate_token_target(scheduled.consumed_token_target,
                                   global_batch_size=workload.global_batch_size,
                                   seq_length=workload.seq_length)
    if workload.train_samples is not None or workload.train_iters not in (None, budget):
        parser.error('Native workload must agree with exact consumed-token target')
    initial = schedule[0]
    sys.argv = [sys.argv[0]] + native_argv + [
        '--train-iters', str(budget), '--tensor-model-parallel-size', str(initial.tp),
        '--pipeline-model-parallel-size', str(initial.pp),
        '--micro-batch-size', str(initial.micro_batch_size)]

    from megatron.core.enums import ModelType
    from megatron.training import pretrain, set_startup_timestamps
    from megatron.training.argument_utils import (
        gpt_config_from_args,
        pretrain_cfg_container_from_args,
        resolve_tokenizer_vocab_size,
    )
    from megatron.training.arguments import parse_and_validate_args
    from megatron.training.global_vars import initialize_runtime_services, set_run_config
    from megatron.training.scheduled_training import ScheduledTrainingController
    from pretrain_gpt import forward_step, get_embedding_ranks, train_valid_test_datasets_provider

    args = parse_and_validate_args(args_defaults={'tokenizer_type': 'GPT2BPETokenizer'})
    schedule = normalize_schedule(
        raw, world_size=args.world_size, global_batch_size=args.global_batch_size,
        num_layers=args.num_layers, num_attention_heads=args.num_attention_heads,
        num_query_groups=args.num_query_groups if args.group_query_attention else None)
    clock = replace(AttemptClock.start(trace_start=scheduled.trace_start_timestamp),
                    monotonic_origin=_ENTRY_MONOTONIC, utc_origin=_ENTRY_UTC)
    controller = ScheduledTrainingController(schedule, scheduled.consumed_token_target, clock,
                                             scheduled.switch_checkpoint_dir,
                                             scheduled.scheduled_work_dir)
    controller.bind(args)
    model_cfg = gpt_config_from_args(args, vocab_size_from_tokenizer=True)
    cfg = pretrain_cfg_container_from_args(args, model_cfg)
    del model_cfg
    set_run_config(cfg)
    initialize_runtime_services(args, training=True)
    resolve_tokenizer_vocab_size(cfg, args.padded_vocab_size)
    set_startup_timestamps(program_start=_ENTRY_UTC.timestamp(), main_entry=_ENTRY_UTC.timestamp())
    train_valid_test_datasets_provider.is_distributed = True
    pretrain(cfg, train_valid_test_datasets_provider, ModelType.encoder_or_decoder,
             forward_step, get_embedding_ranks=get_embedding_ranks,
             phase_controller=controller)
    controller.finish()


if __name__ == '__main__':
    main()

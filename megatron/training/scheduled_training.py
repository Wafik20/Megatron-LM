# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Run-owned elapsed decisions for native pretrain/train disk handoffs."""

import copy
import json
import time
from dataclasses import asdict
from pathlib import Path

from megatron.training.time_schedule import select_for_progress, validate_token_target


class ScheduledTrainingController:
    """Control only: never retain a model, optimizer, iterator or process group."""

    def __init__(self, schedule, token_target, clock, checkpoint_dir, work_dir):
        self.schedule = schedule
        self.token_target = token_target
        self.clock = clock
        self.checkpoint_dir = checkpoint_dir
        self.work_dir = work_dir
        self.active_layout = self._layout(schedule[0])
        self.initial_order = self.active_layout['order']
        self.pending_target = None
        self.started = False
        self.continuation = {}
        self.counters = dict(attempted_steps=0, successful_steps=0, skipped_steps=0)
        self.rng_activation_serial = 0
        self.switch_serial = 0
        self.decision_serial = 0
        self._trained_indices = set()
        self.attempt_dir = None
        self.events = []
        self.transitions = []
        self._pending_rng = None
        self._measurement = None
        self._step_started = None
        self._last_index = -1
        self._warned_end = False

    @staticmethod
    def _layout(interval):
        return {key: value for key, value in asdict(interval).items()
                if key not in ('start_s', 'end_s')}

    def bind(self, args):
        from elastic_pretrain import validate_scope
        validate_scope(args)
        budget = validate_token_target(self.token_target, global_batch_size=args.global_batch_size,
                                       seq_length=args.seq_length)
        if args.train_iters != budget or args.train_samples is not None:
            raise ValueError('Scheduled fresh run requires fixed train_iters from token target')
        if (args.load or args.mock_data or args.eval_iters != 0 or args.num_workers != 0
                or args.log_interval != 1 or args.dataloader_type != 'single'):
            raise ValueError('Scheduled demo requires fresh indexed single data, workers=0, eval=0, log=1')
        excluded = ('sft', 'fim_data', 'use_varlen_dataset', 'full_validation',
                    'multiple_validation_sets', 'phase_transition_iterations',
                    'inprocess_restart', 'optimizer_cuda_graph', 'vision_pretraining',
                    'use_pytorch_profiler', 'use_nsys_profiler', 'run_workload_inspector_server',
                    'log_straggler', 'gpu_sniff_test_interval', 'manual_gc',
                    'iterations_to_skip', 'perform_rl_step', 'sequence_packing_scheduler',
                    'check_weight_hash_across_dp_replicas_interval', 'distributed_timeout_seconds_after_init')
        bad = [name for name in excluded if getattr(args, name, False)]
        if bad:
            raise ValueError('Unsupported scheduled demo features: ' + ', '.join(bad))
        if not self.checkpoint_dir:
            raise ValueError('Scheduled disk run requires explicit shared checkpoint directory')

    def _selection(self, consumed_tokens):
        import torch.distributed as dist
        payload = [None]
        if dist.get_rank() == 0:
            reading = self.clock.read()
            choice = select_for_progress(self.schedule, reading.elapsed_seconds,
                                         consumed_tokens=consumed_tokens,
                                         token_target=self.token_target)
            payload[0] = dict(decision_serial=self.decision_serial + 1, elapsed=reading.elapsed_seconds,
                              utc=reading.utc_time.isoformat(),
                              trace=None if reading.trace_time is None else reading.trace_time.isoformat(),
                              index=None if choice is None else choice.index,
                              past_end=False if choice is None else choice.past_end)
        dist.broadcast_object_list(payload, src=0)
        if payload[0]['decision_serial'] != self.decision_serial + 1:
            raise RuntimeError('Non-monotonic scheduled decision serial')
        self.decision_serial = payload[0]['decision_serial']
        return payload[0]

    def initialize(self):
        """Select before first model construction; native pretrain refreshes its cfg next."""
        import torch.distributed as dist

        from elastic_pretrain import (
            create_attempt_directory,
            observed_layout,
            reconfigure_microbatches_for_phase,
            update_args_for_phase,
        )
        from megatron.core import parallel_state as mpu
        from megatron.training import get_args
        args = get_args()
        self.bind(args)
        self.attempt_dir = create_attempt_directory(self.checkpoint_dir)
        records = [None] * dist.get_world_size()
        local = dict(schedule=[asdict(item) for item in self.schedule], token_target=self.token_target)
        dist.all_gather_object(records, local)
        if any(record != local for record in records):
            raise ValueError('Ranks disagree on frozen schedule or token objective')
        decision = self._selection(0)
        target = self._layout(self.schedule[decision['index']])
        if any(target[k] != self.active_layout[k] for k in ('tp', 'pp', 'order')):
            mpu.destroy_model_parallel(destroy_process_groups=True)
            update_args_for_phase(args, target, None, is_first_phase=True)
            mpu.initialize_model_parallel(
                tensor_model_parallel_size=target['tp'], pipeline_model_parallel_size=target['pp'],
                order=target['order'], distributed_timeout_minutes=args.distributed_timeout_minutes,
                create_gloo_process_groups=args.use_gloo_process_groups)
        else:
            update_args_for_phase(args, target, None, is_first_phase=True)
        reconfigure_microbatches_for_phase(args, dist.get_rank())
        self.active_layout = target
        self._record_selection(decision, 0)
        self.events.append(dict(kind='initial_layout', layout=observed_layout(target), **decision))

    def _record_selection(self, decision, iteration):
        import torch.distributed as dist
        index = decision['index']
        if index is not None and self._last_index >= 0 and index != self._last_index:
            self.events.append(dict(kind='interval_left', index=self._last_index,
                                    trained=self._last_index in self._trained_indices,
                                    iteration=iteration, elapsed=decision['elapsed']))
        if index is not None and index > self._last_index + 1:
            if dist.get_rank() == 0:
                print(f"WARNING: elapsed schedule skipped entries {self._last_index + 1}:{index}", flush=True)
            self.events.append(dict(kind='expired_entries', indices=list(range(self._last_index + 1, index)),
                                    iteration=iteration, **decision))
        if index is not None:
            self._last_index = index
        if decision['past_end'] and not self._warned_end:
            if dist.get_rank() == 0:
                print('WARNING: elapsed schedule ended; retaining final layout until token completion', flush=True)
            self.events.append(dict(kind='schedule_end_retained', iteration=iteration, **decision))
            self._warned_end = True

    def boundary(self, iteration, flops):
        from megatron.training import get_args
        args = get_args()
        decision = self._selection(args.consumed_train_samples * args.seq_length)
        self._record_selection(decision, iteration)
        self.pending_target = None
        if decision['index'] is None:
            return False
        target = self._layout(self.schedule[decision['index']])
        if target != self.active_layout:
            self.pending_target = target
            self.events.append(dict(kind='handoff_requested', iteration=iteration,
                                    consumed_samples=args.consumed_train_samples, target=target, **decision))
            return True
        self._step_started = time.perf_counter()
        return False

    def commit(self, skipped):
        from elastic_pretrain import finish_switch_measurement
        from megatron.training import get_args
        args = get_args()
        self.counters['attempted_steps'] += 1
        self._trained_indices.add(self._last_index)
        self.counters['skipped_steps'] += int(skipped)
        self.counters['successful_steps'] += 1 - int(skipped)
        self.events.append(dict(kind='committed_step', iteration=args.iteration,
                                consumed_samples=args.consumed_train_samples,
                                next_sample_start=args.consumed_train_samples,
                                skipped=bool(skipped)))
        if self._measurement is not None and self._measurement['stage'] == 'ready':
            import torch
            torch.cuda.synchronize()
            elapsed = None if self._step_started is None else time.perf_counter() - self._step_started
            finish_switch_measurement(self._measurement, elapsed)
            self._measurement = None

    def _queue_rng(self, captured, changed, serial, memberships):
        self._pending_rng = copy.deepcopy((captured, changed, serial, memberships))

    def activate_rng(self):
        if self._pending_rng is None:
            return
        import torch
        import torch.distributed as dist

        from elastic_pretrain import activate_rng, memory_sample
        from megatron.training import get_args
        captured, changed, serial, memberships = self._pending_rng
        activate_rng(get_args(), captured, changed, serial, memberships)
        self._pending_rng = None
        torch.cuda.synchronize()
        dist.barrier()
        if self._measurement is not None:
            metric = self._measurement
            metric['timings']['ready_seconds'] = time.perf_counter() - metric.pop('_transition_start')
            metric['ready'] = memory_sample()
            metric['stage'] = 'ready'

    def transition(self, runtime, *, runtime_builder, iterator_builder):
        import torch.distributed as dist

        from elastic_pretrain import (
            capture_rng,
            checkpoint_roundtrip,
            finish_switch_measurement,
            observed_layout,
            reconfigure_microbatches_for_phase,
            update_args_for_phase,
        )
        from megatron.training import get_args
        args = get_args()
        target = self.pending_target
        if target is None:
            raise RuntimeError('Native handoff requires a pending target')
        if self._measurement is not None:
            finish_switch_measurement(self._measurement)
            self._measurement = None
        changed = any(self.active_layout[key] != target[key] for key in ('tp', 'pp', 'order'))
        if changed:
            self.switch_serial += 1
            runtime, serial, metrics = checkpoint_roundtrip(
                runtime, args, self.active_layout, target, self.attempt_dir, self.switch_serial,
                self.counters, self.rng_activation_serial, runtime_builder=runtime_builder,
                rng_activation_callback=self._queue_rng)
            self.rng_activation_serial = serial
            self.transitions.append(metrics)
            self._measurement = metrics
        else:
            captured = capture_rng()
            update_args_for_phase(args, target, args.load)
            reconfigure_microbatches_for_phase(args, dist.get_rank())
            runtime.data_iterator = None
            runtime.data_iterator = iterator_builder()
            self._queue_rng(captured, False, self.rng_activation_serial,
                            observed_layout(target)['memberships'])
            self.transitions.append(dict(kind='mbs-only', source=self.active_layout, target=target))
        self.active_layout = dict(target)
        self.pending_target = None
        return runtime

    def finish(self):
        """Persist control/measurement records after native final save and evaluation."""
        import torch.distributed as dist

        from elastic_pretrain import finish_switch_measurement
        from megatron.training import get_args
        args = get_args()
        if self._measurement is not None:
            finish_switch_measurement(self._measurement)
            self._measurement = None
        output = dict(attempt=self.attempt_dir, counters=self.counters,
                      consumed_train_samples=args.consumed_train_samples,
                      consumed_tokens=args.consumed_train_samples * args.seq_length,
                      token_target=self.token_target, events=self.events, transitions=self.transitions,
                      limits='Native indexed demo; no recovery, full energy/carbon or supervisor-bound acceptance')
        directory = Path(self.work_dir)
        directory.mkdir(parents=True, exist_ok=True)
        name = Path(self.attempt_dir).name
        (directory / f'{name}_rank_{dist.get_rank()}.json').write_text(json.dumps(output, indent=2))
        outputs = [None] * dist.get_world_size()
        dist.all_gather_object(outputs, output)
        if dist.get_rank() == 0:
            (directory / f'{name}_summary.json').write_text(json.dumps(outputs, indent=2))

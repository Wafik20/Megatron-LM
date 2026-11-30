# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from types import SimpleNamespace

import pytest
import torch

from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer, Range
from megatron.core.optimizer.optimizer_config import OptimizerConfig


@pytest.mark.internal
@pytest.mark.parametrize('low_precision_dtype', [torch.float16, torch.bfloat16])
@pytest.mark.parametrize('fp32_buffer_first', [False, True])
def test_mixed_precision_checkpoint_state_roundtrip(low_precision_dtype, fp32_buffer_first):
    """Checkpoint each mixed-dtype parameter's own DP-local shard and Adam states."""
    parameters = [
        torch.nn.Parameter(torch.full((size,), value, dtype=dtype, device='cuda'))
        for size, value, dtype in [
            (9, 1.0, low_precision_dtype),
            (5, 2.0, torch.float32),
            (7, 3.0, low_precision_dtype),
            (3, 4.0, torch.float32),
        ]
    ]
    groups = [{'params': parameters[:2]}, {'params': parameters[2:]}]
    dtypes = [torch.float32, low_precision_dtype]
    if not fp32_buffer_first:
        dtypes.reverse()
    ranges = []
    for dtype in dtypes:
        param_map = {}
        offset = 0
        for parameter in parameters:
            if parameter.dtype != dtype:
                continue
            # A rank can own only part of a parameter; use distinct shard sizes.
            shard = Range(1, parameter.numel())
            param_map[parameter] = {
                'param': shard,
                'gbuf_local': Range(offset, offset + shard.size),
            }
            offset += shard.size
        ranges.append({(dtype, torch.float32): [{'param_map': param_map}]})

    optimizer = DistributedOptimizer.__new__(DistributedOptimizer)
    optimizer.config = OptimizerConfig()
    optimizer.gbuf_ranges = ranges
    optimizer.per_bucket_numel = []
    optimizer.per_bucket_numel_unpadded = []
    optimizer.model_param_group_index_map, group_ranges = optimizer._build_optimizer_group_ranges(
        groups, ranges
    )
    optimizer._build_model_and_main_param_groups(
        ranges, optimizer._build_model_param_gbuf_map(ranges), group_ranges, optimizer.config
    )
    optimizer.optimizer = torch.optim.Adam([group['orig_group'] for group in group_ranges])
    for group in optimizer.optimizer.param_groups:
        for parameter in group['params']:
            optimizer.optimizer.state[parameter] = {
                'step': torch.tensor(1.0),
                'exp_avg': parameter.detach().clone() + 10,
                'exp_avg_sq': parameter.detach().clone() + 20,
            }

    saved = {}
    for parameter in parameters:
        state = optimizer._get_main_param_and_optimizer_states(parameter)
        expected = parameter.detach()[1:].float().clone()
        torch.testing.assert_close(state['param'], expected)
        torch.testing.assert_close(state['exp_avg'], expected + 10)
        torch.testing.assert_close(state['exp_avg_sq'], expected + 20)
        saved[parameter] = {key: value.clone() for key, value in state.items()}

    # Restore through the same mapping used by checkpoint loading, then verify
    # actual optimizer tensors; a wrong index must not silently target a peer.
    for group in optimizer.optimizer.param_groups:
        for parameter in group['params']:
            parameter.zero_()
            for value in optimizer.optimizer.state[parameter].values():
                value.zero_()
    for parameter, state in saved.items():
        optimizer._set_main_param_and_optimizer_states(parameter, state)
    checkpoint = optimizer.get_parameter_state_dp_reshardable()
    for buffer_index, buffer in enumerate(ranges):
        for dtype, buckets in buffer.items():
            for parameter, state in zip(
                buckets[0]['param_map'], checkpoint[buffer_index][dtype][0]
            ):
                for key, expected in saved[parameter].items():
                    torch.testing.assert_close(state[key], expected)


@pytest.mark.internal
@pytest.mark.parametrize('dp_rank', [0, 1])
def test_dp_reshardable_checkpoint_excludes_final_bucket_padding(dp_rank):
    """Every saved optimizer chunk fits inside the real, unpadded bucket extent."""
    # Two DP shards of eight elements cover a bucket with thirteen real elements.
    # Rank 1 owns a three-element parameter and two elements of internal padding;
    # the final three elements of its allocation are only DP divisibility padding.
    parameter_size = 8 if dp_rank == 0 else 3
    parameter = torch.nn.Parameter(torch.arange(parameter_size, device='cuda').float())
    dtype = (torch.float32, torch.float32)
    ranges = [
        {
            dtype: [
                {
                    'param_map': {
                        parameter: {
                            'param': Range(0, parameter_size),
                            'gbuf_local': Range(0, parameter_size),
                        }
                    }
                }
            ]
        }
    ]
    optimizer = DistributedOptimizer.__new__(DistributedOptimizer)
    optimizer.config = OptimizerConfig()
    optimizer.gbuf_ranges = ranges
    optimizer.data_parallel_group = SimpleNamespace(rank=lambda: dp_rank, size=lambda: 2)
    optimizer.data_parallel_group_idx = 0
    optimizer.distributed_optimizer_instance_id = 0
    optimizer.per_bucket_numel = [{dtype: [16]}]
    optimizer.per_bucket_numel_unpadded = [{dtype: [13]}]
    optimizer.buffers = [
        SimpleNamespace(
            buckets=[SimpleNamespace(numel_unpadded=13, grad_data=torch.empty(16, device='cuda'))]
        )
    ]
    groups = [{'params': [parameter]}]
    optimizer.model_param_group_index_map, group_ranges = optimizer._build_optimizer_group_ranges(
        groups, ranges
    )
    optimizer._build_model_and_main_param_groups(
        ranges, optimizer._build_model_param_gbuf_map(ranges), group_ranges, optimizer.config
    )
    optimizer.optimizer = torch.optim.Adam([group['orig_group'] for group in group_ranges])
    main_parameter = optimizer.optimizer.param_groups[0]['params'][0]
    optimizer.optimizer.state[main_parameter] = {
        'exp_avg': torch.ones_like(main_parameter),
        'exp_avg_sq': torch.full_like(main_parameter, 2),
    }

    checkpoint = optimizer.sharded_param_state_dp_reshardable({})
    for key in ['param', 'exp_avg', 'exp_avg_sq']:
        chunks = [state[key] for state in checkpoint[0][dtype][0]]
        expected_offset = dp_rank * 8
        for chunk in chunks:
            chunk.validate_metadata_integrity()
            assert chunk.global_shape == (13,)
            assert chunk.global_offset == (expected_offset,)
            expected_offset += chunk.data.numel()
            assert expected_offset <= 13
        assert expected_offset == min((dp_rank + 1) * 8, 13)


@pytest.mark.parametrize("dp_rank", [0, 1, 3])
def test_optimizer_ownership_without_gradient_storage(dp_rank):
    """Native metadata describes row-crossing and zero-owned shards without buckets."""
    parameter = torch.nn.Parameter(torch.empty((3, 3), dtype=torch.bfloat16, device="meta"))
    buffer = SimpleNamespace(
        data_parallel_group=SimpleNamespace(rank=lambda: dp_rank, size=lambda: 4),
        num_optimizer_shards=4,
        bucket_indices=[(0, 16)],
        param_index_map={parameter: (0, 9, 0)},
        param_dtype=torch.bfloat16,
        grad_data=None,
        buckets=[],
    )
    ranges = DistributedOptimizer._build_gbuf_range_map(buffer)
    param_map = next(iter(ranges.values()))[0]["param_map"]
    if dp_rank == 3:
        assert not param_map
    else:
        owned = param_map[parameter]["param"]
        assert (owned.start, owned.end) == (dp_rank * 4, (dp_rank + 1) * 4)
    assert buffer.grad_data is None
    assert not buffer.buckets


def _deferred_adam_fixture(monkeypatch, dp_rank=1, parameter_count=1):
    """Use real native AdamW with metadata-only buffers to isolate adoption."""
    parameters = [
        torch.nn.Parameter(torch.ones((3, 3), device="cuda", dtype=torch.bfloat16))
        for _ in range(parameter_count)
    ]
    parameter = parameters[0]
    group = SimpleNamespace(rank=lambda: dp_rank, size=lambda: 4)
    buffer = SimpleNamespace(
        data_parallel_group=group,
        num_optimizer_shards=4,
        bucket_indices=[(index * 16, (index + 1) * 16) for index in range(parameter_count)],
        per_bucket_numel_unpadded=[9] * parameter_count,
        param_index_map={
            param: (index * 16, index * 16 + 9, index) for index, param in enumerate(parameters)
        },
        param_dtype=torch.bfloat16,
        grad_data=None,
        buckets=[],
    )
    ddp_config = SimpleNamespace(
        use_megatron_fsdp=False,
        num_distributed_optimizer_instances=1,
        overlap_grad_reduce=False,
        overlap_param_gather=False,
    )
    backend = torch.optim.AdamW([{"params": parameters, "lr_mult": 1.0}], lr=0.01)

    def reject_eager(*args, **kwargs):
        raise AssertionError("Deferred construction must not allocate/load eager state")

    monkeypatch.setattr(backend, "load_state_dict", reject_eager)
    monkeypatch.setattr(DistributedOptimizer, "_build_model_and_main_param_groups", reject_eager)
    optimizer = DistributedOptimizer(
        backend,
        OptimizerConfig(bf16=True, use_distributed_optimizer=True),
        None,
        reject_eager,
        model_chunks=[SimpleNamespace(ddp_config=ddp_config)],
        per_model_buffers={0: [buffer]},
        data_parallel_group=group,
        data_parallel_group_gloo=None,
        data_parallel_group_idx=0,
        distributed_optimizer_instance_id=0,
        defer_state_allocation=True,
    )
    assert not backend.state
    assert buffer.grad_data is None
    assert not optimizer.per_model_bucket_groups
    control = {
        "optimizer": {
            "param_groups": [{k: v for k, v in backend.param_groups[0].items() if k != "params"}]
        }
    }
    return optimizer, parameter, buffer, control


@pytest.mark.internal
@pytest.mark.parametrize("initialized", [False, True])
def test_deferred_adam_adopts_storage_and_native_step(monkeypatch, initialized):
    optimizer, parameter, buffer, control = _deferred_adam_fixture(monkeypatch)
    control["state_initialized"] = initialized
    master = torch.full((4,), 1.0001, dtype=torch.float32, device="cuda")
    moments = [torch.full_like(master, value) for value in (0.25, 0.5)]
    step = torch.tensor(7.0) if initialized else None
    optimizer.bind_received_shard(
        parameter,
        master=master,
        exp_avg=moments[0] if initialized else None,
        exp_avg_sq=moments[1] if initialized else None,
        step=step,
    )
    assert parameter.main_param is master
    assert optimizer.optimizer.param_groups[0]["params"][0] is master
    assert master[0].item() != master[0].bfloat16().float().item()
    if initialized:
        assert optimizer.optimizer.state[master]["exp_avg"] is moments[0]
        assert optimizer.optimizer.state[master]["exp_avg_sq"] is moments[1]
        assert optimizer.optimizer.state[master]["step"] is step
    else:
        assert not optimizer.optimizer.state
    with pytest.raises(RuntimeError, match="before stepping"):
        optimizer.step_with_ready_grads()
    with pytest.raises(RuntimeError, match="before training"):
        optimizer.prepare_grads()
    with pytest.raises(ValueError, match="Activate DDP"):
        optimizer.activate_received_state(control)

    buffer.grad_data = torch.empty(16, device="cuda")
    buffer.buckets = [object()]
    monkeypatch.setattr("megatron.core.optimizer.distrib_optimizer.partition_buckets", lambda _: [])
    optimizer.activate_received_state(control)
    assert optimizer.optimizer.param_groups[0]["lr_mult"] == 1.0
    assert optimizer.optimizer.param_groups[0]["lr"] == 0.01
    assert optimizer.optimizer.param_groups[0]["params"][0].data_ptr() == master.data_ptr()
    master.grad = torch.ones_like(master)
    # This unit test isolates the native backend update; the full fixture tests DDP resumption.
    optimizer.optimizer.step()
    assert optimizer.optimizer.state[master]["step"].item() == (8 if initialized else 1)
    with pytest.raises(RuntimeError, match="already been activated"):
        optimizer.activate_received_state(control)


@pytest.mark.internal
def test_deferred_adam_rejects_missing_or_inconsistent_state(monkeypatch):
    optimizer, parameter, buffer, control = _deferred_adam_fixture(monkeypatch)
    control["state_initialized"] = True
    with pytest.raises(ValueError, match="Not all locally owned"):
        optimizer.activate_received_state(control)
    master = torch.ones(4, dtype=torch.float32, device="cuda")
    with pytest.raises(ValueError, match="Both Adam moments"):
        optimizer.bind_received_shard(
            parameter, master=master, exp_avg=master, exp_avg_sq=None, step=None
        )
    with pytest.raises(ValueError, match="owned FP32"):
        optimizer.bind_received_shard(
            parameter, master=master[:2], exp_avg=None, exp_avg_sq=None, step=None
        )
    optimizer.bind_received_shard(
        parameter, master=master, exp_avg=None, exp_avg_sq=None, step=None
    )
    with pytest.raises(ValueError, match="already been bound"):
        optimizer.bind_received_shard(
            parameter, master=master, exp_avg=None, exp_avg_sq=None, step=None
        )
    with pytest.raises(ValueError, match="moments disagree"):
        optimizer.activate_received_state(control)
    control["state_initialized"] = False
    control["optimizer"]["param_groups"][0]["lr_mult"] = 2.0
    with pytest.raises(ValueError, match="identity/order"):
        optimizer.activate_received_state(control)


@pytest.mark.internal
def test_deferred_adam_zero_owned_shards(monkeypatch):
    optimizer, parameter, buffer, control = _deferred_adam_fixture(monkeypatch, dp_rank=3)
    control["state_initialized"] = False
    assert not optimizer.model_param_gbuf_map
    assert optimizer.optimizer.param_groups[0]["params"] == []
    with pytest.raises(ValueError, match="not owned"):
        optimizer.bind_received_shard(
            parameter,
            master=torch.empty(0, device="cuda"),
            exp_avg=None,
            exp_avg_sq=None,
            step=None,
        )
    buffer.grad_data = torch.empty(16, device="cuda")
    buffer.buckets = [object()]
    monkeypatch.setattr("megatron.core.optimizer.distrib_optimizer.partition_buckets", lambda _: [])
    optimizer.activate_received_state(control)
    assert not optimizer.optimizer.state


@pytest.mark.internal
@pytest.mark.parametrize("overlap", ["master", "moment"])
def test_deferred_adam_rejects_cross_parameter_storage_overlap(monkeypatch, overlap):
    optimizer, _, _, control = _deferred_adam_fixture(monkeypatch, parameter_count=2)
    control["state_initialized"] = True
    parameters = optimizer.model_float16_groups[0]
    masters = [torch.ones(4, device="cuda") for _ in parameters]
    first_moments = [torch.zeros(4, device="cuda") for _ in parameters]
    if overlap == "master":
        masters[1] = masters[0]
    else:
        shared_storage = torch.zeros(6, device="cuda")
        first_moments = [shared_storage[:4], shared_storage[2:]]
    for parameter, master, exp_avg in zip(parameters, masters, first_moments):
        optimizer.bind_received_shard(
            parameter,
            master=master,
            exp_avg=exp_avg,
            exp_avg_sq=torch.zeros(4, device="cuda"),
            step=torch.tensor(7.0),
        )
    # Duplicate masters overwrite the backend's state key, but must not erase interval evidence.
    with pytest.raises(ValueError, match="overlap across parameters"):
        optimizer.activate_received_state(control)
    with pytest.raises(RuntimeError, match="before stepping"):
        optimizer.step_with_ready_grads()

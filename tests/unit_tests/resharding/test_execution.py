# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.

"""Unit tests for execute_reshard_plan using a mock CopyService.

These test the send/recv submission logic, writeback paths, and
non-collocated mode handling.  Requires CUDA (uses torch.cuda.synchronize).
"""

from unittest.mock import MagicMock, patch

import pytest
import torch

from megatron.core.resharding.copy_services.base import CopyService
from megatron.core.resharding.execution import (
    execute_reshard_plan,
    execute_transfer_window,
    transfer_window_scratch_bytes,
)
from megatron.core.resharding.transforms import ReshardTransform
from megatron.core.resharding.utils import ReshardPlan, TransferOp
from tests.unit_tests.test_utilities import Utils

_HAS_CUDA = torch.cuda.is_available()

pytestmark = pytest.mark.skipif(not _HAS_CUDA, reason="CUDA required")


# ---------------------------------------------------------------------------
# Mock CopyService that records calls and performs local copies
# ---------------------------------------------------------------------------


class MockCopyService(CopyService):
    """CopyService that records submitted ops and copies send→recv on run()."""

    supports_multiple_runs_per_plan = True

    def __init__(self):
        self.sends = []  # [(tensor, dest_rank, task_id)]
        self.recvs = []  # [(tensor, src_rank, task_id)]
        self.runs = []  # [([send task_ids], [recv task_ids])]
        self.plan = None
        self.transform = None

    def set_plan(self, plan, *, transform=None):
        self.plan = plan
        self.transform = transform

    def submit_send(self, src_tensor, dest_rank, task_id=None):
        self.sends.append((src_tensor.clone(), dest_rank, task_id))

    def submit_recv(self, dest_tensor, src_rank, task_id=None):
        self.recvs.append((dest_tensor, src_rank, task_id))

    def run(self):
        """Match sends to recvs by task_id and copy data."""
        self.runs.append(
            ([task_id for _, _, task_id in self.sends], [task_id for _, _, task_id in self.recvs])
        )
        sends_by_id = {tid: t for t, _, tid in self.sends if tid is not None}
        for recv_tensor, _, tid in self.recvs:
            if tid is not None and tid in sends_by_id:
                src = sends_by_id[tid]
                recv_tensor.copy_(src[: recv_tensor.numel()].reshape(recv_tensor.shape))
        self.sends.clear()
        self.recvs.clear()


class NativeMockCopyService(MockCopyService):
    """Service that consumes the whole plan before slice submission."""

    def __init__(self):
        super().__init__()
        self.native_calls = []

    def execute_plan(self, plan, src_tensors, dst_tensors, *, transform=None):
        self.native_calls.append((plan, src_tensors, dst_tensors, transform))
        return True

    def run(self):
        raise AssertionError("native plan execution must bypass submit/run")


class SingleRunMockCopyService(MockCopyService):
    """Service whose setup requires all tensors to be submitted at once."""

    supports_multiple_runs_per_plan = False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_module_with_params(params_dict):
    """Create a simple nn.Module with given named parameters."""
    module = torch.nn.Module()
    for name, tensor in params_dict.items():
        parts = name.split('.')
        parent = module
        for part in parts[:-1]:
            if not hasattr(parent, part):
                child = torch.nn.Module()
                parent.add_module(part, child)
            parent = getattr(parent, part)
        parent.register_parameter(parts[-1], torch.nn.Parameter(tensor))
    return module


def _full_slice(ndim):
    return tuple(slice(None) for _ in range(ndim))


def _make_transfer_op(param_name, peer_rank, is_send, my_slice, peer_slice, task_id, batch_id=0):
    return TransferOp(
        param_name=param_name,
        peer_rank=peer_rank,
        is_send=is_send,
        my_slice=my_slice,
        peer_slice=peer_slice,
        task_id=task_id,
        batch_id=batch_id,
    )


def _run(plan, src_module, dst_module, service, transform=None):
    """Execute a reshard plan, initializing a temporary process group if needed."""
    Utils.initialize_distributed()
    execute_reshard_plan(plan, src_module, dst_module, service, transform=transform)


# ===========================================================================
# Basic send/recv
# ===========================================================================


class TestExecuteReshard:
    """Test basic execute_reshard_plan functionality."""

    def test_simple_full_copy(self):
        """Full tensor copy from src to dst via a matched send/recv pair."""
        src_data = torch.randn(4, 8, device="cuda")
        dst_data = torch.zeros(4, 8, device="cuda")
        src_module = _make_module_with_params({"weight": src_data.clone()})
        dst_module = _make_module_with_params({"weight": dst_data.clone()})

        s = _full_slice(2)
        plan = ReshardPlan(
            send_ops=[
                _make_transfer_op(
                    "weight", peer_rank=1, is_send=True, my_slice=s, peer_slice=s, task_id=0
                )
            ],
            recv_ops=[
                _make_transfer_op(
                    "weight", peer_rank=0, is_send=False, my_slice=s, peer_slice=s, task_id=0
                )
            ],
        )

        service = MockCopyService()
        _run(plan, src_module, dst_module, service)

        assert service.plan is plan
        assert service.transform is None
        assert torch.equal(
            dict(dst_module.named_parameters())["weight"].data,
            dict(src_module.named_parameters())["weight"].data,
        )

    def test_slice_copy(self):
        """Copy a row-slice of a parameter."""
        src_data = torch.randn(8, 4, device="cuda")
        dst_data = torch.zeros(4, 4, device="cuda")
        src_module = _make_module_with_params({"weight": src_data.clone()})
        dst_module = _make_module_with_params({"weight": dst_data.clone()})

        src_slice = (slice(0, 4), slice(None))
        dst_slice = (slice(None), slice(None))
        plan = ReshardPlan(
            send_ops=[_make_transfer_op("weight", 1, True, src_slice, dst_slice, task_id=0)],
            recv_ops=[_make_transfer_op("weight", 0, False, dst_slice, src_slice, task_id=0)],
        )

        service = MockCopyService()
        _run(plan, src_module, dst_module, service)

        assert torch.equal(dict(dst_module.named_parameters())["weight"].data, src_data[:4])


class TestExecutionBatches:
    """Test bounded, globally coordinated executor batches."""

    @staticmethod
    def _two_parameter_plan():
        full_slice = _full_slice(1)
        return ReshardPlan(
            send_ops=[
                _make_transfer_op("first", 1, True, full_slice, full_slice, task_id=0, batch_id=0),
                _make_transfer_op("second", 1, True, full_slice, full_slice, task_id=1, batch_id=1),
            ],
            recv_ops=[
                _make_transfer_op("first", 0, False, full_slice, full_slice, task_id=0, batch_id=0),
                _make_transfer_op(
                    "second", 0, False, full_slice, full_slice, task_id=1, batch_id=1
                ),
            ],
            num_batches=2,
        )

    def test_runs_and_finalizes_one_batch_at_a_time(self):
        src_module = _make_module_with_params(
            {
                "first": torch.tensor([1.0, 2.0], device="cuda"),
                "second": torch.tensor([3.0, 4.0], device="cuda"),
            }
        )
        dst_module = _make_module_with_params(
            {"first": torch.zeros(2, device="cuda"), "second": torch.zeros(2, device="cuda")}
        )
        service = MockCopyService()

        _run(self._two_parameter_plan(), src_module, dst_module, service)

        assert service.runs == [([0], [0]), ([1], [1])]
        for name, src_param in src_module.named_parameters():
            assert torch.equal(dict(dst_module.named_parameters())[name], src_param)

    def test_cached_plan_validates_and_groups_once(self):
        src_module = _make_module_with_params(
            {
                "first": torch.tensor([1.0, 2.0], device="cuda"),
                "second": torch.tensor([3.0, 4.0], device="cuda"),
            }
        )
        dst_module = _make_module_with_params(
            {"first": torch.zeros(2, device="cuda"), "second": torch.zeros(2, device="cuda")}
        )
        plan = self._two_parameter_plan()
        service = MockCopyService()

        with patch("megatron.core.resharding.execution._validate_execution_batches") as validate:
            _run(plan, src_module, dst_module, service)
            _run(plan, src_module, dst_module, service)

        validate.assert_called_once_with(plan)
        assert service.runs == [([0], [0]), ([1], [1]), ([0], [0]), ([1], [1])]

    def test_backend_can_require_one_model_wide_run(self):
        src_module = _make_module_with_params(
            {
                "first": torch.tensor([1.0, 2.0], device="cuda"),
                "second": torch.tensor([3.0, 4.0], device="cuda"),
            }
        )
        dst_module = _make_module_with_params(
            {"first": torch.zeros(2, device="cuda"), "second": torch.zeros(2, device="cuda")}
        )
        service = SingleRunMockCopyService()

        _run(self._two_parameter_plan(), src_module, dst_module, service)

        assert service.runs == [([0, 1], [0, 1])]

    def test_rejects_destination_parameter_split_across_batches(self):
        full_slice = _full_slice(1)
        plan = ReshardPlan(
            send_ops=[],
            recv_ops=[
                _make_transfer_op(
                    "weight", 0, False, full_slice, full_slice, task_id=0, batch_id=0
                ),
                _make_transfer_op(
                    "weight", 1, False, full_slice, full_slice, task_id=1, batch_id=1
                ),
            ],
            num_batches=2,
        )
        service = MockCopyService()

        with pytest.raises(ValueError, match="complete parameters must stay together"):
            _run(plan, None, None, service)

        assert service.runs == []


# ===========================================================================
# Non-collocated mode
# ===========================================================================


class TestNonCollocated:
    """Test non-collocated mode where src_module or dst_module is None."""

    def test_source_only_rank(self):
        """Source-only rank: has src_module, dst_module=None. Should only submit sends."""
        src_data = torch.randn(4, 8, device="cuda")
        src_module = _make_module_with_params({"weight": src_data.clone()})

        s = _full_slice(2)
        plan = ReshardPlan(
            send_ops=[_make_transfer_op("weight", 1, True, s, s, task_id=0)], recv_ops=[]
        )

        service = MockCopyService()
        _run(plan, src_module, None, service)

    def test_destination_only_rank(self):
        """Destination-only rank: src_module=None, has dst_module. Should only submit recvs."""
        dst_data = torch.zeros(4, 8, device="cuda")
        dst_module = _make_module_with_params({"weight": dst_data.clone()})

        s = _full_slice(2)
        plan = ReshardPlan(
            send_ops=[], recv_ops=[_make_transfer_op("weight", 0, False, s, s, task_id=0)]
        )

        service = MockCopyService()
        _run(plan, None, dst_module, service)

    def test_idle_rank(self):
        """Idle rank: both src_module and dst_module are None."""
        plan = ReshardPlan(send_ops=[], recv_ops=[])
        service = MockCopyService()
        _run(plan, None, None, service)


# ===========================================================================
# Transform path
# ===========================================================================


class TestTransformPath:
    """Test that the transform hooks are properly invoked."""

    def test_transform_prepare_send_called(self):
        """Transform's prepare_send should be called for matching params."""
        src_data = torch.randn(4, 8, device="cuda")
        src_module = _make_module_with_params({"weight": src_data.clone()})

        transform = MagicMock(spec=ReshardTransform)
        transform.should_transform.return_value = True
        transform.prepare_send.return_value = [torch.randn(4, 8, device="cuda")]

        s = _full_slice(2)
        plan = ReshardPlan(
            send_ops=[_make_transfer_op("weight", 1, True, s, s, task_id=0)], recv_ops=[]
        )

        service = MockCopyService()
        _run(plan, src_module, None, service, transform=transform)
        transform.prepare_send.assert_called_once()

    def test_transform_prepare_recv_and_finalize(self):
        """Transform's prepare_recv and finalize_recv should be called for matching params."""
        dst_data = torch.zeros(4, 8, device="cuda")
        dst_module = _make_module_with_params({"weight": dst_data.clone()})

        recv_buf = torch.randn(4, 8, device="cuda")
        transform = MagicMock(spec=ReshardTransform)
        transform.should_transform.return_value = True
        transform.prepare_recv.return_value = [recv_buf]

        s = _full_slice(2)
        plan = ReshardPlan(
            send_ops=[], recv_ops=[_make_transfer_op("weight", 0, False, s, s, task_id=0)]
        )

        service = MockCopyService()
        _run(plan, None, dst_module, service, transform=transform)
        transform.prepare_recv.assert_called_once()
        transform.finalize_recv.assert_called_once()

    def test_transform_not_called_for_non_matching(self):
        """Transform should NOT be called for params where should_transform returns False."""
        src_data = torch.randn(4, 8, device="cuda")
        src_module = _make_module_with_params({"weight": src_data.clone()})

        transform = MagicMock(spec=ReshardTransform)
        transform.should_transform.return_value = False

        s = _full_slice(2)
        plan = ReshardPlan(
            send_ops=[_make_transfer_op("weight", 1, True, s, s, task_id=0)], recv_ops=[]
        )

        service = MockCopyService()
        _run(plan, src_module, None, service, transform=transform)
        transform.prepare_send.assert_not_called()


# ===========================================================================
# Edge cases
# ===========================================================================


class TestEdgeCases:
    """Test edge cases in execute_reshard_plan."""

    def test_service_can_skip_process_group_barrier(self):
        """A self-synchronizing backend does not use the executor's barrier."""
        Utils.initialize_distributed()
        service = MockCopyService()
        service.requires_process_group_barrier = False

        with patch("megatron.core.resharding.execution.dist.barrier") as barrier:
            execute_reshard_plan(ReshardPlan(send_ops=[], recv_ops=[]), None, None, service)

        barrier.assert_not_called()

    def test_empty_plan(self):
        """Empty plan (no ops) should complete without error."""
        plan = ReshardPlan(send_ops=[], recv_ops=[])
        service = MockCopyService()
        _run(plan, None, None, service)

    def test_native_service_bypasses_slice_submission(self):
        src_module = _make_module_with_params({"weight": torch.ones(2, device="cuda")})
        dst_module = _make_module_with_params({"weight": torch.zeros(2, device="cuda")})
        full_slice = _full_slice(1)
        plan = ReshardPlan(
            send_ops=[_make_transfer_op("weight", 1, True, full_slice, full_slice, task_id=0)],
            recv_ops=[_make_transfer_op("weight", 0, False, full_slice, full_slice, task_id=0)],
        )
        service = NativeMockCopyService()

        _run(plan, src_module, dst_module, service)

        assert len(service.native_calls) == 1
        assert service.sends == []
        assert service.recvs == []

    def test_missing_param_in_src(self):
        """Send op referencing nonexistent param should be silently skipped."""
        src_module = _make_module_with_params({"other": torch.randn(4, 8, device="cuda")})

        s = _full_slice(2)
        plan = ReshardPlan(
            send_ops=[_make_transfer_op("weight", 1, True, s, s, task_id=0)], recv_ops=[]
        )

        service = MockCopyService()
        _run(plan, src_module, None, service)

    def test_missing_param_in_dst(self):
        """Recv op referencing nonexistent param should be silently skipped."""
        dst_module = _make_module_with_params({"other": torch.zeros(4, 8, device="cuda")})

        s = _full_slice(2)
        plan = ReshardPlan(
            send_ops=[], recv_ops=[_make_transfer_op("weight", 0, False, s, s, task_id=0)]
        )

        service = MockCopyService()
        _run(plan, None, dst_module, service)


class TestTransferWindow:
    """Strict batch-local execution without module caches or per-window plan resets."""

    @staticmethod
    def _ops(slices):
        return (
            [_make_transfer_op("weight", 0, True, slices, slices, 0)],
            [_make_transfer_op("weight", 0, False, slices, slices, 0)],
        )

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
    def test_partial_windows_and_exact_aggregate_scratch(self, dtype):
        src = torch.arange(24, device="cuda", dtype=dtype).reshape(4, 6)
        dst = torch.zeros_like(src)
        service = MockCopyService()
        full_plan = ReshardPlan([], [], total_tasks=1000)
        service.set_plan(full_plan)
        for start in (0, 3):
            sends, recvs = self._ops((slice(None), slice(start, start + 3)))
            expected = 2 * 4 * 3 * src.element_size()
            assert (
                transfer_window_scratch_bytes(
                    sends, recvs, src_bindings={"weight": src}, dst_bindings={"weight": dst}
                )
                == expected
            )
            assert (
                execute_transfer_window(
                    sends,
                    recvs,
                    src_bindings={"weight": src},
                    dst_bindings={"weight": dst},
                    service=service,
                    max_scratch_bytes=expected,
                )
                == expected
            )
            assert service.plan is full_plan
        assert torch.equal(src, dst)
        assert service.runs == [([0], [0]), ([0], [0])]

    @pytest.mark.parametrize("role", ["source", "receiver", "idle"])
    def test_one_sided_and_idle_ranks_enter_service(self, role):
        tensor = torch.zeros(4, device="cuda")
        sends, recvs = self._ops((slice(None),))
        service = MockCopyService()
        execute_transfer_window(
            sends if role == "source" else [],
            recvs if role == "receiver" else [],
            src_bindings={"weight": tensor} if role == "source" else {},
            dst_bindings={"weight": tensor} if role == "receiver" else {},
            service=service,
            max_scratch_bytes=0,
        )
        assert len(service.runs) == 1

    def test_cap_rejection_precedes_submission(self):
        src = torch.ones(4, 6, device="cuda")
        dst = torch.zeros_like(src)
        sends, recvs = self._ops((slice(None), slice(0, 3)))
        service = MockCopyService()
        with pytest.raises(ValueError, match="scratch.*exceeds"):
            execute_transfer_window(
                sends,
                recvs,
                src_bindings={"weight": src},
                dst_bindings={"weight": dst},
                service=service,
                max_scratch_bytes=95,
            )
        assert not service.sends and not service.recvs and not service.runs

    @pytest.mark.parametrize("side", ["source", "receiver"])
    def test_missing_binding_is_an_error(self, side):
        sends, recvs = self._ops((slice(None),))
        service = MockCopyService()
        with pytest.raises(ValueError, match="Missing transfer binding"):
            execute_transfer_window(
                sends if side == "source" else [],
                recvs if side == "receiver" else [],
                src_bindings={},
                dst_bindings={},
                service=service,
            )
        assert not service.runs

    @pytest.mark.parametrize("dtype", [torch.float16, torch.float64, torch.int32])
    def test_unsupported_dtype(self, dtype):
        sends, _ = self._ops((slice(None),))
        with pytest.raises(ValueError, match="ordinary CUDA BF16/FP32"):
            execute_transfer_window(
                sends,
                [],
                src_bindings={"weight": torch.ones(4, device="cuda", dtype=dtype)},
                dst_bindings={},
                service=MockCopyService(),
            )

    @pytest.mark.parametrize(
        "slices",
        [(slice(0, 5),), (slice(-1, 2),), (slice(1, 1),), (slice(None, None, 2),), (), (0,)],
    )
    def test_invalid_slices(self, slices):
        sends, _ = self._ops(slices)
        with pytest.raises(ValueError, match="slice"):
            execute_transfer_window(
                sends,
                [],
                src_bindings={"weight": torch.ones(4, device="cuda")},
                dst_bindings={},
                service=MockCopyService(),
            )

    def test_overlapping_writes_and_aliases_rejected(self):
        dst = torch.zeros(8, device="cuda")
        recvs = [
            _make_transfer_op("weight", 0, False, (slice(0, 4),), (slice(0, 4),), 0),
            _make_transfer_op("weight", 0, False, (slice(3, 7),), (slice(0, 4),), 1),
        ]
        for bindings in ({"weight": dst}, {"weight": dst, "alias": dst[2:]}):
            with pytest.raises(ValueError, match="Overlapping destination"):
                execute_transfer_window(
                    [], recvs, src_bindings={}, dst_bindings=bindings, service=MockCopyService()
                )
            recvs[1] = _make_transfer_op("alias", 0, False, (slice(0, 4),), (slice(0, 4),), 1)

    def test_nonoverlapping_rectangles_in_same_window(self):
        dst = torch.zeros(4, 6, device="cuda")
        recvs = [
            _make_transfer_op(
                "weight",
                0,
                False,
                (slice(None), slice(i, i + 3)),
                (slice(None), slice(i, i + 3)),
                i,
            )
            for i in (0, 3)
        ]
        assert (
            transfer_window_scratch_bytes([], recvs, src_bindings={}, dst_bindings={"weight": dst})
            == dst.numel() * dst.element_size()
        )

    def test_local_dtype_mismatch_and_in_place_rejected(self):
        src = torch.ones(4, device="cuda")
        sends, recvs = self._ops((slice(None),))
        for dst, message in [(src.bfloat16(), "dtype mismatch"), (src, "disjoint")]:
            with pytest.raises(ValueError, match=message):
                execute_transfer_window(
                    sends,
                    recvs,
                    src_bindings={"weight": src},
                    dst_bindings={"weight": dst},
                    service=MockCopyService(),
                )

    def test_peer_shape_and_overlapping_binding_rejected(self):
        src = torch.ones(4, device="cuda")
        sends, _ = self._ops((slice(None),))
        sends[0].peer_slice = (slice(0, 3),)
        with pytest.raises(ValueError, match="Peer slice shape"):
            transfer_window_scratch_bytes(sends, [], src_bindings={"weight": src}, dst_bindings={})
        sends[0].peer_slice = (slice(None),)
        with pytest.raises(ValueError, match="overlapping storage"):
            transfer_window_scratch_bytes(
                sends, [], src_bindings={"weight": src[:1].expand(4)}, dst_bindings={}
            )

    def test_quantized_binding_rejected(self):
        # Native torch quantization is CPU-only; rejection must happen before
        # any submission or attempted staging/dequantization.
        quantized = torch.quantize_per_tensor(torch.ones(4), 0.1, 0, torch.qint8)
        sends, _ = self._ops((slice(None),))
        with pytest.raises(ValueError, match="ordinary CUDA BF16/FP32"):
            transfer_window_scratch_bytes(
                sends, [], src_bindings={"weight": quantized}, dst_bindings={}
            )

    def test_native_local_copy_completion(self):
        from megatron.core.resharding.copy_services.nccl_copy_service import NCCLCopyService

        Utils.initialize_distributed()
        rank = torch.distributed.get_rank()
        src = torch.arange(24, device="cuda", dtype=torch.float32).reshape(4, 6).t()
        dst = torch.zeros_like(src)
        sends, recvs = self._ops(_full_slice(2))
        sends[0].peer_rank = recvs[0].peer_rank = rank
        service = NCCLCopyService()
        service.set_plan(ReshardPlan(sends, recvs, total_tasks=torch.distributed.get_world_size()))
        execute_transfer_window(
            sends,
            recvs,
            src_bindings={"weight": src},
            dst_bindings={"weight": dst},
            service=service,
        )
        # This is the caller's destructive-retirement boundary, not executor policy.
        torch.cuda.synchronize()
        assert torch.equal(src, dst)

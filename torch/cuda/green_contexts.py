from __future__ import annotations

import functools
import sys
import warnings
from typing import Any

import torch
from torch.cuda._utils import (
    _check_cuda_bindings,
    _cuda_bindings_driver,
    _cuda_bindings_runtime,
    _HAS_CUDA_BINDINGS,
)


__all__ = [
    "GreenContext",
]


# allows avoiding the pyfmt / pyrefly dance through strings
def _get_cuda_object(api: str, is_driver: bool) -> Any:
    mod = _cuda_bindings_driver if is_driver else _cuda_bindings_runtime
    parts = api.split(".")
    obj = functools.reduce(
        lambda res, attr: None if res is None else getattr(res, attr, None), parts, mod
    )
    if obj is None:
        kind = "driver" if is_driver else "runtime"
        raise RuntimeError(f"Invalid CUDA {kind} API: {api}")
    return obj


def _get_cuda_drv_obj(api: str) -> Any:
    return _get_cuda_object(api, True)


def _get_cuda_rt_obj(api: str) -> Any:
    return _get_cuda_object(api, False)


def _call_cuda_api(api: str, is_driver: bool, *args, **kwargs) -> Any:
    fn = _get_cuda_object(api, is_driver)
    return _check_cuda_bindings(fn(*args, **kwargs))


def _call_cuda_drv(api: str, *args, **kwargs) -> Any:
    return _call_cuda_api(api, True, *args, **kwargs)


def _call_cuda_rt(api: str, *args, **kwargs) -> Any:
    return _call_cuda_api(api, False, *args, **kwargs)


def _runtime_version() -> tuple[int, int]:
    if torch.version.cuda is None:
        return (0, 0)
    cuda_version = str(torch.version.cuda).split(".")
    if len(cuda_version) < 2:
        return (0, 0)
    return (int(cuda_version[0]), int(cuda_version[1]))


def _get_support() -> tuple[bool, str]:
    if torch.version.cuda is None or torch.version.hip is not None:
        return False, "Green Context is only supported on Nvidia CUDA"
    if sys.platform == "win32":
        return False, "Green Context is not supported on Windows"
    if not _HAS_CUDA_BINDINGS:
        return False, "GreenContext requires the cuda.bindings package"
    if _runtime_version() < (12, 8):
        return False, "Green Context is only supported on CUDA 12.8+"
    try:
        driver_version = _call_cuda_drv("cuDriverGetVersion")
    except RuntimeError:
        driver_version = 0
    if driver_version < 12080:
        return False, "Green Context requires user mode driver 12.8+"
    return True, ""


SUPPORTED, NOT_SUPPORTED_REASON = _get_support()


_STREAMS_PER_GREEN_CONTEXT_POOL = 32

_WORKQUEUE_SCOPE_VALUES = {
    "device_ctx": 0,
    "balanced": 1,
}


def _ensure_supported() -> None:
    if not SUPPORTED:
        raise RuntimeError(NOT_SUPPORTED_REASON)


def _ensure_driver_version(version: int, message: str) -> None:
    if _call_cuda_drv("cuDriverGetVersion") < version:
        raise RuntimeError(message)


def _ensure_workqueue_supported() -> None:
    if _runtime_version() < (13, 1):
        raise RuntimeError(
            "Workqueue configuration for green contexts requires CUDA 13.1+!"
        )
    _ensure_driver_version(13010, "cuda driver too old to use workqueue configuration!")


def _parse_workqueue_scope(workqueue_scope: str | None) -> int | None:
    if workqueue_scope is None:
        return None
    if workqueue_scope not in _WORKQUEUE_SCOPE_VALUES:
        raise ValueError(
            "workqueue_scope must be 'device_ctx' or 'balanced', "
            f"got '{workqueue_scope}'"
        )
    return _WORKQUEUE_SCOPE_VALUES[workqueue_scope]


class GreenContext:
    r"""Wrapper around a CUDA green context.

    .. warning::
       This API is in beta and may change in future releases.
    """

    def __init__(
        self,
        *,
        num_sms: int | None = None,
        workqueue_scope: str | None = None,
        workqueue_concurrency_limit: int | None = None,
        device_id: int | None = None,
    ) -> None:
        r"""Create a CUDA green context.

        At least one of ``num_sms`` or ``workqueue_scope`` must be specified.
        Both can be combined to partition SMs and configure workqueues in the
        same green context.

        Arguments:
            num_sms (int, optional): The number of SMs to use in the green
                context. When ``None``, SMs are not partitioned.
            workqueue_scope (str, optional): Workqueue sharing scope. One of
                ``"device_ctx"`` (shared across all contexts, default driver
                behavior) or ``"balanced"`` (non-overlapping workqueues with
                other balanced green contexts). When ``None``, no workqueue
                configuration is applied.
            workqueue_concurrency_limit (int, optional): Maximum number of
                concurrent stream-ordered workloads for the workqueue. Requires
                ``workqueue_scope`` to be set.
            device_id (int, optional): The device index of green context.
                When ``None``, the current device is used.
        """
        self._device_id = None
        self._green_ctx = None
        self._context = None
        _ensure_supported()

        scope_value = _parse_workqueue_scope(workqueue_scope)
        if scope_value is not None:
            _ensure_workqueue_supported()

        if num_sms is None and scope_value is None:
            raise RuntimeError(
                "At least one of num_sms or workqueue_scope must be specified"
            )
        if workqueue_concurrency_limit is not None and scope_value is None:
            raise RuntimeError(
                "workqueue_concurrency_limit requires workqueue_scope to be set"
            )

        if device_id is None:
            device_id = torch.cuda.current_device()

        current_ctx = _call_cuda_drv("cuCtxGetCurrent")

        if int(current_ctx) == 0:
            warnings.warn(
                "Attempted to create a green context but there was no primary "
                "context! Creating a primary context...",
                stacklevel=2,
            )
            _call_cuda_rt("cudaFree", 0)

        device = _call_cuda_drv("cuDeviceGet", device_id)
        resources = []

        if num_sms is not None:
            sm_resource = _call_cuda_drv(
                "cuDeviceGetDevResource",
                device,
                _get_cuda_drv_obj("CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM"),
            )
            if num_sms <= 0 or num_sms > sm_resource.sm.smCount:
                raise RuntimeError(
                    "Invalid number of SMs requested for green context: "
                    f"{num_sms} (device has {sm_resource.sm.smCount} SMs)"
                )
            split_result, nb_groups, _remaining = _call_cuda_drv(
                "cuDevSmResourceSplitByCount", 1, sm_resource, 0, num_sms
            )
            if nb_groups != 1:
                raise RuntimeError("Failed to create single SM resource group")
            resources.append(split_result[0])

        if scope_value is not None:
            wq_resource = _call_cuda_drv(
                "cuDeviceGetDevResource",
                device,
                _get_cuda_drv_obj(
                    "CUdevResourceType.CU_DEV_RESOURCE_TYPE_WORKQUEUE_CONFIG"
                ),
            )
            wq_resource.wqConfig.sharingScope = scope_value
            if workqueue_concurrency_limit is not None:
                wq_resource.wqConfig.wqConcurrencyLimit = workqueue_concurrency_limit
            resources.append(wq_resource)

        desc = _call_cuda_drv("cuDevResourceGenerateDesc", resources, len(resources))
        green_ctx = _call_cuda_drv(
            "cuGreenCtxCreate",
            desc,
            device,
            _get_cuda_drv_obj("CUgreenCtxCreate_flags.CU_GREEN_CTX_DEFAULT_STREAM"),
        )
        try:
            context = _call_cuda_drv("cuCtxFromGreenCtx", green_ctx)
            if int(context) == 0:
                raise RuntimeError("Green ctx conversion to regular ctx failed!")
        except Exception:
            _call_cuda_drv("cuGreenCtxDestroy", green_ctx)
            raise

        self._init_from_cuda_objects(device_id, green_ctx, context)

    def __del__(self) -> None:
        green_ctx = getattr(self, "_green_ctx", None)
        if green_ctx is None:
            return

        # attempt to destroy streams related to this green context
        # we ignore errors to avoid leaking exceptions during __del__
        end = min(_STREAMS_PER_GREEN_CONTEXT_POOL, self._curr_stream_idx + 1)
        for idx in reversed(range(end)):
            try:
                _call_cuda_drv("cuStreamDestroy", self._green_ctx_streams[idx])
            except RuntimeError as e:
                warnings.warn(
                    f"Error while destroying green context stream at idx {idx} "
                    f"for green context {green_ctx}: {e}"
                )
        self._green_ctx = None
        try:
            _call_cuda_drv("cuGreenCtxDestroy", green_ctx)
        except RuntimeError as e:
            warnings.warn(f"Error while destroying green context {green_ctx}: {e}")

    def _init_from_cuda_objects(self, device_id: int, green_ctx, context) -> None:
        self._device_id = device_id
        self._green_ctx = green_ctx
        self._context = context
        self._parent_stream: torch.cuda.Stream | None = None
        self._green_ctx_streams: list[Any | None] = [
            None
        ] * _STREAMS_PER_GREEN_CONTEXT_POOL
        self._curr_stream_idx = -1

    @staticmethod
    def create(
        *,
        num_sms: int | None = None,
        workqueue_scope: str | None = None,
        workqueue_concurrency_limit: int | None = None,
        device_id: int | None = None,
    ) -> GreenContext:
        r"""Create a CUDA green context.

        Kept for compatibility, see `GreenContext` constructor.
        """
        return GreenContext(
            num_sms=num_sms,
            workqueue_scope=workqueue_scope,
            workqueue_concurrency_limit=workqueue_concurrency_limit,
            device_id=device_id,
        )

    @staticmethod
    def max_workqueue_concurrency(device_id: int | None = None) -> int:
        r"""Return the maximum workqueue concurrency limit for the device.

        This queries the device for the default number of concurrent
        stream-ordered workloads supported by workqueue configuration
        resources.

        Arguments:
            device_id (int, optional): The device index to query. When
                ``None``, the current device is used.
        """
        _ensure_supported()
        _ensure_workqueue_supported()
        if device_id is None:
            device_id = torch.cuda.current_device()
        device = _call_cuda_drv("cuDeviceGet", device_id)
        wq_resource = _call_cuda_drv(
            "cuDeviceGetDevResource",
            device,
            _get_cuda_drv_obj(
                "CUdevResourceType.CU_DEV_RESOURCE_TYPE_WORKQUEUE_CONFIG"
            ),
        )
        return wq_resource.wqConfig.wqConcurrencyLimit

    def _ensure_alive(self) -> None:
        if self._green_ctx is None or self._context is None:
            raise RuntimeError("GreenContext has been destroyed")

    def set_context(self) -> None:
        r"""Make the green context the current context."""
        self._ensure_alive()
        if self._parent_stream is not None:
            raise RuntimeError("set_context called twice before pop_context")
        current_stream = torch.cuda.current_stream()
        self._parent_stream = current_stream

        event = torch.cuda.Event()
        event.record(current_stream)

        current_ctx = _call_cuda_drv("cuCtxGetCurrent")
        if int(current_ctx) == 0:
            _call_cuda_drv("cuCtxSetCurrent", self._context)
        else:
            _call_cuda_drv("cuCtxPushCurrent", self._context)

        green_ctx_stream = torch.cuda.default_stream(self._device_id)
        event.wait(green_ctx_stream)
        torch.cuda.set_stream(green_ctx_stream)

    def pop_context(self) -> None:
        r"""Assuming the green context is the current context, pop it from the
        context stack and restore the previous context.
        """
        try:
            self._ensure_alive()
            if self._parent_stream is None:
                raise RuntimeError("pop_context called without matching set_context")

            event = torch.cuda.Event()
            event.record(torch.cuda.current_stream())

            popped = _call_cuda_drv("cuCtxPopCurrent")
            if int(popped) != int(self._context):  # pyrefly: ignore [bad-argument-type]
                raise RuntimeError("expected popped context to be the current ctx")

            event.wait(self._parent_stream)
            torch.cuda.set_stream(self._parent_stream)
        finally:
            self._parent_stream = None

    def Stream(self) -> torch.cuda.Stream:
        r"""Return the CUDA Stream used by the green context."""
        self._ensure_alive()
        curr_idx = self._curr_stream_idx + 1
        idx = curr_idx % _STREAMS_PER_GREEN_CONTEXT_POOL
        if curr_idx < _STREAMS_PER_GREEN_CONTEXT_POOL:
            green_ctx_stream = _call_cuda_drv(
                "cuGreenCtxStreamCreate",
                self._green_ctx,
                _get_cuda_drv_obj("CUstream_flags.CU_STREAM_NON_BLOCKING"),
                0,
            )
            self._green_ctx_streams[idx] = green_ctx_stream
        else:
            green_ctx_stream = self._green_ctx_streams[idx]
        self._curr_stream_idx = curr_idx
        # pyrefly: ignore [bad-argument-type]
        return torch.cuda.ExternalStream(int(green_ctx_stream), self._device_id)

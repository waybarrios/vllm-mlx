# SPDX-License-Identifier: Apache-2.0
"""
Engine Core for vllm-mlx continuous batching.

This module provides the EngineCore class that coordinates:
- Model loading and management
- Request scheduling via Scheduler
- Async request processing
- Output streaming

The design follows vLLM's engine architecture adapted for MLX.
"""

import asyncio
import logging
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import (
    cast,
    Any,
    AsyncIterator,
    Callable,
    Dict,
    List,
    Optional,
    Tuple,
    Union,
)

import mlx.core as mx

from .request import Request, RequestOutput, SamplingParams
from .scheduler import Scheduler, SchedulerConfig
from .engine.base import run_blocking_startup_work, suspend_cancellation
from .output_collector import RequestOutputCollector, RequestStreamState
from .model_registry import get_registry
from .mlx_streams import (
    GenerationStreamBinding,
    bind_generation_streams,
    capture_generation_streams,
)

logger = logging.getLogger(__name__)


def _is_stream_thread_error(error: Exception) -> bool:
    """True when MLX reports stream ownership mismatch across threads."""
    message = str(error)
    return "no Stream(" in message or "no Stream(gpu" in message


def _clear_request_event(request_event: Optional[asyncio.Event]) -> None:
    if request_event is not None:
        request_event.clear()


def _set_request_event(request_event: Optional[asyncio.Event]) -> None:
    if request_event is not None:
        request_event.set()


async def _wait_for_idle_or_request(
    request_event: Optional[asyncio.Event], timeout: float
) -> None:
    if timeout <= 0:
        await asyncio.sleep(0)
        return

    if request_event is None:
        await asyncio.sleep(timeout)
        return

    try:
        await asyncio.wait_for(request_event.wait(), timeout=timeout)
    except asyncio.TimeoutError:
        pass
    finally:
        request_event.clear()


@dataclass
class EngineConfig:
    """Configuration for the engine."""

    model_name: str = ""
    scheduler_config: Optional[SchedulerConfig] = None
    step_interval: float = 0.1  # Idle wait when the scheduler is empty
    stream_interval: int = 1  # Tokens to batch before streaming (1=every token)
    gpu_memory_utilization: float = 0.90  # Fraction of device memory for allocation


class EngineCore:
    """
    Core engine for vllm-mlx inference with continuous batching.

    This engine runs the generation loop and manages request lifecycle.
    It provides both sync and async interfaces for request handling.
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        config: Optional[EngineConfig] = None,
        engine_id: Optional[str] = None,
        force_model_ownership: bool = True,
        generation_worker: Optional[ThreadPoolExecutor] = None,
    ):
        """
        Initialize the engine.

        Args:
            model: The MLX model
            tokenizer: The tokenizer
            config: Engine configuration
            engine_id: Optional unique ID for this engine (auto-generated if None)
            force_model_ownership: If True (default), forcibly take model ownership
                                   from any existing engine. If False, raises
                                   ModelOwnershipError if model is in use.
            generation_worker: Single thread that already owns the model. MLX
                               buffers carry the stream of the thread that built
                               them, so stepping has to happen where the model
                               was loaded. Callers that load on their own pinned
                               thread pass it here; otherwise the engine makes
                               its own, which only works if the model was loaded
                               on that same thread.
        """
        self.model = model
        self.tokenizer = tokenizer
        self.config = config or EngineConfig()
        self._external_generation_worker = generation_worker
        # The worker and its thread id, kept as one value so that another
        # thread never sees one without the other.
        self._active_generation_worker: Optional[Tuple[ThreadPoolExecutor, int]] = None
        self._engine_id = engine_id or str(uuid.uuid4())
        self._owns_model = False
        self._closed = False

        # Acquire model ownership
        registry = get_registry()
        registry.acquire(
            model=model,
            engine=self,
            engine_id=self._engine_id,
            force=force_model_ownership,
        )
        self._owns_model = True

        # Create scheduler
        scheduler_config = self.config.scheduler_config or SchedulerConfig()
        self.scheduler = Scheduler(
            model=model,
            tokenizer=tokenizer,
            config=scheduler_config,
        )

        # Output collectors for low-latency streaming (vLLM pattern)
        self._output_collectors: Dict[str, RequestOutputCollector] = {}
        self._stream_states: Dict[str, RequestStreamState] = {}
        self._finished_events: Dict[str, asyncio.Event] = {}

        # Engine state
        self._running = False
        self._task: Optional[asyncio.Task] = None
        self._request_event: Optional[asyncio.Event] = None
        self._start_time: Optional[float] = None
        self._steps_executed = 0

        logger.debug(f"Engine {self._engine_id} initialized")

    async def start(self) -> None:
        """Start the engine loop."""
        if self._running:
            return

        ensure_ssd_tier = getattr(self.scheduler, "ensure_ssd_tier", None)
        if ensure_ssd_tier is not None:
            await asyncio.to_thread(ensure_ssd_tier)

        self._running = True
        self._request_event = asyncio.Event()
        self._start_time = time.time()
        self._task = asyncio.create_task(self._engine_loop())
        logger.info("Engine started")

    async def stop(self) -> None:
        """Stop the engine loop."""
        self._running = False
        try:
            if self._task:
                self._task.cancel()
                try:
                    await self._task
                except asyncio.CancelledError:
                    pass
        finally:
            self._task = None
            # Safety nets for a loop that never started or whose cleanup
            # raised. Both operations are idempotent.
            with suspend_cancellation():
                try:
                    worker = getattr(self, "_external_generation_worker", None)
                    if worker is None:
                        self.scheduler._close_batch_generator()
                    else:
                        await run_blocking_startup_work(
                            self.scheduler._close_batch_generator,
                            executor=worker,
                        )
                finally:
                    await asyncio.to_thread(self.scheduler.close_ssd_tier)
        logger.info("Engine stopped")

    def is_running(self) -> bool:
        """Check if engine is running."""
        return self._running

    def is_healthy(self) -> bool:
        """True unless the engine loop task exited without stop() being called.

        The loop itself only breaks out on cancellation (stop()) since its
        inner per-step try/except swallows ordinary exceptions and keeps
        looping, so a done-but-not-stopped task means something fatal
        escaped the loop's own cleanup (e.g. the finally block) rather than
        a clean shutdown.
        """
        if not self._running:
            return True
        task = self._task
        return task is None or not task.done()

    async def _engine_loop(self) -> None:
        """Main engine loop.

        scheduler.step runs on one dedicated worker thread, and that thread has
        to be the one that loaded the model: MLX streams exist only in their
        creating thread, and BatchGenerator captures ``generation_stream`` into
        ``self._stream`` when it is built. Callers that load on a pinned thread
        pass it in as ``generation_worker``; without one this creates a thread
        of its own, which only matches if the model was loaded there too.
        """

        loop = asyncio.get_running_loop()
        # getattr, not attribute access: tests and older callers build
        # EngineCore without going through __init__.
        external_worker = getattr(self, "_external_generation_worker", None)
        owns_worker = external_worker is None
        worker = external_worker or ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="engine-core"
        )
        worker_stream_bound = False
        worker_stream_binding: GenerationStreamBinding | None = None
        model_thread_stream_bound = False
        use_worker_thread = True
        stream_thread_fallback_used = False

        def _bind_worker_streams_once() -> None:
            nonlocal worker_stream_bound, worker_stream_binding
            if not worker_stream_bound:
                if owns_worker:
                    with capture_generation_streams() as worker_stream_binding:
                        bind_generation_streams()
                else:
                    bind_generation_streams()
                worker_stream_bound = True

        def _bind_model_streams_once() -> None:
            nonlocal model_thread_stream_bound
            if not model_thread_stream_bound:
                bind_generation_streams()
                model_thread_stream_bound = True

        def _step_on_worker():
            _bind_worker_streams_once()
            output = self.scheduler.step()
            self._steps_executed += 1

            if self._steps_executed % _memory_check_interval == 0:
                try:
                    active_mem = mx.get_active_memory()
                    if active_mem > _memory_pressure_threshold:
                        mx.clear_cache()
                        logger.warning(
                            f"[Memory pressure] {active_mem / 1e9:.1f}GB > "
                            f"{_memory_pressure_threshold / 1e9:.0f}GB threshold, "
                            f"forced cache clear"
                        )
                except Exception:
                    pass

            return output

        def _step_on_model_thread():
            _bind_model_streams_once()
            output = self.scheduler.step()
            self._steps_executed += 1

            if self._steps_executed % _memory_check_interval == 0:
                try:
                    active_mem = mx.get_active_memory()
                    if active_mem > _memory_pressure_threshold:
                        mx.clear_cache()
                        logger.warning(
                            f"[Memory pressure] {active_mem / 1e9:.1f}GB > "
                            f"{_memory_pressure_threshold / 1e9:.0f}GB threshold, "
                            f"forced cache clear"
                        )
                except Exception:
                    pass

            return output

        def _recover_stream_thread_error_on_worker() -> None:
            _bind_worker_streams_once()
            self.scheduler._recover_from_cache_error()
            self.scheduler._reschedule_running_requests()

        def _clear_cache_on_worker() -> None:
            _bind_worker_streams_once()
            mx.clear_cache()

        def _close_batch_generator_on_worker() -> None:
            _bind_worker_streams_once()
            self.scheduler._close_batch_generator()

        stream_interval = self.config.stream_interval
        step_interval = self.config.step_interval
        use_simple_streaming = stream_interval == 1

        # Emergency memory pressure threshold — dynamic based on gpu_memory_utilization
        _gpu_mem_util = self.config.gpu_memory_utilization
        try:
            # MLX reports memory_size as an integer byte count.
            _device_mem = cast(
                int, mx.device_info().get("memory_size", 200 * 1024 * 1024 * 1024)
            )
            _memory_pressure_threshold = int(
                _device_mem * min(_gpu_mem_util + 0.05, 0.99)
            )
        except Exception:
            _memory_pressure_threshold = 200 * 1024 * 1024 * 1024
        _memory_check_interval = 64

        try:
            worker_thread_id = await loop.run_in_executor(worker, threading.get_ident)
            self._active_generation_worker = (worker, worker_thread_id)
            while self._running:
                try:
                    if self.scheduler.has_requests():
                        _clear_request_event(getattr(self, "_request_event", None))
                        if use_worker_thread:
                            try:
                                output = await loop.run_in_executor(
                                    worker, _step_on_worker
                                )
                            except Exception as e:
                                # Only an internally created worker may be
                                # abandoned. A supplied worker owns the model.
                                if (
                                    _is_stream_thread_error(e)
                                    and owns_worker
                                    and not stream_thread_fallback_used
                                ):
                                    await loop.run_in_executor(
                                        worker, _recover_stream_thread_error_on_worker
                                    )
                                    use_worker_thread = False
                                    self._active_generation_worker = None
                                    stream_thread_fallback_used = True
                                    _bind_model_streams_once()
                                    logger.warning(
                                        "Detected MLX stream/thread mismatch on worker "
                                        "step; switched this engine to model-thread stepping"
                                    )
                                    continue
                                raise
                        else:
                            output = _step_on_model_thread()
                        # Yield to event loop after each step.
                        await asyncio.sleep(0)

                        # Fast path: distribute outputs to collectors
                        outputs = output.outputs
                        if outputs:
                            collectors = self._output_collectors
                            states = self._stream_states
                            events = self._finished_events

                            for req_output in outputs:
                                rid = req_output.request_id
                                collector = collectors.get(rid)

                                if collector is not None:
                                    # Optimized: skip stream_interval check when interval=1
                                    if use_simple_streaming:
                                        collector.put(req_output)
                                    else:
                                        # Always put so the collector accumulates
                                        # every step's new_text; only *release*
                                        # (notify) on the interval boundary or on
                                        # finish. Gating the put instead would drop
                                        # the in-between tokens' text entirely.
                                        state = states.get(rid)
                                        send = (
                                            state.should_send(
                                                req_output.completion_tokens,
                                                req_output.finished,
                                            )
                                            if state
                                            else True
                                        )
                                        collector.put(req_output, notify=send)
                                        if send and state:
                                            state.mark_sent(
                                                req_output.completion_tokens
                                            )

                                if req_output.finished:
                                    event = events.get(rid)
                                    if event:
                                        event.set()

                            # Free Metal buffers after distributing finished outputs
                            if output.finished_request_ids:
                                if use_worker_thread:
                                    await loop.run_in_executor(
                                        worker, _clear_cache_on_worker
                                    )
                                else:
                                    mx.clear_cache()

                            # Always yield to prevent event loop starvation.
                            # Without this, orphaned requests (client disconnected but
                            # request still in scheduler) block the entire event loop,
                            # making the server unresponsive to all HTTP requests.
                            await asyncio.sleep(0)
                    else:
                        # No work; wait longer than the active loop but wake
                        # immediately when add_request signals new work.
                        await _wait_for_idle_or_request(
                            getattr(self, "_request_event", None), step_interval
                        )

                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    import traceback

                    logger.error(f"Engine loop error: {e}\n{traceback.format_exc()}")
                    await asyncio.sleep(0.1)
        finally:
            try:
                if use_worker_thread:
                    await loop.run_in_executor(worker, _close_batch_generator_on_worker)
                else:
                    self.scheduler._close_batch_generator()
            finally:
                # Close the SSD writer before joining the worker so any
                # queued spills flush while the engine is still alive.
                try:
                    await asyncio.to_thread(self.scheduler.close_ssd_tier)
                finally:
                    # Only tear down a worker this loop created. A caller-supplied
                    # one owns the loaded model and outlives the engine loop.
                    if owns_worker:
                        worker.shutdown(wait=True)
                        if worker_stream_binding is not None:
                            worker_stream_binding.retire()
                    self._active_generation_worker = None

    async def add_request(
        self,
        prompt: Union[str, List[int]],
        sampling_params: Optional[SamplingParams] = None,
        request_id: Optional[str] = None,
        images: Optional[List[Any]] = None,
        videos: Optional[List[Any]] = None,
        prefix_boundary: int = 0,
    ) -> str:
        """
        Add a request for processing.

        Args:
            prompt: Input prompt (string or token IDs)
            sampling_params: Generation parameters
            request_id: Optional custom request ID
            images: Optional images for multimodal
            videos: Optional videos for multimodal
            prefix_boundary: Token count for shared prefix (for cache)

        Returns:
            The request ID
        """
        if request_id is None:
            request_id = str(uuid.uuid4())

        if sampling_params is None:
            sampling_params = SamplingParams()

        request = Request(
            request_id=request_id,
            prompt=prompt,
            sampling_params=sampling_params,
            images=images,
            videos=videos,
            prefix_boundary=prefix_boundary,
        )

        # Setup output collector with stream_interval from config
        self._output_collectors[request_id] = RequestOutputCollector(aggregate=True)
        self._stream_states[request_id] = RequestStreamState(
            stream_interval=self.config.stream_interval
        )
        self._finished_events[request_id] = asyncio.Event()

        # Prefix-cache lookup can reconstruct, trim, or dequantize MLX arrays.
        # Keep that work on the same thread that owns the text model. Standalone
        # EngineCore callers without a supplied worker retain inline admission.
        worker = getattr(self, "_external_generation_worker", None)
        try:
            if worker is None:
                self.scheduler.add_request(request)
            else:
                await run_blocking_startup_work(
                    lambda: self.scheduler.add_request(request), executor=worker
                )
        except asyncio.CancelledError:
            self.scheduler.abort_request(request_id)
            self._cleanup_request_tracking(request_id)
            _set_request_event(getattr(self, "_request_event", None))
            raise
        except BaseException:
            self.scheduler.abort_request(request_id)
            self._cleanup_request_tracking(request_id)
            _set_request_event(getattr(self, "_request_event", None))
            raise
        _set_request_event(getattr(self, "_request_event", None))

        return request_id

    async def abort_request(self, request_id: str) -> bool:
        """Abort a request."""
        result = self.scheduler.abort_request(request_id)
        self._cleanup_request_tracking(request_id)
        _set_request_event(getattr(self, "_request_event", None))
        return result

    def _cleanup_request_tracking(self, request_id: str) -> None:
        """Drop async output state without racing scheduler-owned cleanup."""
        collector = self._output_collectors.pop(request_id, None)
        if collector:
            collector.clear()
        self._stream_states.pop(request_id, None)
        self._finished_events.pop(request_id, None)

    def _cleanup_request(self, request_id: str) -> None:
        """Clean up request tracking after scheduler processing is complete."""
        self._cleanup_request_tracking(request_id)
        self.scheduler.remove_finished_request(request_id)

    async def stream_outputs(
        self,
        request_id: str,
        timeout: Optional[float] = None,
    ) -> AsyncIterator[RequestOutput]:
        """
        Stream outputs for a request with low-latency non-blocking pattern.

        Uses the vLLM pattern: get_nowait() or await get()
        This avoids unnecessary task switches when output is available.

        Args:
            request_id: The request ID
            timeout: Optional timeout in seconds

        Yields:
            RequestOutput objects as tokens are generated
        """
        import time as _time

        _t0 = _time.monotonic()
        _token_count = 0

        collector = self._output_collectors.get(request_id)
        if collector is None:
            logger.warning(
                f"[stream_outputs] {request_id[:12]} no collector found, returning immediately"
            )
            return

        logger.info(f"[stream_outputs] {request_id[:12]} START waiting for tokens")

        finished_normally = False
        try:
            while True:
                try:
                    if timeout:
                        output = collector.get_nowait()
                        if output is None:
                            output = await asyncio.wait_for(
                                collector.get(), timeout=timeout
                            )
                    else:
                        output = collector.get_nowait() or await collector.get()

                    _token_count += 1
                    if _token_count == 1:
                        logger.info(
                            f"[stream_outputs] {request_id[:12]} first token after "
                            f"{_time.monotonic() - _t0:.1f}s"
                        )

                    if output.finished:
                        finished_normally = True
                        logger.info(
                            f"[stream_outputs] {request_id[:12]} finished normally, "
                            f"{_token_count} tokens in {_time.monotonic() - _t0:.1f}s"
                        )
                        yield output
                        break

                    yield output

                except asyncio.TimeoutError:
                    logger.warning(
                        f"[stream_outputs] {request_id[:12]} TIMEOUT after "
                        f"{_token_count} tokens, {_time.monotonic() - _t0:.1f}s"
                    )
                    break

        except (GeneratorExit, asyncio.CancelledError) as exc:
            logger.info(
                f"[stream_outputs] {request_id[:12]} {type(exc).__name__} after "
                f"{_token_count} tokens, {_time.monotonic() - _t0:.1f}s"
            )

        finally:
            if not finished_normally:
                logger.info(
                    f"[stream_outputs] {request_id[:12]} ABORTING orphaned request "
                    f"({_token_count} tokens generated in {_time.monotonic() - _t0:.1f}s)"
                )
                aborted = self.scheduler.abort_request(request_id)
                logger.info(
                    f"[stream_outputs] {request_id[:12]} abort_request returned {aborted}"
                )
            self._cleanup_request(request_id)
            logger.info(f"[stream_outputs] {request_id[:12]} cleanup done")

    async def generate(
        self,
        prompt: Union[str, List[int]],
        sampling_params: Optional[SamplingParams] = None,
        request_id: Optional[str] = None,
        **kwargs,
    ) -> RequestOutput:
        """
        Generate a complete response (non-streaming).

        This method is optimized to avoid streaming overhead when
        you only need the final result.

        Args:
            prompt: Input prompt
            sampling_params: Generation parameters
            request_id: Optional request ID

        Returns:
            Final RequestOutput with complete text
        """
        request_id = await self.add_request(
            prompt=prompt,
            sampling_params=sampling_params,
            request_id=request_id,
            **kwargs,
        )

        # Wait for completion using event instead of streaming
        # This avoids the waiting_consumer tracking overhead
        event = self._finished_events.get(request_id)
        if event is None:
            raise RuntimeError(f"No event for request {request_id}")

        try:
            # Wait for the request to finish
            await event.wait()

            # Get the final output from collector
            collector = self._output_collectors.get(request_id)
            if collector is None:
                raise RuntimeError(f"No collector for request {request_id}")

            # Drain all outputs and get the last one
            final_output = None
            while True:
                output = collector.get_nowait()
                if output is None:
                    break
                final_output = output

            if final_output is None:
                raise RuntimeError(f"No output for request {request_id}")

            return final_output

        except (asyncio.CancelledError, GeneratorExit):
            logger.info(f"[generate] {request_id[:12]} CANCELLED, aborting request")
            self.scheduler.abort_request(request_id)
            raise

        finally:
            self._cleanup_request(request_id)

    def generate_batch_sync(
        self,
        prompts: List[Union[str, List[int]]],
        sampling_params: Optional[SamplingParams] = None,
    ) -> List[RequestOutput]:
        """
        Generate responses synchronously for maximum throughput.

        This bypasses the async engine loop entirely, running the scheduler
        directly for optimal batching performance. Use this when you don't
        need streaming and want maximum throughput.

        Args:
            prompts: List of input prompts
            sampling_params: Generation parameters (same for all)

        Returns:
            List of RequestOutput in same order as prompts
        """
        from .request import Request
        import uuid as uuid_module

        if sampling_params is None:
            sampling_params = SamplingParams()

        # Add all requests to scheduler
        request_ids = []
        for prompt in prompts:
            request_id = str(uuid_module.uuid4())
            request = Request(
                request_id=request_id,
                prompt=prompt,
                sampling_params=sampling_params,
            )
            self.scheduler.add_request(request)
            request_ids.append(request_id)

        # Bind MLX generation streams to the calling thread so that
        # scheduler.step() can evaluate KV cache state without hitting
        # "There is no Stream(gpu, N) in current thread" errors.
        bind_generation_streams()

        # Process until all done - direct scheduler access, no async overhead
        results: Dict[str, RequestOutput] = {}
        while self.scheduler.has_requests():
            output = self.scheduler.step()
            for req_output in output.outputs:
                if req_output.finished:
                    results[req_output.request_id] = req_output

        # Cleanup
        for rid in request_ids:
            self.scheduler.remove_finished_request(rid)

        # Return in original order
        return [results[rid] for rid in request_ids]

    def get_stats(self) -> Dict[str, Any]:
        """Get engine statistics."""
        scheduler_stats = self.scheduler.get_stats()
        uptime = time.time() - self._start_time if self._start_time else 0

        return {
            "running": self._running,
            "uptime_seconds": uptime,
            "steps_executed": self._steps_executed,
            "active_requests": len(self._output_collectors),
            "stream_interval": self.config.stream_interval,
            "requests": self.scheduler.get_running_requests_info(),
            **scheduler_stats,
        }

    def get_cache_stats(self) -> Optional[Dict[str, Any]]:
        """Get prefix cache statistics."""
        return self.scheduler.get_cache_stats()

    def save_cache_to_disk(self, cache_dir: str) -> bool:
        """Save prefix cache to disk."""
        return self.scheduler.save_cache_to_disk(cache_dir)

    def load_cache_from_disk(self, cache_dir: str) -> int:
        """Load prefix cache from disk."""
        return self.scheduler.load_cache_from_disk(cache_dir)

    def clear_runtime_caches(self) -> Dict[str, Any] | None:
        """Clear runtime caches on the generation worker, waiting for writes."""
        return self._run_cache_clear(self.scheduler.clear_runtime_caches)

    def clear_prefix_cache(self) -> bool:
        """Clear the prefix cache on the generation worker, waiting for writes.

        Returns whether the scheduler reported a prefix cache cleared.
        """
        if not hasattr(self.scheduler, "clear_prefix_cache"):
            return False
        return self._run_cache_clear(self.scheduler.clear_prefix_cache) is True

    def _run_cache_clear(self, clear: Callable[[], Any]) -> Any:
        """Run a clear on the active generation worker, or here without one."""
        active = getattr(self, "_active_generation_worker", None)
        if active is not None and threading.get_ident() != active[1]:
            worker = active[0]
            try:
                future = worker.submit(clear)
            except RuntimeError:
                # The worker shut down after we read it. Wait for its last
                # task, then clear here like any stopped engine.
                worker.shutdown(wait=True)
            else:
                return future.result()
        return clear()

    def _release_model(self) -> None:
        """Release model ownership."""
        if self._owns_model and not self._closed:
            registry = get_registry()
            registry.release(self.model, self._engine_id)
            self._owns_model = False
            logger.debug(f"Engine {self._engine_id} released model ownership")

    def close(self) -> None:
        """
        Explicitly close the engine and release resources.

        This should be called when done using the engine, especially
        if you plan to create another engine with the same model.
        """
        if self._closed:
            return

        # Release model ownership BEFORE setting _closed
        # (_release_model checks not self._closed)
        if self._owns_model:
            registry = get_registry()
            registry.release(self.model, self._engine_id)
            self._owns_model = False
            logger.debug(f"Engine {self._engine_id} released model ownership")

        self._closed = True

        # Reset scheduler to clear BatchGenerator and all caches
        self.scheduler.deep_reset()

        # Clear output collectors
        for collector in self._output_collectors.values():
            collector.clear()
        self._output_collectors.clear()
        self._stream_states.clear()
        self._finished_events.clear()

        logger.debug(f"Engine {self._engine_id} closed")

    def __del__(self):
        """Cleanup on destruction."""
        try:
            self._release_model()
        except Exception:
            # Ignore errors during garbage collection
            pass

    @property
    def engine_id(self) -> str:
        """Get the engine ID."""
        return self._engine_id


class AsyncEngineCore:
    """
    Async context manager wrapper for EngineCore.

    Usage:
        async with AsyncEngineCore(model, tokenizer) as engine:
            request_id = await engine.add_request("Hello")
            async for output in engine.stream_outputs(request_id):
                print(output.new_text)
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        config: Optional[EngineConfig] = None,
        generation_worker: Optional[ThreadPoolExecutor] = None,
    ):
        self.engine = EngineCore(
            model, tokenizer, config, generation_worker=generation_worker
        )

    async def __aenter__(self) -> "AsyncEngineCore":
        await self.engine.start()
        return self

    async def __aexit__(self, *args) -> None:
        await self.engine.stop()

    def start(self) -> None:
        """Start engine (creates task in current loop)."""
        self._start_task = asyncio.create_task(self.engine.start())

    async def stop(self) -> None:
        """Stop the engine."""
        await self.engine.stop()

    async def add_request(
        self,
        prompt: Union[str, List[int]],
        sampling_params: Optional[SamplingParams] = None,
        request_id: Optional[str] = None,
        **kwargs,
    ) -> str:
        """Add a request."""
        return await self.engine.add_request(
            prompt=prompt,
            sampling_params=sampling_params,
            request_id=request_id,
            **kwargs,
        )

    async def abort_request(self, request_id: str) -> bool:
        """Abort a request."""
        return await self.engine.abort_request(request_id)

    async def stream_outputs(
        self,
        request_id: str,
        timeout: Optional[float] = None,
    ) -> AsyncIterator[RequestOutput]:
        """Stream outputs."""
        async for output in self.engine.stream_outputs(request_id, timeout):
            yield output

    async def generate(
        self,
        prompt: Union[str, List[int]],
        sampling_params: Optional[SamplingParams] = None,
        **kwargs,
    ) -> RequestOutput:
        """Generate complete response."""
        return await self.engine.generate(
            prompt=prompt,
            sampling_params=sampling_params,
            **kwargs,
        )

    def get_stats(self) -> Dict[str, Any]:
        """Get engine stats."""
        return self.engine.get_stats()

    def get_cache_stats(self) -> Optional[Dict[str, Any]]:
        """Get prefix cache statistics."""
        return self.engine.get_cache_stats()

    def is_healthy(self) -> bool:
        """Check whether the wrapped engine's loop task is still alive."""
        return self.engine.is_healthy()

    def save_cache_to_disk(self, cache_dir: str) -> bool:
        """Save prefix cache to disk."""
        return self.engine.save_cache_to_disk(cache_dir)

    def load_cache_from_disk(self, cache_dir: str) -> int:
        """Load prefix cache from disk."""
        return self.engine.load_cache_from_disk(cache_dir)

    def clear_runtime_caches(self) -> Dict[str, Any] | None:
        """Clear scheduler-managed runtime caches."""
        return self.engine.clear_runtime_caches()

    def clear_prefix_cache(self) -> bool:
        """Clear the in-memory prefix cache on the engine's generation worker.

        Returns whether a prefix cache was cleared.
        """
        return self.engine.clear_prefix_cache() is True

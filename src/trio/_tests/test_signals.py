from __future__ import annotations

import contextlib
import signal
from typing import TYPE_CHECKING, NoReturn

import pytest

import trio
from trio.testing import RaisesGroup

from .. import _core
from .._signals import (
    _signal_handler,
    get_pending_signal_count,
    open_signal_receiver,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from types import FrameType


async def test_open_signal_receiver() -> None:
    orig = signal.getsignal(signal.SIGILL)
    with open_signal_receiver(signal.SIGILL) as receiver:
        # Raise it a few times, to exercise signal coalescing, both at the
        # call_soon level and at the SignalQueue level
        signal.raise_signal(signal.SIGILL)
        signal.raise_signal(signal.SIGILL)
        await _core.wait_all_tasks_blocked()
        signal.raise_signal(signal.SIGILL)
        await _core.wait_all_tasks_blocked()
        async for signum in receiver:  # pragma: no branch
            assert signum == signal.SIGILL
            break
        assert get_pending_signal_count(receiver) == 0
        signal.raise_signal(signal.SIGILL)
        async for signum in receiver:  # pragma: no branch
            assert signum == signal.SIGILL
            break
        assert get_pending_signal_count(receiver) == 0
    with pytest.raises(RuntimeError):
        await receiver.__anext__()
    assert signal.getsignal(signal.SIGILL) is orig


async def test_open_signal_receiver_restore_handler_after_one_bad_signal() -> None:
    orig = signal.getsignal(signal.SIGILL)
    with pytest.raises(
        ValueError,
        match=r"(signal number out of range|invalid signal value)$",
    ):
        with open_signal_receiver(signal.SIGILL, 1234567):
            pass  # pragma: no cover
    # Still restored even if we errored out
    assert signal.getsignal(signal.SIGILL) is orig


def test_open_signal_receiver_empty_fail() -> None:
    with pytest.raises(TypeError, match="No signals were provided"):
        with open_signal_receiver():
            pass


async def test_open_signal_receiver_restore_handler_after_duplicate_signal() -> None:
    orig = signal.getsignal(signal.SIGILL)
    with open_signal_receiver(signal.SIGILL, signal.SIGILL):
        pass
    # Still restored correctly
    assert signal.getsignal(signal.SIGILL) is orig


async def test_catch_signals_wrong_thread() -> None:
    async def naughty() -> None:
        with open_signal_receiver(signal.SIGINT):
            pass  # pragma: no cover

    with pytest.raises(RuntimeError):
        await trio.to_thread.run_sync(trio.run, naughty)


async def test_open_signal_receiver_conflict() -> None:
    with RaisesGroup(trio.BusyResourceError):
        with open_signal_receiver(signal.SIGILL) as receiver:
            async with trio.open_nursery() as nursery:
                nursery.start_soon(receiver.__anext__)
                nursery.start_soon(receiver.__anext__)


# Blocks until all previous calls to run_sync_soon(idempotent=True) have been
# processed.
async def wait_run_sync_soon_idempotent_queue_barrier() -> None:
    ev = trio.Event()
    token = _core.current_trio_token()
    token.run_sync_soon(ev.set, idempotent=True)
    await ev.wait()


async def test_open_signal_receiver_no_starvation() -> None:
    # Set up a situation where there are always 2 pending signals available to
    # report, and make sure that instead of getting the same signal reported
    # over and over, it alternates between reporting both of them.
    with open_signal_receiver(signal.SIGILL, signal.SIGFPE) as receiver:
        try:
            print(signal.getsignal(signal.SIGILL))
            previous = None
            for _ in range(10):
                signal.raise_signal(signal.SIGILL)
                signal.raise_signal(signal.SIGFPE)
                await wait_run_sync_soon_idempotent_queue_barrier()
                if previous is None:
                    previous = await receiver.__anext__()
                else:
                    got = await receiver.__anext__()
                    assert got in [signal.SIGILL, signal.SIGFPE]
                    assert got != previous
                    previous = got
            # Clear out the last signal so that it doesn't get redelivered
            while get_pending_signal_count(receiver) != 0:
                await receiver.__anext__()
        except BaseException:  # pragma: no cover
            # If there's an unhandled exception above, then exiting the
            # open_signal_receiver block might cause the signal to be
            # redelivered and give us a core dump instead of a traceback...
            import traceback

            traceback.print_exc()


async def test_catch_signals_race_condition_on_exit() -> None:
    delivered_directly: set[int] = set()

    def direct_handler(signo: int, frame: FrameType | None) -> None:
        delivered_directly.add(signo)

    print(1)
    # Test the version where the call_soon *doesn't* have a chance to run
    # before we exit the with block:
    with _signal_handler({signal.SIGILL, signal.SIGFPE}, direct_handler):
        with open_signal_receiver(signal.SIGILL, signal.SIGFPE) as receiver:
            signal.raise_signal(signal.SIGILL)
            signal.raise_signal(signal.SIGFPE)
        await wait_run_sync_soon_idempotent_queue_barrier()
    assert delivered_directly == {signal.SIGILL, signal.SIGFPE}
    delivered_directly.clear()

    print(2)
    # Test the version where the call_soon *does* have a chance to run before
    # we exit the with block:
    with _signal_handler({signal.SIGILL, signal.SIGFPE}, direct_handler):
        with open_signal_receiver(signal.SIGILL, signal.SIGFPE) as receiver:
            signal.raise_signal(signal.SIGILL)
            signal.raise_signal(signal.SIGFPE)
            await wait_run_sync_soon_idempotent_queue_barrier()
            assert get_pending_signal_count(receiver) == 2
    assert delivered_directly == {signal.SIGILL, signal.SIGFPE}
    delivered_directly.clear()

    # Again, but with a SIG_IGN signal:

    print(3)
    with _signal_handler({signal.SIGILL}, signal.SIG_IGN):
        with open_signal_receiver(signal.SIGILL) as receiver:
            signal.raise_signal(signal.SIGILL)
        await wait_run_sync_soon_idempotent_queue_barrier()
    # test passes if the process reaches this point without dying

    print(4)
    with _signal_handler({signal.SIGILL}, signal.SIG_IGN):
        with open_signal_receiver(signal.SIGILL) as receiver:
            signal.raise_signal(signal.SIGILL)
            await wait_run_sync_soon_idempotent_queue_barrier()
            assert get_pending_signal_count(receiver) == 1
    # test passes if the process reaches this point without dying

    # Check exception chaining if there are multiple exception-raising
    # handlers
    def raise_handler(signum: int, frame: FrameType | None) -> NoReturn:
        raise RuntimeError(signum)

    with _signal_handler({signal.SIGILL, signal.SIGFPE}, raise_handler):
        with pytest.raises(RuntimeError) as excinfo:
            with open_signal_receiver(signal.SIGILL, signal.SIGFPE) as receiver:
                signal.raise_signal(signal.SIGILL)
                signal.raise_signal(signal.SIGFPE)
                await wait_run_sync_soon_idempotent_queue_barrier()
                assert get_pending_signal_count(receiver) == 2
        exc = excinfo.value
        signums = {exc.args[0]}
        assert isinstance(exc.__context__, RuntimeError)
        signums.add(exc.__context__.args[0])
        assert signums == {signal.SIGILL, signal.SIGFPE}


def _exit_context_quietly(cm: object) -> None:
    with contextlib.suppress(Exception):
        cm.__exit__(None, None, None)  # type: ignore[attr-defined]


async def _record_receiver_signals(
    receiver: AsyncIterator[int],
    label: str,
    events: list[tuple[str, int]],
    closed: list[str],
) -> None:
    try:
        async for signum in receiver:
            # Append incrementally: the iterator ends with RuntimeError when
            # the context closes, so a comprehension would discard the batch.
            events.append((label, int(signum)))  # noqa: PERF401
    except RuntimeError:
        closed.append(label)


async def test_interleaved_receivers_oldest_closes_first() -> None:
    signum = signal.SIGILL
    original_handler = signal.getsignal(signum)
    events: list[tuple[str, int]] = []
    closed: list[str] = []

    cm_a = open_signal_receiver(signum)
    receiver_a = cm_a.__enter__()
    cm_b = open_signal_receiver(signum)
    receiver_b = cm_b.__enter__()

    try:
        async with trio.open_nursery() as nursery:
            nursery.start_soon(
                _record_receiver_signals,
                receiver_a,
                "a",
                events,
                closed,
            )
            nursery.start_soon(
                _record_receiver_signals,
                receiver_b,
                "b",
                events,
                closed,
            )
            await _core.wait_all_tasks_blocked()

            # The newest open receiver owns new signals.
            signal.raise_signal(signum)
            await wait_run_sync_soon_idempotent_queue_barrier()
            await _core.wait_all_tasks_blocked()
            assert events == [("b", signum)]

            # The older/first context exits while the newer one is still
            # iterating.  Its waiting iterator must fail with RuntimeError.
            cm_a.__exit__(None, None, None)
            await _core.wait_all_tasks_blocked()
            assert closed == ["a"]
            with pytest.raises(RuntimeError, match="already exited"):
                await receiver_a.__anext__()

            # The remaining newer receiver still receives later signals.
            signal.raise_signal(signum)
            await wait_run_sync_soon_idempotent_queue_barrier()
            await _core.wait_all_tasks_blocked()
            assert events == [("b", signum), ("b", signum)]

            cm_b.__exit__(None, None, None)
            await _core.wait_all_tasks_blocked()
            assert closed == ["a", "b"]
    finally:
        _exit_context_quietly(cm_a)
        _exit_context_quietly(cm_b)

    assert signal.getsignal(signum) is original_handler


async def test_transfer_pending_signal_to_newest_remaining_receiver() -> None:
    signum = signal.SIGFPE
    original_handler = signal.getsignal(signum)

    cm_a = open_signal_receiver(signum)
    receiver_a = cm_a.__enter__()
    try:
        signal.raise_signal(signum)
        await wait_run_sync_soon_idempotent_queue_barrier()
        assert get_pending_signal_count(receiver_a) == 1

        cm_b = open_signal_receiver(signum)
        receiver_b = cm_b.__enter__()
        try:
            # Opening B does not take A's already-queued signal.
            assert get_pending_signal_count(receiver_b) == 0
            cm_a.__exit__(None, None, None)

            assert get_pending_signal_count(receiver_a) == 0
            assert get_pending_signal_count(receiver_b) == 1
            assert await receiver_b.__anext__() == signum
        finally:
            _exit_context_quietly(cm_b)
    finally:
        _exit_context_quietly(cm_a)

    assert signal.getsignal(signum) is original_handler


async def test_active_successor_receives_transferred_batch() -> None:
    signum = signal.SIGILL
    original_handler = signal.getsignal(signum)
    events: list[tuple[str, int]] = []
    closed: list[str] = []

    cm_a = open_signal_receiver(signum)
    receiver_a = cm_a.__enter__()
    signal.raise_signal(signum)
    await wait_run_sync_soon_idempotent_queue_barrier()
    assert get_pending_signal_count(receiver_a) == 1

    cm_b = open_signal_receiver(signum)
    receiver_b = cm_b.__enter__()
    try:
        async with trio.open_nursery() as nursery:
            nursery.start_soon(
                _record_receiver_signals,
                receiver_b,
                "b",
                events,
                closed,
            )
            await _core.wait_all_tasks_blocked()

            # B is already waiting when A's batch is handed over.
            cm_a.__exit__(None, None, None)
            await _core.wait_all_tasks_blocked()
            assert events == [("b", signum)]

            cm_b.__exit__(None, None, None)
            await _core.wait_all_tasks_blocked()
            assert closed == ["b"]
    finally:
        _exit_context_quietly(cm_b)
        _exit_context_quietly(cm_a)

    assert signal.getsignal(signum) is original_handler


async def test_transfer_inflight_signal_to_newest_remaining_receiver() -> None:
    signum = signal.SIGILL
    original_handler = signal.getsignal(signum)

    cm_a = open_signal_receiver(signum)
    cm_a.__enter__()
    try:
        # Raise before letting the Trio-side delivery callback run.
        signal.raise_signal(signum)

        cm_b = open_signal_receiver(signum)
        receiver_b = cm_b.__enter__()
        try:
            cm_a.__exit__(None, None, None)
            await wait_run_sync_soon_idempotent_queue_barrier()

            assert get_pending_signal_count(receiver_b) == 1
            assert await receiver_b.__anext__() == signum
        finally:
            _exit_context_quietly(cm_b)
    finally:
        _exit_context_quietly(cm_a)

    assert signal.getsignal(signum) is original_handler


async def test_handoff_can_chain_to_later_receiver() -> None:
    signum = signal.SIGILL
    original_handler = signal.getsignal(signum)

    cm_a = open_signal_receiver(signum)
    receiver_a = cm_a.__enter__()

    try:
        signal.raise_signal(signum)
        await wait_run_sync_soon_idempotent_queue_barrier()
        assert get_pending_signal_count(receiver_a) == 1

        cm_b = open_signal_receiver(signum)
        receiver_b = cm_b.__enter__()
        try:
            # A closes first; its batch goes to B, the newest receiver open then.
            cm_a.__exit__(None, None, None)
            assert get_pending_signal_count(receiver_a) == 0
            assert get_pending_signal_count(receiver_b) == 1

            # C opens only after A's batch has already been assigned to B.
            cm_c = open_signal_receiver(signum)
            receiver_c = cm_c.__enter__()
            try:
                assert get_pending_signal_count(receiver_c) == 0

                # B closes before C; the inherited batch follows the same rule
                # and goes to C, the newest receiver open at B's close.
                cm_b.__exit__(None, None, None)
                assert get_pending_signal_count(receiver_b) == 0
                assert get_pending_signal_count(receiver_c) == 1
                assert await receiver_c.__anext__() == signum

                cm_c.__exit__(None, None, None)
            finally:
                _exit_context_quietly(cm_c)
                _exit_context_quietly(cm_b)
        finally:
            _exit_context_quietly(cm_b)
    finally:
        _exit_context_quietly(cm_a)

    assert signal.getsignal(signum) is original_handler


async def test_last_receiver_redelivers_remaining_to_previous_handler() -> None:
    signum = signal.SIGILL
    delivered: list[int] = []

    def previous_handler(signo: int, frame: FrameType | None) -> None:
        delivered.append(signo)

    with _signal_handler({signum}, previous_handler):
        cm_a = open_signal_receiver(signum)
        cm_a.__enter__()
        cm_b = open_signal_receiver(signum)
        receiver_b = cm_b.__enter__()
        try:
            signal.raise_signal(signum)
            await wait_run_sync_soon_idempotent_queue_barrier()

            cm_a.__exit__(None, None, None)
            assert get_pending_signal_count(receiver_b) == 1

            cm_b.__exit__(None, None, None)
            assert delivered == [signum]
            assert signal.getsignal(signum) is previous_handler

            # After the final receiver is gone, ordinary Python handling is
            # back in effect.
            signal.raise_signal(signum)
            assert delivered == [signum, signum]
        finally:
            _exit_context_quietly(cm_b)
            _exit_context_quietly(cm_a)


@pytest.mark.parametrize("restrict_checkpoints", [False, True])
def test_sigint_handoff_to_trio_ki_at_next_checkpoint(
    restrict_checkpoints: bool,
) -> None:
    markers: list[str] = []

    async def scenario() -> None:
        cm_a = open_signal_receiver(signal.SIGINT)
        cm_a.__enter__()
        cm_b = open_signal_receiver(signal.SIGINT)
        cm_b.__enter__()
        try:
            signal.raise_signal(signal.SIGINT)
            await wait_run_sync_soon_idempotent_queue_barrier()

            cm_a.__exit__(None, None, None)
            markers.append("a-exited")
            cm_b.__exit__(None, None, None)
            markers.append("b-exited")

            # The synchronous exit code above has already completed; KI is
            # delivered at this checkpoint rather than inside __exit__.
            await trio.lowlevel.checkpoint()
        finally:
            _exit_context_quietly(cm_b)
            _exit_context_quietly(cm_a)

    with pytest.raises(KeyboardInterrupt):
        trio.run(
            scenario,
            restrict_keyboard_interrupt_to_checkpoints=restrict_checkpoints,
        )

    assert markers == ["a-exited", "b-exited"]


async def test_consumed_sigint_does_not_trigger_keyboard_interrupt() -> None:
    cm = open_signal_receiver(signal.SIGINT)
    receiver = cm.__enter__()
    try:
        signal.raise_signal(signal.SIGINT)
        await wait_run_sync_soon_idempotent_queue_barrier()
        assert await receiver.__anext__() == signal.SIGINT

        cm.__exit__(None, None, None)
        await trio.lowlevel.checkpoint()
        await trio.lowlevel.checkpoint()
    finally:
        _exit_context_quietly(cm)

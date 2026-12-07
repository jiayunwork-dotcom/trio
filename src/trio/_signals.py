from __future__ import annotations

import signal
import threading
import weakref
from collections import OrderedDict
from contextlib import contextmanager
from typing import TYPE_CHECKING

import trio

from ._core._run_context import GLOBAL_RUN_CONTEXT
from ._util import ConflictDetector, is_main_thread

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Generator, Iterable
    from types import FrameType

    from typing_extensions import Self

    from trio.lowlevel import TrioToken

    from ._core._run import Runner

# Discussion of signal handling strategies:
#
# - On Windows signals barely exist. There are no options; signal handlers are
#   the only available API.
#
# - On Linux signalfd is arguably the natural way. Semantics: signalfd acts as
#   an *alternative* signal delivery mechanism. The way you use it is to mask
#   out the relevant signals process-wide (so that they don't get delivered
#   the normal way), and then when you read from signalfd that actually counts
#   as delivering it (despite the mask). The problem with this is that we
#   don't have any reliable way to mask out signals process-wide -- the only
#   way to do that in Python is to call pthread_sigmask from the main thread
#   *before starting any other threads*, and as a library we can't really
#   impose that, and the failure mode is annoying (signals get delivered via
#   signal handlers whether we want them to or not).
#
# - on macOS/*BSD, kqueue is the natural way. Semantics: kqueue acts as an
#   *extra* signal delivery mechanism. Signals are delivered the normal
#   way, *and* are delivered to kqueue. So you want to set them to SIG_IGN so
#   that they don't end up pending forever (I guess?). I can't find any actual
#   docs on how masking and EVFILT_SIGNAL interact. I did see someone note
#   that if a signal is pending when the kqueue filter is added then you
#   *don't* get notified of that, which makes sense. But still, we have to
#   manipulate signal state (e.g. setting SIG_IGN) which as far as Python is
#   concerned means we have to do this from the main thread.
#
# So in summary, there don't seem to be any compelling advantages to using the
# platform-native signal notification systems; they're kinda nice, but it's
# simpler to implement the naive signal-handler-based system once and be
# done. (The big advantage would be if there were a reliable way to monitor
# for SIGCHLD from outside the main thread and without interfering with other
# libraries that also want to monitor for SIGCHLD. But there isn't. I guess
# kqueue might give us that, but in kqueue we don't need it, because kqueue
# can directly monitor for child process state changes.)


@contextmanager
def _signal_handler(
    signals: Iterable[int],
    handler: Callable[[int, FrameType | None], object] | int | signal.Handlers | None,
) -> Generator[None, None, None]:
    original_handlers = {}
    try:
        for signum in set(signals):
            original_handlers[signum] = signal.signal(signum, handler)
        yield
    finally:
        for signum, original_handler in original_handlers.items():
            signal.signal(signum, original_handler)


class SignalReceiver:
    def __init__(self, token: TrioToken, signals: Iterable[int]) -> None:
        self._token = token
        self._signals = tuple(dict.fromkeys(signals))
        # {signal num: None}, ordered by the first time each distinct signal
        # was assigned to this receiver and not yet extracted.
        self._pending: OrderedDict[int, None] = OrderedDict()
        # Signals already seen by the Python signal handler, but whose
        # delivery callback has not yet moved them into _pending.
        self._incoming: OrderedDict[int, None] = OrderedDict()
        self._lot = trio.lowlevel.ParkingLot()
        self._conflict_detector = ConflictDetector(
            "only one task can iterate on a signal receiver at a time",
        )
        self._closed = False

    def _note_signal(self, signum: int) -> None:
        # This runs directly from the Python signal handler.  Keep it limited
        # to an ordered-dict update and scheduling the Trio-side pump.
        self._incoming[signum] = None
        self._token.run_sync_soon(self._pump_incoming, idempotent=True)

    def _pump_incoming(self) -> None:
        while self._incoming:
            signum, _ = self._incoming.popitem(last=False)
            if not self._closed:
                # Assigning an existing key preserves its original position;
                # repeated occurrences of one pending signal coalesce.
                self._pending[signum] = None
        self._lot.unpark()

    def _take_remaining(self) -> list[int]:
        # Return every unextracted signal in first-assignment order, including
        # signals still sitting in the signal-handler-to-Trio pipeline.
        remaining: OrderedDict[int, None] = OrderedDict()
        for queue in (self._pending, self._incoming):
            for signum in queue:
                remaining.setdefault(signum, None)
        self._pending.clear()
        self._incoming.clear()
        return list(remaining)

    def _receive_transferred(self, signums: Iterable[int]) -> None:
        for signum in signums:
            self._pending[signum] = None
        self._lot.unpark()

    def _mark_closed(self) -> None:
        self._closed = True
        # Wake a task parked in __anext__ so it can observe the closure and
        # raise RuntimeError instead of waiting forever.
        self._lot.unpark_all()

    def __aiter__(self) -> Self:
        return self

    async def __anext__(self) -> int:
        if self._closed:
            raise RuntimeError("open_signal_receiver block already exited")
        # In principle it would be possible to support multiple concurrent
        # calls to __anext__, but doing it without race conditions is quite
        # tricky, and there doesn't seem to be any point in trying.
        with self._conflict_detector:
            while True:
                if self._closed:
                    raise RuntimeError("open_signal_receiver block already exited")
                if self._pending:
                    await trio.lowlevel.checkpoint()
                    if self._closed:
                        raise RuntimeError("open_signal_receiver block already exited")
                    if self._pending:
                        signum, _ = self._pending.popitem(last=False)
                        return signum
                    continue
                await self._lot.park()
                if self._closed:
                    raise RuntimeError("open_signal_receiver block already exited")


def get_pending_signal_count(rec: AsyncIterator[int]) -> int:
    """Helper for tests, not public or otherwise used."""
    # open_signal_receiver() always produces SignalReceiver, this should not fail.
    assert isinstance(rec, SignalReceiver)
    return len(rec._pending)


class _SignalState:
    __slots__ = (
        "handler",
        "ki_runner",
        "original_handler",
        "receivers",
        "signum",
    )

    def __init__(self, signum: int) -> None:
        self.signum = signum
        self.original_handler: (
            Callable[[int, FrameType | None], object] | int | signal.Handlers | None
        ) = signal.SIG_DFL
        self.handler: Callable[[int, FrameType | None], None] | None = None
        # Ordered by opening time for this signal; the last entry is the
        # newest receiver and therefore the one that receives new signals.
        self.receivers: OrderedDict[SignalReceiver, None] = OrderedDict()
        # The Runner whose KIManager installed the original SIGINT handler,
        # when this state captured that handler.
        self.ki_runner: Runner | None = None


class _SignalRegistry:
    """All receivers for one ``trio.run`` and one process signal."""

    def __init__(self) -> None:
        self._states: dict[int, _SignalState] = {}
        # The Python signal handler can interrupt a close in progress.  An
        # RLock is reentrant on the main thread and is safe to acquire from
        # the signal-handler context used by EntryQueue.
        self._lock = threading.RLock()

    def register(self, receiver: SignalReceiver) -> None:
        unique_signums = receiver._signals
        with self._lock:
            installed_states: list[_SignalState] = []
            created_states: list[_SignalState] = []
            try:
                for signum in unique_signums:
                    state = self._states.get(signum)
                    if state is None:
                        state = _SignalState(signum)
                        self._states[signum] = state
                        created_states.append(state)

                    if not state.receivers:
                        original_handler = signal.getsignal(signum)
                        handler = self._make_handler(state)
                        signal.signal(signum, handler)
                        state.original_handler = original_handler
                        state.handler = handler
                        state.ki_runner = self._trio_ki_runner(signum, original_handler)
                        installed_states.append(state)

                    state.receivers[receiver] = None
            except BaseException:
                # Undo partial installation if, for example, an invalid
                # signal number or SIGKILL was requested.
                for state in reversed(installed_states):
                    try:
                        if signal.getsignal(state.signum) is state.handler:
                            signal.signal(state.signum, state.original_handler)
                    except BaseException:  # pragma: no cover - best effort rollback
                        pass
                    state.receivers.pop(receiver, None)

                for signum in unique_signums:
                    state = self._states.get(signum)
                    if state is not None:
                        state.receivers.pop(receiver, None)
                        if state in created_states and not state.receivers:
                            del self._states[signum]
                raise

    def close_receiver(self, receiver: SignalReceiver) -> None:
        redeliveries: list[tuple[_SignalState, int]] = []
        transfers: dict[SignalReceiver, list[int]] = {}

        with self._lock:
            successors: dict[int, SignalReceiver | None] = {}

            # Remove the closing receiver from routing first.  For a signal
            # with no successor, restore the pre-receiver handler before any
            # synchronous redelivery below.
            for signum in receiver._signals:
                state = self._states[signum]

                # If this is the last receiver for the signal, restore the
                # previous Python handler before removing the registry entry.
                # This closes the window in which a signal could reach our
                # central handler after the receiver chain became empty.
                if (
                    len(state.receivers) == 1
                    and receiver in state.receivers
                    and state.handler is not None
                    and signal.getsignal(signum) is state.handler
                ):
                    signal.signal(signum, state.original_handler)

                state.receivers.pop(receiver, None)
                successor = next(reversed(state.receivers), None)
                successors[signum] = successor

            # This is the complete batch belonging to the closing receiver.
            remaining = receiver._take_remaining()

            for signum in remaining:
                successor = successors.get(signum)
                if successor is None:
                    state = self._states[signum]
                    redeliveries.append((state, signum))
                else:
                    transfers.setdefault(successor, []).append(signum)

            for successor, signums in transfers.items():
                successor._receive_transferred(signums)

            receiver._mark_closed()

        # Deliver outside the registry lock.  The recursive construction keeps
        # the existing exception-chaining behavior when an old handler raises
        # for more than one redelivered signal.
        self._redeliver_all(redeliveries)

    def _make_handler(
        self,
        state: _SignalState,
    ) -> Callable[[int, FrameType | None], None]:
        def handler(signum: int, frame: FrameType | None) -> None:
            self._handle_signal(state, signum)

        return handler

    def _handle_signal(self, state: _SignalState, signum: int) -> None:
        with self._lock:
            receiver = next(reversed(state.receivers), None)
            if receiver is not None:
                receiver._note_signal(signum)

    @staticmethod
    def _trio_ki_runner(
        signum: int,
        original_handler: (
            Callable[[int, FrameType | None], object] | int | signal.Handlers | None
        ),
    ) -> Runner | None:
        if signum != signal.SIGINT:
            return None
        try:
            runner = GLOBAL_RUN_CONTEXT.runner
        except AttributeError:
            return None
        if original_handler is runner.ki_manager.handler:
            return runner
        return None

    @staticmethod
    def _redeliver_one(state: _SignalState, signum: int) -> None:
        if state.ki_runner is not None:
            # This is Trio's own SIGINT handler.  Route the returned SIGINT
            # through Trio's checkpoint-delayed KI mechanism so that the
            # context exit's synchronous code finishes first, even when
            # restrict_keyboard_interrupt_to_checkpoints=False.
            state.ki_runner.deliver_ki()
            return
        signal.raise_signal(signum)

    def _redeliver_all(self, deliveries: list[tuple[_SignalState, int]]) -> None:
        def deliver_next(index: int = 0) -> None:
            if index >= len(deliveries):
                return
            state, signum = deliveries[index]
            try:
                self._redeliver_one(state, signum)
            finally:
                deliver_next(index + 1)

        deliver_next()


_REGISTRIES: weakref.WeakKeyDictionary[TrioToken, _SignalRegistry] = (
    weakref.WeakKeyDictionary()
)
_REGISTRIES_LOCK = threading.Lock()


def _get_registry(token: TrioToken) -> _SignalRegistry:
    registry = _REGISTRIES.get(token)
    if registry is None:
        with _REGISTRIES_LOCK:
            registry = _REGISTRIES.get(token)
            if registry is None:
                registry = _SignalRegistry()
                _REGISTRIES[token] = registry
    return registry


@contextmanager
def open_signal_receiver(
    *signals: signal.Signals | int,
) -> Generator[AsyncIterator[int], None, None]:
    """A context manager for catching signals.

    Entering this context manager starts listening for the given signals and
    returns an async iterator; exiting the context manager stops listening.

    The async iterator blocks until a signal arrives, and then yields it.

    Multiple receivers for the same signal can be open in one :func:`trio.run`.
    A new signal is delivered to the most recently opened receiver that is
    still open.  When a receiver closes, signals that it has not yet yielded
    are transferred to the most recently opened remaining receiver for that
    signal; if there is no such receiver, they are redelivered to the Python
    handler that was installed before the first receiver for that signal
    was opened.

    Note that if you leave the ``with`` block while the iterator has
    unextracted signals still pending inside it, then they will be
    re-delivered using Python's regular signal handling logic. This avoids a
    race condition when signals arrives just before we exit the ``with``
    block.

    Args:
      signals: the signals to listen for.

    Raises:
      TypeError: if no signals were provided.

      RuntimeError: if you try to use this anywhere except Python's main
          thread. (This is a Python limitation.)

    Example:

      A common convention for Unix daemons is that they should reload their
      configuration when they receive a ``SIGHUP``. Here's a sketch of what
      that might look like using :func:`open_signal_receiver`::

         with trio.open_signal_receiver(signal.SIGHUP) as signal_aiter:
             async for signum in signal_aiter:
                 assert signum == signal.SIGHUP
                 reload_configuration()

    """
    if not signals:
        raise TypeError("No signals were provided")

    if not is_main_thread():
        raise RuntimeError(
            "Sorry, open_signal_receiver is only possible when running in "
            "Python interpreter's main thread",
        )
    token = trio.lowlevel.current_trio_token()
    registry = _get_registry(token)
    queue = SignalReceiver(token, signals)
    registry.register(queue)
    try:
        yield queue
    finally:
        registry.close_receiver(queue)

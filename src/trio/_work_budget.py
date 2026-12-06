"""A thread-safe budget for limiting work delegated to threads and processes.

Unlike `trio.CapacityLimiter`, a `WorkBudget` isn't tied to a single call to
`trio.run`: it can be shared between several concurrent `trio.run` calls, even
ones running in different threads of the same process. That makes it suitable
for putting a process-wide cap on work that Trio hands off to worker threads
(via `trio.to_thread.run_sync`) and child processes (via `trio.run_process`).
"""

from __future__ import annotations

from collections import deque
from functools import partial
from threading import RLock
from typing import TYPE_CHECKING, Final

from ._core import (
    Abort,
    RunFinishedError,
    TrioToken,
    cancel_shielded_checkpoint,
    checkpoint_if_cancelled,
    current_task,
    current_trio_token,
    enable_ki_protection,
    reschedule,
    wait_task_rescheduled,
)
from ._util import final

if TYPE_CHECKING:
    from ._core._run import Task
    from ._core._traps import RaiseCancelT


class _Waiter:
    """A task blocked in `WorkBudget.acquire`, possibly in another thread."""

    __slots__ = ("task", "token")

    def __init__(self, task: Task, token: TrioToken) -> None:
        self.task = task
        self.token = token


@final
class WorkBudget:
    """A budget shared by work run in threads and subprocesses.

    A :class:`WorkBudget` holds a fixed number of *slots*. Each call to
    :func:`trio.to_thread.run_sync` or :func:`trio.run_process` that is given
    the budget borrows one slot before its work starts, and gives it back when
    that work has fully finished. If all the slots are taken, further calls
    wait asynchronously until one becomes available.

    Unlike `trio.CapacityLimiter`, a :class:`WorkBudget` is not tied to a
    single call to :func:`trio.run`. The same budget can be shared by multiple
    :func:`~trio.run` calls, including ones running at the same time in
    different threads of the same process; slots handed out in one
    :func:`~trio.run` are visible to all the others. All of the budget's
    operations are safe to use from multiple threads.

    Example::

        budget = trio.WorkBudget(8)

        # These share the same pool of slots, even though one uses a
        # thread and the other a subprocess:
        await trio.to_thread.run_sync(blocking_fn, work_budget=budget)
        await trio.run_process(["prog"], work_budget=budget)

    Args:
      limit: The maximum number of pieces of work that may be running at once
          under this budget. Must be a positive ``int`` (a :class:`bool` is
          not accepted, even though it is technically an ``int``).

    Raises:
      TypeError: if ``limit`` is not an :class:`int`.
      ValueError: if ``limit`` is less than 1.

    """

    __slots__ = ("_in_use", "_limit", "_lock", "_waiters")

    def __init__(self, limit: int) -> None:
        # bool is a subclass of int, but True/False aren't valid limits.
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise TypeError("limit must be an int")
        if limit < 1:
            raise ValueError("limit must be a positive integer")
        self._limit: Final[int] = limit
        self._in_use: int = 0
        # FIFO queue of tasks waiting for a slot. The task and its Trio token
        # may belong to a different thread/run than the one calling release().
        self._waiters: deque[_Waiter] = deque()
        # RLock so the abort callback below can run while acquire() holds it.
        self._lock: Final[RLock] = RLock()

    def __repr__(self) -> str:
        return (
            f"<trio.WorkBudget at {id(self):#x}, "
            f"{self._in_use}/{self._limit} in use, "
            f"{len(self._waiters)} waiting>"
        )

    @property
    def limit(self) -> int:
        """The maximum number of slots in the budget."""
        return self._limit

    @property
    def in_use(self) -> int:
        """The number of slots currently handed out.

        This counts every slot that has been acquired but not yet released,
        including slots held by work that has acquired a slot but hasn't
        started running yet. It's safe to read this property from any thread.
        """
        with self._lock:
            return self._in_use

    @enable_ki_protection
    async def acquire(self) -> None:
        """Borrow a slot, blocking asynchronously until one is available.

        If the budget is full when this is called, then the current task
        blocks until another holder calls :meth:`release`. If it's cancelled
        while waiting, then it never acquires a slot and
        :exc:`~trio.Cancelled` is raised.

        This is a checkpoint: if the current cancellation scope is already
        cancelled on entry, it raises :exc:`~trio.Cancelled` without taking a
        slot.
        """
        await checkpoint_if_cancelled()
        with self._lock:
            if self._in_use < self._limit:
                self._in_use += 1
                # A slot is already taken; don't allow cancellation to raise
                # here or it would leak. The entry checkpoint above handled
                # any pre-existing cancellation.
                await cancel_shielded_checkpoint()
                return

            waiter = _Waiter(current_task(), current_trio_token())
            self._waiters.append(waiter)

        # The lock is released before parking. This is safe because a
        # cross-thread release() can only re-enter this run via
        # TrioToken.run_sync_soon(), whose callback won't run until after the
        # current (synchronous) code parks the task in wait_task_rescheduled.
        def abort(_: RaiseCancelT) -> Abort:
            with self._lock:
                try:
                    self._waiters.remove(waiter)
                except ValueError:
                    # release() already popped us and is about to
                    # reschedule us; the cancellation is too late.
                    return Abort.FAILED
            return Abort.SUCCEEDED

        await wait_task_rescheduled(abort)
        # release() handed us a slot directly, so _in_use is unchanged.

    @enable_ki_protection
    def release(self) -> None:
        """Return a previously borrowed slot.

        This may be called from any thread, including worker threads and
        threads running other :func:`trio.run` calls. If another task is
        waiting for a slot, the slot is handed directly to the waiter that has
        been waiting longest, and that task is woken; otherwise the slot
        becomes available for a future :meth:`acquire`.
        """
        with self._lock:
            while self._waiters:
                waiter = self._waiters.popleft()
                try:
                    waiter.token.run_sync_soon(partial(reschedule, waiter.task))
                except RunFinishedError:
                    # The waiting task's run finished without cancelling its
                    # wait first; its slot was never handed out, so keep
                    # looking for a live waiter.
                    continue
                # The slot is handed directly to the waiter; _in_use stays
                # the same (one holder replaced another).
                return

            # No live waiters: the slot is genuinely free again.
            self._in_use -= 1
            if self._in_use < 0:  # pragma: no cover
                raise RuntimeError("WorkBudget.release() called too many times")

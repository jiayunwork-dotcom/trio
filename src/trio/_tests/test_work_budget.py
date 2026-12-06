from __future__ import annotations

import sys
import threading
from functools import partial
from typing import NoReturn

import pytest

import trio
from trio import WorkBudget

from ..testing import wait_all_tasks_blocked


def python(code: str) -> list[str]:
    return [sys.executable, "-u", "-c", "import sys; " + code]


EXIT_TRUE = python("sys.exit(0)")
EXIT_FALSE = python("sys.exit(1)")

if sys.platform == "win32":

    def SLEEP(seconds: int) -> list[str]:
        return python(f"import time; time.sleep({seconds})")

else:

    def SLEEP(seconds: int) -> list[str]:
        return ["sleep", str(seconds)]


def test_work_budget_init_validation() -> None:
    assert WorkBudget(1).limit == 1
    assert WorkBudget(5).limit == 5

    # bool is an int subclass, but is not accepted as a limit
    for bad_bool in (True, False):
        bad: object = bad_bool
        with pytest.raises(TypeError, match="limit must be an int"):
            WorkBudget(bad)  # type: ignore[arg-type]

    bad_limits: tuple[object, ...] = (1.0, 1.5, "1", object(), None)
    for bad in bad_limits:
        with pytest.raises(TypeError, match="limit must be an int"):
            WorkBudget(bad)  # type: ignore[arg-type]

    for bad_int in (0, -1, -100):
        with pytest.raises(ValueError, match="limit must be a positive integer"):
            WorkBudget(bad_int)


def test_work_budget_repr_and_in_use() -> None:
    budget = WorkBudget(3)
    assert budget.in_use == 0
    assert repr(budget) == (
        f"<trio.WorkBudget at {id(budget):#x}, 0/3 in use, 0 waiting>"
    )

    async def main() -> None:
        await budget.acquire()
        assert budget.in_use == 1
        assert "1/3 in use" in repr(budget)
        budget.release()
        assert budget.in_use == 0

    trio.run(main)


def test_work_budget_is_final() -> None:
    with pytest.raises(TypeError):

        class Sub(WorkBudget):  # type: ignore[misc]
            pass


async def test_acquire_wakes_waiter_when_slot_freed() -> None:
    budget = WorkBudget(1)
    await budget.acquire()
    got_slot = trio.Event()

    async def waiter() -> None:
        await budget.acquire()
        try:
            got_slot.set()
        finally:
            budget.release()

    async with trio.open_nursery() as nursery:
        nursery.start_soon(waiter)
        await wait_all_tasks_blocked()
        assert not got_slot.is_set()
        assert budget.in_use == 1
        budget.release()
        await got_slot.wait()

    assert budget.in_use == 0


async def test_acquire_is_fifo_by_queue_order() -> None:
    budget = WorkBudget(3)
    for _ in range(3):
        await budget.acquire()
    assert budget.in_use == 3

    woken_tasks: list[object] = []
    done = trio.Event()

    async def waiter() -> None:
        await budget.acquire()
        try:
            woken_tasks.append(trio.lowlevel.current_task())
            await done.wait()
        finally:
            budget.release()

    async with trio.open_nursery() as nursery:
        for _ in range(3):
            nursery.start_soon(waiter)
        await wait_all_tasks_blocked()
        # the queue defines the expected (FIFO) wake order
        queued_tasks = list(budget._waiters)
        assert len(queued_tasks) == 3

        for _ in range(3):
            budget.release()
            await wait_all_tasks_blocked()

        assert woken_tasks == [w.task for w in queued_tasks]
        # the slot is handed straight to the waiter, so in_use never dips
        assert budget.in_use == 3
        nursery.cancel_scope.cancel()

    assert budget.in_use == 0


async def test_cancel_while_waiting_takes_no_slot() -> None:
    budget = WorkBudget(1)
    await budget.acquire()

    got_slot = trio.Event()

    async def waiter(cancel_scope: trio.CancelScope) -> None:
        with cancel_scope:
            await budget.acquire()
            got_slot.set()
            budget.release()

    cancel_scope = trio.CancelScope()
    async with trio.open_nursery() as nursery:
        nursery.start_soon(waiter, cancel_scope)
        await wait_all_tasks_blocked()
        cancel_scope.cancel()
        await wait_all_tasks_blocked()
        assert not got_slot.is_set()
        # the cancelled waiter never took a slot ...
        assert budget.in_use == 1
        # ... so releasing ours makes the budget fully available
        budget.release()
        assert budget.in_use == 0


async def test_cancel_on_entry_before_acquiring() -> None:
    budget = WorkBudget(1)

    with trio.CancelScope() as cancel_scope:
        cancel_scope.cancel()
        with pytest.raises(trio.Cancelled):
            await budget.acquire()

    assert budget.in_use == 0


async def test_in_use_counts_slots_acquired_but_not_yet_running() -> None:
    # The slot is taken before the worker thread starts, so in_use must
    # already be 1 even before the thread function begins running.
    budget = WorkBudget(1)
    thread_started = threading.Event()
    release_thread = threading.Event()
    observed: list[int] = []

    def fn() -> None:
        thread_started.set()
        release_thread.wait(5)

    async with trio.open_nursery() as nursery:
        nursery.start_soon(partial(trio.to_thread.run_sync, fn, work_budget=budget))
        # poll without blocking the event loop, so the run_sync task gets a
        # chance to take the slot and start the worker thread
        while not thread_started.is_set():  # noqa: ASYNC110
            await trio.sleep(0.01)
        observed.append(budget.in_use)
        release_thread.set()

    assert observed == [1]
    assert budget.in_use == 0


async def test_to_thread_enforces_budget() -> None:
    budget = WorkBudget(2)
    gate = threading.Event()
    lock = threading.Lock()
    running = 0
    high_water = 0
    total = 6
    started = 0

    def fn() -> None:
        nonlocal running, high_water, started
        with lock:
            running += 1
            high_water = max(high_water, running)
            started += 1
        gate.wait(5)
        with lock:
            running -= 1

    async with trio.open_nursery() as nursery:
        for _ in range(total):
            nursery.start_soon(partial(trio.to_thread.run_sync, fn, work_budget=budget))
        while started != 2:  # noqa: ASYNC110
            await trio.sleep(0.01)
        assert budget.in_use == 2
        gate.set()

    assert high_water == 2
    assert started == total
    assert budget.in_use == 0


async def test_to_thread_no_budget_is_unaffected() -> None:
    # omitting work_budget (or passing None) must keep working as before
    assert await trio.to_thread.run_sync(lambda: 7) == 7
    assert await trio.to_thread.run_sync(lambda: 8, work_budget=None) == 8


async def test_to_thread_bad_budget_type() -> None:
    bad_budgets: tuple[object, ...] = (1, "x", object())
    for bad in bad_budgets:
        with pytest.raises(TypeError, match="work_budget"):
            await trio.to_thread.run_sync(
                lambda: None,
                work_budget=bad,  # type: ignore[arg-type]
            )


async def test_to_thread_returns_and_raises_unchanged() -> None:
    class Boom(Exception):
        pass

    def fn(fail: bool) -> int:
        if fail:
            raise Boom
        return 42

    assert await trio.to_thread.run_sync(fn, False, work_budget=WorkBudget(1)) == 42
    with pytest.raises(Boom):
        await trio.to_thread.run_sync(fn, True, work_budget=WorkBudget(1))


async def test_to_thread_releases_slot_after_fn_finishes() -> None:
    budget = WorkBudget(1)

    def slow() -> None:
        # while the function runs, the slot is still borrowed
        assert budget.in_use == 1

    await trio.to_thread.run_sync(slow, work_budget=budget)
    assert budget.in_use == 0


async def test_to_thread_start_failure_returns_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    budget = WorkBudget(1)

    def bad_start(self: object, *args: object) -> NoReturn:
        raise RuntimeError("cannot spawn thread")

    monkeypatch.setattr(
        trio._core._thread_cache.ThreadCache, "start_thread_soon", bad_start
    )
    with pytest.raises(RuntimeError, match="cannot spawn thread"):
        await trio.to_thread.run_sync(lambda: None, work_budget=budget)
    assert budget.in_use == 0


async def test_to_thread_budget_is_independent_of_limiter() -> None:
    budget = WorkBudget(1)
    # a generous CapacityLimiter must not loosen the budget
    limiter = trio.CapacityLimiter(10)
    gate = threading.Event()
    lock = threading.Lock()
    running = 0
    high_water = 0
    started = 0

    def fn() -> None:
        nonlocal running, high_water, started
        with lock:
            running += 1
            high_water = max(high_water, running)
            started += 1
        gate.wait(5)
        with lock:
            running -= 1

    async with trio.open_nursery() as nursery:
        for _ in range(4):
            nursery.start_soon(
                partial(
                    trio.to_thread.run_sync,
                    fn,
                    limiter=limiter,
                    work_budget=budget,
                )
            )
        while started != 1:  # noqa: ASYNC110
            await trio.sleep(0.01)
        assert budget.in_use == 1
        gate.set()

    assert high_water == 1
    assert budget.in_use == 0


def test_abandoned_thread_keeps_slot_until_fn_finishes_even_after_run() -> None:
    budget = WorkBudget(1)
    fn_started = threading.Event()
    release_fn = threading.Event()

    async def abandoned() -> None:
        def abandoned_fn() -> None:
            fn_started.set()
            release_fn.wait(5)

        async def child() -> None:
            with trio.move_on_after(0.1):
                await trio.to_thread.run_sync(
                    abandoned_fn,
                    abandon_on_cancel=True,
                    work_budget=budget,
                )

        async with trio.open_nursery() as nursery:
            nursery.start_soon(child)

    runner = threading.Thread(target=trio.run, args=(abandoned,))
    runner.start()
    assert fn_started.wait(5)
    runner.join(5)
    assert not runner.is_alive()
    # the originating trio.run() has finished, but the function still runs,
    # so the slot stays borrowed
    assert budget.in_use == 1
    release_fn.set()
    runner.join(5)

    # once the function ends, a waiter in another run can proceed
    async def follow_up() -> None:
        assert budget.in_use == 0
        await trio.to_thread.run_sync(lambda: None, work_budget=budget)
        assert budget.in_use == 0

    trio.run(follow_up)


def test_budget_shared_between_concurrent_runs_in_separate_threads() -> None:
    budget = WorkBudget(2)
    gate = threading.Event()
    lock = threading.Lock()
    running = 0
    high_water = 0

    def fn() -> None:
        nonlocal running, high_water
        with lock:
            running += 1
            high_water = max(high_water, running)
        gate.wait(5)
        with lock:
            running -= 1

    async def main() -> None:
        async with trio.open_nursery() as nursery:
            for _ in range(3):
                nursery.start_soon(
                    partial(trio.to_thread.run_sync, fn, work_budget=budget)
                )
            await trio.sleep(0.5)

    runners = [threading.Thread(target=trio.run, args=(main,)) for _ in range(2)]
    for runner in runners:
        runner.start()
    threading.Event().wait(1.0)
    with lock:
        assert running == 2
        assert high_water <= 2
    assert budget.in_use == 2
    gate.set()
    for runner in runners:
        runner.join(10)
    assert budget.in_use == 0


def test_in_use_readable_from_any_thread() -> None:
    budget = WorkBudget(1)
    fn_started = threading.Event()
    release_fn = threading.Event()
    seen_from_thread: list[int] = []

    def fn() -> None:
        seen_from_thread.append(budget.in_use)
        fn_started.set()
        release_fn.wait(5)

    async def main() -> None:
        await trio.to_thread.run_sync(fn, work_budget=budget)

    runner = threading.Thread(target=trio.run, args=(main,))
    runner.start()
    assert fn_started.wait(5)
    assert seen_from_thread == [1]
    release_fn.set()
    runner.join(5)


def test_slot_released_in_one_run_wakes_waiter_in_another_run() -> None:
    budget = WorkBudget(1)
    hold_started = threading.Event()
    release_holder = threading.Event()
    waiter_started = threading.Event()
    waiter_done = threading.Event()

    def holder() -> None:
        hold_started.set()
        release_holder.wait(5)

    async def run_holding_slot() -> None:
        # takes the only slot, in run A
        await trio.to_thread.run_sync(holder, work_budget=budget)

    async def run_waiting_for_slot() -> None:
        waiter_started.set()
        await trio.to_thread.run_sync(lambda: None, work_budget=budget)
        waiter_done.set()

    holder_run = threading.Thread(target=trio.run, args=(run_holding_slot,))
    holder_run.start()
    assert hold_started.wait(5)
    assert budget.in_use == 1

    waiter_run = threading.Thread(target=trio.run, args=(run_waiting_for_slot,))
    waiter_run.start()
    assert waiter_started.wait(5)
    threading.Event().wait(0.3)
    assert not waiter_done.is_set()

    # run A's worker releases the slot from its own thread; run B's waiter,
    # in a different trio.run on another OS thread, must be woken
    release_holder.set()
    assert waiter_done.wait(5)
    holder_run.join(5)
    waiter_run.join(5)
    assert budget.in_use == 0


async def test_run_process_spawn_failure_returns_slot() -> None:
    budget = WorkBudget(1)
    with pytest.raises(FileNotFoundError):
        await trio.run_process(["/nonexistent/command-xyz"], work_budget=budget)
    assert budget.in_use == 0


async def test_open_process_spawn_failure_returns_slot() -> None:
    budget = WorkBudget(1)
    with pytest.raises(FileNotFoundError):
        await trio.lowlevel.open_process(
            ["/nonexistent/command-xyz"], work_budget=budget
        )
    assert budget.in_use == 0


async def test_run_process_bad_budget_type() -> None:
    bad_budget: object = 4
    with pytest.raises(TypeError, match="work_budget"):
        await trio.run_process(
            EXIT_TRUE,
            work_budget=bad_budget,  # type: ignore[call-overload]
        )


async def test_run_process_holds_slot_until_cleanup_finishes() -> None:
    budget = WorkBudget(1)

    async with trio.open_nursery() as nursery:
        proc = await nursery.start(
            partial(
                trio.run_process,
                SLEEP(30),
                work_budget=budget,
                check=False,
            )
        )
        # the Process is handed back while still running, and the slot stays
        # borrowed until the run_process task finishes cleaning up
        assert budget.in_use == 1
        proc.terminate()

    # the nursery awaited the full cleanup before the slot came back
    assert budget.in_use == 0


async def test_run_process_direct_call_returns_completed_process() -> None:
    budget = WorkBudget(1)
    result = await trio.run_process(EXIT_TRUE, work_budget=budget)
    assert result.returncode == 0
    assert budget.in_use == 0


async def test_run_process_called_process_error_unchanged() -> None:
    import subprocess

    budget = WorkBudget(1)
    with pytest.raises(subprocess.CalledProcessError) as excinfo:
        await trio.run_process(EXIT_FALSE, work_budget=budget)
    assert excinfo.value.returncode == 1
    assert budget.in_use == 0


async def test_run_process_releases_slot_after_cancellation() -> None:
    budget = WorkBudget(1)
    with trio.move_on_after(0.5) as cancel_scope:
        await trio.run_process(SLEEP(30), work_budget=budget)
    assert cancel_scope.cancelled_caught
    assert budget.in_use == 0


async def test_deliver_cancel_delays_slot_release() -> None:
    budget = WorkBudget(1)
    proceed = trio.Event()
    deliver_started = trio.Event()

    async def slow_deliver_cancel(proc: trio.Process) -> None:
        proc.terminate()
        deliver_started.set()
        await proceed.wait()

    async with trio.open_nursery() as nursery:
        nursery.start_soon(
            partial(
                trio.run_process,
                SLEEP(30),
                work_budget=budget,
                deliver_cancel=slow_deliver_cancel,
            )
        )
        await wait_all_tasks_blocked()
        assert budget.in_use == 1
        nursery.cancel_scope.cancel()
        await deliver_started.wait()
        # the (shielded) cancellation cleanup is still running, so the slot
        # for this subprocess is still borrowed
        assert budget.in_use == 1
        proceed.set()

    assert budget.in_use == 0


async def test_open_process_spawn_thread_uses_budget() -> None:
    # open_process only holds the slot while spawning (inside its internal
    # to_thread.run_sync), not for the process lifetime.
    budget = WorkBudget(1)
    proc = await trio.lowlevel.open_process(EXIT_TRUE, work_budget=budget)
    assert budget.in_use == 0
    await proc.wait()
    assert budget.in_use == 0

"""Frames shared out among processes: the results come in the order of the frames and are the same as when one
process looks at all of them; when the processes fail, the work is finished in the first process."""
import os

import pytest

import pool_helpers
from eyetrack import parallel
from eyetrack.parallel import pipelined, worker_count


def test_results_come_in_the_order_of_the_items_however_long_each_took():
    assert list(pipelined(range(40), pool_helpers.slow_twice, 3)) == [2 * i for i in range(40)]
    assert list(pipelined(iter([1, 4, 9]), pool_helpers.twice, 1)) == [2, 8, 18]          # one process: no pool at all
    assert list(pipelined(iter([]), pool_helpers.twice, 4)) == []


def test_large_items_cross_unchanged():
    # From ten bytes to 400 KB: a frame of a recording is in between.
    items = [bytes([i % 251]) * (10 + (i * 9973) % 400000) for i in range(60)]
    for workers in (1, 3):
        assert list(pipelined(iter(items), pool_helpers.unchanged, workers)) == items


@pytest.mark.parametrize('work', [pool_helpers.one_dies, pool_helpers.all_die], ids=['one process dies', 'all die'])
def test_when_the_processes_die_the_rest_is_done_in_the_first_process(work, capsys):
    items = [bytes([i % 251]) * 200000 for i in range(90)]
    assert list(pipelined(iter(items), work, 3)) == items
    assert 'could not be used' in capsys.readouterr().out


def test_what_a_frame_fails_with_is_raised_here():
    with pytest.raises(ValueError, match='Cannot decode scene 7'):
        list(pipelined(range(20), pool_helpers.refuse, 3))
    with pytest.raises(ValueError, match='Cannot decode scene 7'):
        list(pipelined(range(20), pool_helpers.refuse, 1))
    assert list(pipelined(range(5), pool_helpers.refuse, 1)) == [0, 1, 2, 3, 4]        # nothing wrong: every frame comes


def test_work_that_cannot_be_sent_to_the_processes_is_refused_at_once():
    def local(item):return item          # a function of inside another function cannot be sent to a process
    with pytest.raises(AttributeError):
        list(pipelined(range(10), local, 2))              # before any process is started, so nothing is left behind
    assert list(pipelined(range(3), local, 1)) == [0, 1, 2]                            # with one process it need not be sent


def test_a_caller_that_stops_early_leaves_nothing_running():
    seen = []
    for item in pipelined(range(200), pool_helpers.slow_twice, 2):
        seen.append(item)
        if len(seen) == 10: break
    assert seen == [0, 2, 4, 6, 8, 10, 12, 14, 16, 18]
    assert list(pipelined(range(10), pool_helpers.twice, 2)) == [0, 2, 4, 6, 8, 10, 12, 14, 16, 18]


def test_the_number_of_processes_comes_from_the_environment_or_the_machine(monkeypatch):
    monkeypatch.delenv('EYETRACK_WORKERS', raising=False)
    assert 1 <= worker_count() <= min(parallel.MOST, os.cpu_count() or 1)
    monkeypatch.setenv('EYETRACK_WORKERS', '3'); assert worker_count() == 3
    monkeypatch.setenv('EYETRACK_WORKERS', '0'); assert worker_count() > 1                 # nothing said: what the machine has
    monkeypatch.setenv('EYETRACK_WORKERS', 'three'); assert worker_count() > 1
    monkeypatch.setenv('EYETRACK_WORKERS', '-4'); assert worker_count() == 1
    monkeypatch.setenv('EYETRACK_WORKERS', '1'); assert worker_count() == 1

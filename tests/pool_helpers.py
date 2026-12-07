"""Work for the tests of ``eyetrack.parallel``. The functions live in a module of their own, not in a test
file: a process of the pool has to be able to import them by name."""
import multiprocessing
import os
import random
import time

SEEN = [0]


def unchanged(item):return item


def refuse(item):
    """The seventh item is a frame that cannot be decoded."""
    if item == 7: raise ValueError('Cannot decode scene 7')
    return item


def twice(item):return item * 2


def slow_twice(item):
    """Answers after a wait of its own, so that the items are finished in another order than they came."""
    time.sleep(random.random() * .02)
    return item * 2


def one_dies(item):
    """The first process of the pool to reach its fifth item dies on it. Asked in the first process, it answers."""
    if multiprocessing.current_process().name == 'MainProcess':return item
    SEEN[0] += 1
    if SEEN[0] == 5:os._exit(1)
    return item


def all_die(item):
    """Every process of the pool dies on its second item; the items are large, as frames are."""
    if multiprocessing.current_process().name == 'MainProcess':return item
    SEEN[0] += 1
    if SEEN[0] == 2:os._exit(1)
    return item

import numpy as np
import pytest

from autodub.audio.room import ECHO_LEVEL, Room


def test_a_voice_fades_into_the_room_instead_of_ending_at_once() -> None:
    room = Room()
    noise = np.random.default_rng(1).normal(0, 0.1, 48_000).astype(np.float32)
    voice = room.place(noise)
    echo = room.place(np.zeros(4800, np.float32))
    share = np.sqrt((echo[:480] ** 2).mean()) / np.sqrt((voice**2).mean())
    assert 0.3 * ECHO_LEVEL < share < 1.5 * ECHO_LEVEL
    assert room.place(np.zeros(9600, np.float32))[-480:] == pytest.approx(0, abs=1e-6)


def test_the_size_of_the_blocks_makes_no_difference() -> None:
    noise = np.random.default_rng(1).normal(0, 0.1, 4800).astype(np.float32)
    small, large = Room(), Room()
    in_blocks = np.concatenate([small.place(block) for block in noise.reshape(-1, 480)])
    assert in_blocks == pytest.approx(large.place(noise), abs=1e-6)

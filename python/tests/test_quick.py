"""The quicker plumbing must deliver exactly what stock ML-Agents delivers."""
import threading

import numpy as np
import pytest
from mlagents.trainers.buffer import AgentBuffer, BufferKey, ObservationKeyPrefix
from mlagents_envs import rpc_utils
from mlagents_envs.base_env import ActionSpec, BehaviorSpec, DimensionProperty, ObservationSpec, ObservationType
from mlagents_envs.communicator_objects.unity_message_pb2 import UnityMessageProto
from mlagents_envs.exception import UnityObservationException

from rocketcar import quick

SPEC = BehaviorSpec([ObservationSpec((89,), (DimensionProperty.NONE,), ObservationType.DEFAULT, "all")], ActionSpec(8, ()))


@pytest.fixture(autouse=True)
def restore():
    was_on = bool(quick.originals)
    yield
    (quick.install if was_on else quick.uninstall)()


def message(cars=40, size=89, special=None) -> bytes:
    """What Unity sends for one decision."""
    dice = np.random.default_rng(5)
    m = UnityMessageProto()
    for i in range(cars):
        info = m.unity_output.rl_output.agentInfos["RocketCar?team=0"].value.add(reward=float(dice.normal()), done=i % 7 == 0, id=i)
        obs = info.observations.add(shape=[size])
        values = dice.normal(size=size) * 10.0 ** dice.integers(-40, 20, size)      # from below the smallest normal float up
        values[:3] = 0.0, -0.0, 1.0
        if special is not None and i == 3:
            values[5] = special
        obs.float_data.data.extend(np.float32(values).tolist())
    m.header.status = 200
    return m.SerializeToString()


def steps(data: bytes):
    decoded = UnityMessageProto.FromString(data)
    agents = decoded.unity_output.rl_output.agentInfos["RocketCar?team=0"].value
    return decoded, rpc_utils.steps_from_proto(agents, SPEC)


def test_decodes_the_same_numbers_to_the_last_bit():
    data = message()
    quick.uninstall()
    stock, (stock_waiting, stock_ended) = steps(data)
    quick.install()
    ours, (waiting, ended) = steps(data)
    assert ours == stock
    assert ours.SerializeToString() == data
    for a, b in ((waiting, stock_waiting), (ended, stock_ended)):
        assert a.obs[0].dtype == b.obs[0].dtype and a.obs[0].shape == b.obs[0].shape
        assert a.obs[0].tobytes() == b.obs[0].tobytes()
        assert a.reward.tobytes() == b.reward.tobytes()
        np.testing.assert_array_equal(a.agent_id, b.agent_id)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_still_refuses_broken_numbers(value):
    quick.install()
    with pytest.raises(RuntimeError, match="observations"):
        steps(message(special=value))


def test_still_explains_a_wrong_size_and_a_cut_message():
    quick.install()
    with pytest.raises(UnityObservationException):
        steps(message(size=88))
    with pytest.raises(Exception, match="(?i)truncated|parsing"):
        UnityMessageProto.FromString(message()[:-30])


def filled(steps_: int) -> AgentBuffer:
    buffer = AgentBuffer()
    for i in range(steps_):
        buffer[(ObservationKeyPrefix.OBSERVATION, 0)].append(np.full(3, i, dtype=np.float32))
        buffer[BufferKey.MASKS].append(float(i))
        buffer[BufferKey.ENVIRONMENT_REWARDS].append(-i)
    return buffer


@pytest.mark.parametrize("length, sequence", [(500, 1), (1, 1), (512, 8)])
def test_shuffles_in_the_same_order_from_the_same_random_numbers(length, sequence):
    results = []
    for switch in (quick.uninstall, quick.install):
        switch()
        buffer = filled(length)
        np.random.seed(11)
        for _ in range(3):
            buffer.shuffle(sequence)
        order = [int(v) for v in buffer[BufferKey.MASKS]]
        assert [int(v[0]) for v in buffer[(ObservationKeyPrefix.OBSERVATION, 0)]] == order
        assert [-v for v in buffer[BufferKey.ENVIRONMENT_REWARDS]] == order
        results.append((order, np.random.random()))
    assert results[0] == results[1]
    assert sorted(results[1][0]) == list(range(length))


def test_the_pipe_keeps_order_and_wakes_the_other_side():
    a, b = quick.pipe()
    assert not a.poll(0.01)
    received = []
    reader = threading.Thread(target=lambda: received.extend(b.recv() for _ in range(3)))
    reader.start()
    for item in "abc":
        a.send(item)
    reader.join(2)
    assert received == ["a", "b", "c"]
    b.send("answer")
    assert a.poll(1) and a.recv() == "answer"


def test_closing_the_pipe_still_delivers_what_was_sent():
    a, b = quick.pipe()
    a.send("goodbye")
    a.close()
    assert b.recv() == "goodbye"
    with pytest.raises(EOFError):
        b.recv()
    with pytest.raises(OSError):
        a.send("too late")

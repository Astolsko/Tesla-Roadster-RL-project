"""The same data through ML-Agents in less time. Nothing about the learning changes.

On this Mac the pinned protobuf is pure Python, and ML-Agents decodes every message from Unity twice and encodes it once in
between, only to hand it from one thread to another. Unity spent 89% of its time waiting for that. `install()` replaces, in
the running process only:

- the pipe between the two threads, by one that hands over the object itself;
- the decoding of the observations, one float at a time, by one call for the whole array;
- the shuffling of the experience buffer, by a faster one that gives the same order from the same random numbers.

`tests/test_quick.py` compares each of them with the original.
"""
import operator
import struct
import threading
from collections import deque

import numpy as np
from google.protobuf.internal import decoder, encoder, wire_format
from google.protobuf.message import DecodeError
from mlagents.trainers.buffer import AgentBuffer
from mlagents_envs import rpc_communicator, rpc_utils
from mlagents_envs.communicator_objects.observation_pb2 import ObservationProto


# ---- between the threads

class End:
    """One end of a pipe inside one process, with the parts of multiprocessing.Pipe that ML-Agents uses."""

    def __init__(self):
        self.arrived = threading.Condition()
        self.waiting = deque()
        self.closed = False
        self.other: "End"

    def send(self, item) -> None:
        if self.closed:
            raise OSError("handle is closed")
        with self.other.arrived:
            self.other.waiting.append(item)
            self.other.arrived.notify()

    def poll(self, timeout: float = 0.0) -> bool:
        with self.arrived:
            return self.arrived.wait_for(lambda: self.waiting or self.other.closed, timeout)

    def recv(self):
        with self.arrived:
            self.arrived.wait_for(lambda: self.waiting or self.other.closed)
            if not self.waiting:
                raise EOFError
            return self.waiting.popleft()

    def close(self) -> None:
        self.closed = True
        with self.other.arrived:
            self.other.arrived.notify()


def pipe() -> tuple[End, End]:
    a, b = End(), End()
    a.other, b.other = b, a
    return a, b


# ---- decoding

FLOATS = ObservationProto.FloatData.DESCRIPTOR.fields_by_name["data"]


def decode_floats(buffer, pos, end, message, field_dict):
    """Reads a packed list of floats at once. Same contract as the decoders in google.protobuf.internal.decoder."""
    size, pos = decoder._DecodeVarint(buffer, pos)
    stop = pos + size
    if stop > end or size % 4:
        raise DecodeError("Truncated message.")
    values = field_dict.get(FLOATS)
    if values is None:
        values = field_dict.setdefault(FLOATS, FLOATS._default_constructor(message))
    values._values.extend(struct.unpack(f"<{size // 4}f", buffer[pos:stop]))
    return stop


def observations(index, spec, agents) -> np.ndarray:
    """rpc_utils._process_rank_one_or_two_observation, reading plain lists instead of protobuf's slow containers."""
    lists = [agent.observations[index].float_data.data._values for agent in agents]
    size = int(np.prod(spec.shape))
    if not lists or any(len(values) != size for values in lists):
        return originals["observations"](index, spec, agents)       # nobody there, or an error that it explains better
    batch = np.array(lists, dtype=np.float32).reshape((len(lists),) + tuple(spec.shape))
    rpc_utils._raise_on_nan_and_inf(batch, "observations")
    return batch


# ---- shuffling

def shuffle(buffer, sequence_length: int, key_list=None) -> None:
    """AgentBuffer.shuffle for sequences of one step."""
    keys = list(buffer._fields.keys()) if key_list is None else key_list
    if sequence_length != 1 or not buffer.check_length(keys) or len(buffer[keys[0]]) < 2:
        return originals["shuffle"](buffer, sequence_length, key_list)
    order = np.arange(len(buffer[keys[0]]))
    np.random.shuffle(order)
    pick = operator.itemgetter(*order.tolist())
    for key in keys:
        buffer[key][:] = pick(list(buffer[key]))     # ML-Agents' own list type answers every single index in Python


# ---- switching it on and off

FLOATS_TAG = encoder.TagBytes(FLOATS.number, wire_format.WIRETYPE_LENGTH_DELIMITED)
originals = {}


def install() -> None:
    """Call it before the first environment is made. A second call does nothing."""
    if originals:
        return
    decoders = getattr(ObservationProto.FloatData, "_decoders_by_tag", {})
    if FLOATS_TAG not in decoders:
        raise RuntimeError("this protobuf is not the pure Python one that quick.py was written for")
    originals.update(pipe=rpc_communicator.Pipe, observations=rpc_utils._process_rank_one_or_two_observation,
                     floats=decoders[FLOATS_TAG], shuffle=AgentBuffer.shuffle)
    rpc_communicator.Pipe = pipe
    rpc_utils._process_rank_one_or_two_observation = observations
    decoders[FLOATS_TAG] = (decode_floats, *originals["floats"][1:])
    AgentBuffer.shuffle = shuffle


def uninstall() -> None:
    """Back to stock ML-Agents, for the tests and for comparisons."""
    if originals:
        rpc_communicator.Pipe = originals["pipe"]
        rpc_utils._process_rank_one_or_two_observation = originals["observations"]
        ObservationProto.FloatData._decoders_by_tag[FLOATS_TAG] = originals["floats"]
        AgentBuffer.shuffle = originals["shuffle"]
        originals.clear()


# ---- for training

def worker(*args) -> None:
    """The function that runs in every environment process."""
    from mlagents.trainers import subprocess_env_manager
    install()
    subprocess_env_manager.worker(*args)


def main() -> None:
    """mlagents-learn, with all of this in the trainer and in its environment processes."""
    from mlagents.trainers import learn, subprocess_env_manager
    from rocketcar import quick        # not __main__, which the new processes could not import by that name
    quick.install()
    subprocess_env_manager.worker = quick.worker
    learn.main()


if __name__ == "__main__":
    main()

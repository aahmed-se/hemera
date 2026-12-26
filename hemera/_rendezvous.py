"""Explicit rendezvous on a trusted IPv4 training network."""
from contextlib import ExitStack
import errno
from ipaddress import IPv4Address
import math
import socket
import struct
from time import monotonic, sleep

from .distributed import ProcessGroup, _receive

_HELLO = struct.Struct("!8sIIQ")
_VERSION = b"Hemera01"


def _remaining(deadline):
    timeout = deadline - monotonic()
    if timeout <= 0:
        raise TimeoutError("Timed out waiting for the training group")
    return timeout


def _ipv4(value):
    if not isinstance(value, str):
        raise ValueError("Expected a numeric IPv4 address")
    ip = IPv4Address(value)
    if ip.is_unspecified or ip.is_multicast or int(ip) == 0xffffffff:
        raise ValueError("Choose a specific unicast address on the training network")
    return str(ip)


def _tcp():
    stream = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        stream.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        stream.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        return stream
    except BaseException:
        stream.close()
        raise


def _dial(factory, master, local_addr, deadline):
    while True:
        stream = factory()
        try:
            if local_addr:
                stream.bind((local_addr, 0))
            stream.settimeout(_remaining(deadline))
            stream.connect(master)
            return stream
        except OSError as exc:
            stream.close()
            if exc.errno not in (errno.ECONNREFUSED, errno.ECONNRESET, errno.ETIMEDOUT):
                raise
            sleep(min(.08, _remaining(deadline)))
        except BaseException:
            stream.close()
            raise


def _accept(listener, stack, world_size, job_id, deadline):
    peers = {}
    while len(peers) < world_size - 1:
        listener.settimeout(_remaining(deadline))
        stream, _ = listener.accept()
        stack.callback(stream.close)
        stream.settimeout(_remaining(deadline))
        hello = bytearray(_HELLO.size)
        _receive(stream, hello)
        version, rank, size, job = _HELLO.unpack(hello)
        if (version != _VERSION or size != world_size or job != job_id or
                not 0 < rank < size or rank in peers):
            raise ValueError("Mismatched job, world size, version or duplicate rank")
        peers[rank] = stream
    ordered = [peers[i] for i in range(1, world_size)]
    for stream in ordered:
        stream.settimeout(_remaining(deadline))
        stream.sendall(b"1")
    return ordered


def connect(rank, world_size, *, master_addr, master_port, transport, local_addr, job_id, timeout):
    if (type(world_size) is not int or type(rank) is not int or not 0 <= rank < world_size <= 0xffffffff or
            world_size < 2 or type(master_port) is not int or not 0 < master_port < 65536 or
            type(job_id) is not int or not 0 <= job_id < 2**64 or not math.isfinite(timeout) or timeout <= 0):
        raise ValueError("Invalid rank, world size, port, job ID or timeout")
    master = (_ipv4(master_addr), master_port)
    if local_addr is not None:
        local_addr = _ipv4(local_addr)
        if not rank and local_addr != master[0]:
            raise ValueError("Rank zero binds the master address")
    if transport == "rdma":
        from . import rdma
        if not rdma.devices():
            raise rdma.RDMAUnavailable("No verbs devices detected. Check the RDMA provider and /dev/infiniband")
        factory = rdma._Socket
    elif transport == "tcp":
        factory = _tcp
    else:
        raise ValueError("Choose rdma or tcp transport")
    deadline = monotonic() + timeout
    with ExitStack() as stack:
        if rank:
            stream = _dial(factory, master, local_addr, deadline)
            stack.callback(stream.close)
            stream.settimeout(_remaining(deadline))
            stream.sendall(_HELLO.pack(_VERSION, rank, world_size, job_id))
            stream.settimeout(_remaining(deadline))
            reply = bytearray(1)
            _receive(stream, reply)
            if reply != b"1":
                raise ConnectionError("Unexpected training group response")
            streams = [stream]
        else:
            listener = factory()
            try:
                listener.bind(master)
                listener.listen(world_size - 1)
                streams = _accept(listener, stack, world_size, job_id, deadline)
            finally:
                listener.close()
        group = ProcessGroup(rank, world_size, streams, timeout=timeout)
        stack.pop_all()
        return group

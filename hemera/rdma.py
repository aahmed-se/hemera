"""Optional Linux rdma-core transport. Host buffers only, via reliable rsockets."""
import ctypes as ct
import errno
from functools import lru_cache
import math
import os
from pathlib import Path
import select
import socket
import struct
import sys
from time import monotonic


class RDMAUnavailable(OSError):
    """The requested Linux RDMA interface is unavailable."""


class _PollFD(ct.Structure):
    _fields_ = [("fd", ct.c_int), ("events", ct.c_short), ("revents", ct.c_short)]


def _function(library, name, result, *args):
    fn = getattr(library, name)
    fn.restype = result
    fn.argtypes = args
    return fn


@lru_cache(maxsize=1)
def _libraries() -> tuple[ct.CDLL, ct.CDLL]:
    if sys.platform != "linux":
        raise RDMAUnavailable("RDMA requires Linux with rdma-core, libibverbs and librdmacm")
    try:
        verbs = ct.CDLL("libibverbs.so.1", use_errno=True)
        cm = ct.CDLL("librdmacm.so.1", use_errno=True)
        i, u, ptr, size = ct.c_int, ct.c_uint, ct.c_void_p, ct.c_size_t
        _function(verbs, "ibv_get_device_list", ct.POINTER(ptr), ct.POINTER(i))
        _function(verbs, "ibv_get_device_name", ct.c_char_p, ptr)
        _function(verbs, "ibv_free_device_list", None, ct.POINTER(ptr))
        _function(cm, "rsocket", i, i, i, i)
        _function(cm, "rbind", i, i, ptr, u)
        _function(cm, "rlisten", i, i, i)
        _function(cm, "raccept", i, i, ptr, ct.POINTER(u))
        _function(cm, "rconnect", i, i, ptr, u)
        _function(cm, "rfcntl", i, i, i)  # last argument is variadic
        _function(cm, "rpoll", i, ct.POINTER(_PollFD), ct.c_ulong, i)
        _function(cm, "rgetsockopt", i, i, i, i, ptr, ct.POINTER(u))
        _function(cm, "rsend", ct.c_ssize_t, i, ptr, size, i)
        _function(cm, "rrecv", ct.c_ssize_t, i, ptr, size, i)
        _function(cm, "rclose", i, i)
        return verbs, cm
    except (OSError, AttributeError) as exc:
        raise RDMAUnavailable(f"Install Linux rdma-core with rsockets and a verbs provider ({exc})") from exc


def _error(op, code=None):
    number = code or ct.get_errno() or errno.EIO
    return OSError(number, f"RDMA {op} failed: {os.strerror(number)}")


def devices() -> tuple[str, ...]:
    """Enumerate devices through the local verbs providers. An empty tuple means none."""
    verbs, _ = _libraries()
    count = ct.c_int()
    items = verbs.ibv_get_device_list(ct.byref(count))
    if not items:
        raise _error("device enumeration")
    try:
        return tuple(os.fsdecode(verbs.ibv_get_device_name(items[i])) for i in range(count.value))
    finally:
        verbs.ibv_free_device_list(items)


def ports() -> list[dict[str, str]]:
    """Report visible verbs ports. The Linux RDMA connection manager chooses the route."""
    rows = []
    for name in devices():
        root = Path("/sys/class/infiniband") / name / "ports"
        if not root.is_dir():
            continue
        for port in sorted(root.iterdir()):
            row = {"device": name, "port": port.name}
            for field in ("state", "link_layer", "rate"):
                try:
                    row[field] = (port / field).read_text().strip()
                except OSError:
                    row[field] = "unknown"
            rows.append(row)
    return rows


def _address(endpoint):
    host, port = endpoint
    # Linux sockaddr_in has a native family and network-order port/address.
    return struct.pack("=H", socket.AF_INET) + struct.pack("!H", port) + socket.inet_pton(socket.AF_INET, host) + bytes(8)


def _checked(op, result):
    if result < 0:
        raise _error(op)
    return result


class _Socket:
    """A nonblocking rdma-core descriptor. It cannot be used with POSIX socket I/O."""
    transport = "RDMA (rdma-core rsockets)"

    def __init__(self, fd=None):
        _, self.api = _libraries()
        import fcntl
        self.timeout = 60.
        self.fd = _checked("rsocket", self.api.rsocket(socket.AF_INET, socket.SOCK_STREAM, 0)) if fd is None else fd
        try:
            _checked("rfcntl", self.api.rfcntl(self.fd, fcntl.F_SETFL, ct.c_int(os.O_NONBLOCK)))
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.fd >= 0:
            fd, self.fd = self.fd, -1
            self.api.rclose(fd)

    def settimeout(self, value):
        if not math.isfinite(value) or value <= 0:
            raise ValueError("Expected a finite positive RDMA timeout")
        self.timeout = value

    def _wait(self, event, deadline):
        poll = _PollFD(self.fd, event, 0)
        while True:
            delay = deadline - monotonic()
            if delay <= 0:
                raise TimeoutError("RDMA operation timed out")
            rc = self.api.rpoll(ct.byref(poll), 1, math.ceil(min(delay, 3600.) * 1000))
            if rc < 0 and ct.get_errno() == errno.EINTR:
                continue
            _checked("rpoll", rc)
            if rc:
                if poll.revents & select.POLLNVAL:
                    raise _error("rpoll", errno.EBADF)
                return poll.revents

    def bind(self, endpoint):
        addr = _address(endpoint)
        _checked("rbind", self.api.rbind(self.fd, addr, len(addr)))

    def listen(self, backlog):
        _checked("rlisten", self.api.rlisten(self.fd, backlog))

    def accept(self):
        deadline = monotonic() + self.timeout
        while True:
            self._wait(select.POLLIN, deadline)
            fd = self.api.raccept(self.fd, None, None)
            if fd >= 0:
                return _Socket(fd), None
            if ct.get_errno() not in (errno.EAGAIN, errno.EINTR):
                raise _error("raccept")

    def connect(self, endpoint):
        addr = _address(endpoint)
        if self.api.rconnect(self.fd, addr, len(addr)) == 0:
            return
        if ct.get_errno() not in (errno.EINPROGRESS, errno.EALREADY, errno.EINTR):
            raise _error("rconnect")
        events = self._wait(select.POLLOUT, monotonic() + self.timeout)
        error = ct.c_int()
        size = ct.c_uint(ct.sizeof(error))
        _checked("rgetsockopt", self.api.rgetsockopt(self.fd, socket.SOL_SOCKET, socket.SO_ERROR,
                                                      ct.byref(error), ct.byref(size)))
        if error.value or events & (select.POLLERR | select.POLLHUP):
            raise _error("rconnect", error.value or errno.ECONNREFUSED)

    def _transfer(self, buf, sending):
        view = memoryview(buf).cast("B")
        if not view:
            return 0
        if view.readonly and not sending:
            raise TypeError("Expected a writable receive buffer")
        # Hold the exporter alive until all partial sends have completed.
        data = ct.c_char_p(bytes(view)) if view.readonly else ct.c_char.from_buffer(view)
        address = ct.cast(data, ct.c_void_p).value if view.readonly else ct.addressof(data)
        assert address is not None
        done = 0
        deadline = monotonic() + self.timeout
        fn = self.api.rsend if sending else self.api.rrecv
        while done < len(view):
            if monotonic() >= deadline:
                raise TimeoutError("RDMA transfer timed out")
            n = fn(self.fd, address + done, len(view) - done, 0)
            if n < 0:
                if ct.get_errno() == errno.EINTR:
                    continue
                if ct.get_errno() != errno.EAGAIN:
                    raise _error("rsend" if sending else "rrecv")
                events = self._wait(select.POLLOUT if sending else select.POLLIN, deadline)
                if events & (select.POLLERR | select.POLLHUP) and not events & select.POLLIN:
                    raise ConnectionError("RDMA peer disconnected")
                continue
            if not sending:
                return n
            if not n:
                raise ConnectionError("RDMA peer disconnected during send")
            done += n
        return done

    def sendall(self, buf):
        self._transfer(buf, True)

    def recv_into(self, dest):
        return self._transfer(dest, False)

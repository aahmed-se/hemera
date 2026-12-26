"""Transport selection, externally launched ranks and optional Linux rdma-core smoke tests."""
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import errno
import os
import socket
import sys
import unittest
from unittest.mock import patch

import hemera as hm
from hemera import rdma
from tests.test_distributed_trainer import _sparse


def _port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class FabricTests(unittest.TestCase):
    def test_invalid_addresses_and_configuration_before_open(self):
        base = dict(rank=0, world_size=2, transport="tcp", master_addr="127.0.0.1", master_port=29508)
        for option in (dict(world_size=1), dict(rank=-1), dict(rank=2), dict(job_id=-1),
                       dict(master_addr="0.0.0.0"), dict(master_addr="host.invalid"), dict(master_port=0),
                       dict(local_addr="127.0.0.2"), dict(timeout=0.), dict(transport="unsafe")):
            with self.assertRaises(ValueError):
                hm.distributed.connect(**(base | option))

    def test_rdma_is_optional_and_never_falls_back(self):
        with patch.object(rdma, "devices", return_value=()), patch("socket.socket") as tcp:
            with self.assertRaisesRegex(rdma.RDMAUnavailable, "No verbs devices"):
                hm.distributed.connect(0, 2, master_addr="192.0.2.1", master_port=54111, transport="rdma")
            tcp.assert_not_called()
        if sys.platform != "linux":
            with self.assertRaisesRegex(rdma.RDMAUnavailable, "Linux"):
                rdma.devices()
        self.assertEqual(rdma._address(("192.0.2.1", 1234))[2:8], bytes([4, 210, 192, 0, 2, 1]))

    def test_rdma_partial_send_would_block_and_close(self):
        class Calls:
            closed = 0
            sent = bytearray()
            first = True
            def rsend(self, fd, ptr, size, flags):
                if self.first:
                    self.first = False
                    ct.set_errno(errno.EAGAIN)
                    return -1
                n = min(size, 3)
                self.sent.extend(ct.string_at(ptr, n))
                return n
            def rclose(self, fd):
                self.closed += 1
        stream = object.__new__(rdma._Socket)
        calls = Calls()
        stream.fd, stream.timeout, stream.api = 4, 1., calls
        with patch.object(stream, "_wait", return_value=4), patch.object(rdma.select, "POLLOUT", 4, create=True), \
             patch.object(rdma.select, "POLLERR", 8, create=True), patch.object(rdma.select, "POLLHUP", 16, create=True):
            stream.sendall(b"a\x00bcdef")
            stream.sendall(memoryview(bytearray(b"ghij")))
        self.assertEqual(calls.sent, b"a\x00bcdefghij")
        stream.close()
        stream.close()
        self.assertEqual(calls.closed, 1)

    def test_tcp_collectives_and_profile_wire_accounting(self):
        port = _port()
        def worker(rank):
            with hm.distributed.connect(rank, 3, master_addr="127.0.0.1", master_port=port,
                                        transport="tcp", job_id=9, timeout=5) as group:
                with hm.profiler.profile(rank=rank) as trace:
                    self.assertEqual(group.transport, "TCP")
                    self.assertEqual(group.all_gather(rank), [0, 1, 2])
                    self.assertAlmostEqual(group.mean(rank, weight=rank + 1), 8/6, places=6)
                    group.barrier()
                return trace.summary()["communication"]
        with ThreadPoolExecutor(3) as pool:
            reports = list(pool.map(worker, [2, 0, 1]))
        self.assertGreater(reports[0]["sent_bytes"], 0)
        self.assertEqual(sum(r["sent_bytes"] for r in reports), sum(r["received_bytes"] for r in reports))

    def test_mismatched_job_rejected_and_listener_timeout(self):
        port = _port()
        def join(rank):
            return hm.distributed.connect(rank, 2, master_addr="127.0.0.1", master_port=port,
                                          transport="tcp", job_id=rank, timeout=2.)
        with ThreadPoolExecutor(1) as pool:
            peer = pool.submit(join, 1)
            with self.assertRaisesRegex(ValueError, "Mismatched job"):
                join(0)
            with self.assertRaises(ConnectionError):
                peer.result()
        with self.assertRaises(TimeoutError):
            hm.distributed.connect(0, 2, master_addr="127.0.0.1", master_port=_port(),
                                   transport="tcp", timeout=.05)

    @unittest.skipUnless(os.environ.get("HEMERA_TEST_RDMA_ADDR"), "Requires a local RDMA endpoint")
    def test_linux_verbs(self):
        address = os.environ["HEMERA_TEST_RDMA_ADDR"]
        port = int(os.environ.get("HEMERA_TEST_RDMA_PORT", "34567"))
        self.assertTrue(rdma.devices())
        def worker(rank):
            with hm.distributed.connect(rank, 2, master_addr=address, master_port=port,
                                        transport="rdma", timeout=10.) as group:
                self.assertIn("RDMA", group.transport)
                return _sparse(group)
        with ThreadPoolExecutor(2) as pool:
            results = list(pool.map(worker, [0, 1]))
        self.assertEqual(results[0], results[1])

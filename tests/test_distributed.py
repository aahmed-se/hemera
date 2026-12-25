"""Collectives, chunk boundaries and equivalence to one larger training batch."""
from concurrent.futures import ThreadPoolExecutor
import socket
import unittest

import hemera as hm
from hemera import distributed as dist, nn


def _replica(group):
    hm.manual_seed(101 + group.rank)
    layer = nn.Linear(2, 1)
    group.broadcast_parameters(layer)
    rows = [[[1, 2]], [[-3, 1], [0, 1]]][group.rank]
    loss = layer(hm.tensor(rows)).square().mean()
    value = loss.backward_and_item()
    group.average_gradients(layer, weight=len(rows))
    mean = group.mean(value, weight=len(rows))
    nn.clip_grad_norm_(layer.parameters(), 0.5)
    hm.optim.SGD(layer.parameters(), lr=0.1).step()
    weights = [v for p in layer.parameters() for v in p._read()]
    for w in weights:
        if group.mean(w) != w:
            raise AssertionError("Divergent weights after reduction")
    return mean, weights


class Wide(nn.Module):
    def __init__(self):
        self.w = nn.Parameter(hm.ones(65537))


def _chunk_worker(group):
    model = Wide()
    group.broadcast_parameters(model)
    (model.w * (group.rank + 1)).sum().backward()
    group.average_gradients(model)
    return model.w.grad._read()


class DistributedTests(unittest.TestCase):
    def test_two_workers_match_single_larger_step(self):
        mean, weights = dist.run(_replica, world_size=2)
        hm.manual_seed(101)
        layer = nn.Linear(2, 1)
        loss = layer(hm.tensor([[1, 2], [-3, 1], [0, 1]])).square().mean()
        self.assertAlmostEqual(loss.backward_and_item(), mean, places=5)
        nn.clip_grad_norm_(layer.parameters(), 0.5)
        hm.optim.SGD(layer.parameters(), lr=0.1).step()
        expected = [v for p in layer.parameters() for v in p._read()]
        for x, y in zip(expected, weights, strict=True):
            self.assertAlmostEqual(x, y, places=6)

    def test_chunk_boundary_three_workers(self):
        grad = dist.run(_chunk_worker, world_size=3)
        self.assertEqual(len(grad), 65537)
        self.assertTrue(all(x == 2 for x in grad))

    def test_layout_mismatch_and_peer_disconnect(self):
        a, b = socket.socketpair()
        with (dist.ProcessGroup(0, 2, [a], timeout=3) as root,
              dist.ProcessGroup(1, 2, [b], timeout=3) as peer, ThreadPoolExecutor(1) as pool):
            send = pool.submit(peer.broadcast_parameters, nn.Linear(2, 1))
            with self.assertRaisesRegex(ValueError, "Ranks disagree"):
                root.broadcast_parameters(nn.Linear(3, 1))
            with self.assertRaises(ConnectionError):
                send.result()
            with self.assertRaises(RuntimeError):
                root.mean(0.0)

    def test_invalid_layout_and_weight(self):
        with self.assertRaises(ValueError):
            dist.run(_replica, world_size=0)
        with self.assertRaises(ValueError):
            dist.ProcessGroup(2, 2, [])
        for w in (0, -1, float("nan")):
            with self.assertRaises(ValueError), dist.ProcessGroup(0, 1, []) as group:
                group.mean(1.0, weight=w)

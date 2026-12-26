"""Trace boundaries, storage counters, stream lanes and checkpoint equivalence."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import hemera as hm
from mini_gpt import pretrain


class ProfilerTests(unittest.TestCase):
    def test_user_scope_errors_and_limit(self):
        with hm.profiler.profile(max_events=2, warmup=1, active=1) as p:
            with hm.profiler.record_function("warmup"):
                pass
            p.step()
            with self.assertRaisesRegex(ValueError, "expected"):
                with hm.profiler.record_function("exception"):
                    raise ValueError("expected")
            p.counter("tokens", total=99)
            with hm.profiler.record_function("over limit"):
                pass
            p.step()
            with hm.profiler.record_function("inactive"):
                pass
        self.assertEqual(p.dropped, 1)
        self.assertIsNone(hm.profiler._instant())
        events = [e for e in p.trace()["traceEvents"] if e["ph"] != "M"]
        self.assertEqual([e["name"] for e in events], ["exception", "tokens"])
        self.assertEqual(events[0]["args"]["error"], "ValueError")
        with self.assertRaises(RuntimeError):
            p.step()
        for bad in (dict(active=0), dict(warmup=-1), dict(rank=-1), dict(max_events=0)):
            with self.assertRaises(ValueError):
                hm.profiler.profile(**bad)

    def test_host_graph_and_escaped_report(self):
        with TemporaryDirectory() as root:
            with hm.profiler.profile(shapes=True) as p:
                x = hm.ones(2, 4, requires_grad=True)
                with hm.profiler.record_function("<script>"):
                    (x @ x.T).sum().backward()
            p.save(root)
            report = hm.profiler.merge(root, 1)
            html = (Path(root) / "report.html").read_text()
            self.assertNotIn("<script>", html)
            self.assertIn("&lt;script&gt;", html)
            self.assertEqual(report["ranks"][0]["graph_ops"]["mm"], 1)
            self.assertIn("forward + backward", p.table())
            spans = [e for e in p.trace()["traceEvents"] if e.get("cat") == "native"]
            self.assertIn("output_shape", spans[0]["args"])

    def test_stream_lanes_and_shape_privacy(self):
        with hm.profiler.profile() as p, hm.Stream("cpu") as s:
            a = s.upload(hm.ones(4, 4))
            self.assertEqual((a @ a).cpu().sum().item(), 64.)
        spans = [e for e in p.trace()["traceEvents"] if e.get("cat") == "stream"]
        self.assertEqual({e["args"]["lane"] for e in spans}, {"upload", "compute", "download"})
        for e in spans:
            self.assertNotIn("shape", e["args"])
            self.assertGreaterEqual(e["args"]["queue_us"], 0.)
            self.assertGreaterEqual(e["args"]["dependency_us"], 0.)

    def test_distributed_profile_does_not_change_training(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            a, b, prof = (Path(tmp)/s for s in ("base", "traced", "profile"))
            args = ["--steps","5","--world-size","2","--shard-optimizer","--pack","--precision","float16"]
            pretrain.main(["--out",str(a),*args])
            pretrain.main(["--out",str(b),*args,"--profile",str(prof),"--profile-warmup","1","--profile-steps","3"])
            for path in ("model.safetensors", "trainer/index.json"):
                self.assertEqual((a/path).read_bytes(), (b/path).read_bytes())
            report = json.loads((prof/"summary.json").read_bytes())
            self.assertEqual(len(report["step_skew"]), 3)
            self.assertEqual(report["dropped_events"], 0)
            for r in report["ranks"]:
                self.assertEqual([s["step"] for s in r["steps"]], [2,3,4])
                self.assertEqual(r["tokens"], 288)
                self.assertGreaterEqual(r["step_p95_us"], r["step_p50_us"])
                self.assertGreater(r["communication"]["received_bytes"], 0)
            trace = json.loads((prof/"trace.json").read_bytes())["traceEvents"]
            self.assertEqual({e["pid"] for e in trace}, {1, 2})
            self.assertTrue(any(e["name"] == "storage bytes per update" for e in trace))
            self.assertTrue(any(e["name"] == "optimizer bytes" for e in trace))

"""Exercise the real HTTP listener on an ephemeral loopback port."""
import asyncio
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import hemera as hm
from hemera._completions import TextDecoder
from hemera.server import InferenceServer
from mini_gpt import pretrain, serve
from mini_gpt.finetune import read_base
from mini_gpt.model import DEMO


TEXT = "/v1/completions"
CHAT = "/v1/chat/completions"
BASE = dict(model="hemera-mini", prompt="The model ", max_tokens=12)


def packet(path, data=None, *, key=None, method=None):
    method = method or ("POST" if data is not None else "GET")
    lines = [f"{method} {path} HTTP/1.1", "Host: localhost"]
    if key is not None:
        lines.append("Authorization: Bearer " + key)
    body = b""
    if data is not None:
        body = data if isinstance(data, bytes) else json.dumps(data).encode()
        lines.extend(["Content-Type: application/json", f"Content-Length: {len(body)}"])
    return ("\r\n".join(lines)+"\r\n\r\n").encode() + body


async def connect(server, payload):
    reader, writer = await asyncio.open_connection("127.0.0.1", server.port)
    writer.write(payload)
    await writer.drain()
    return reader, writer


async def send(server, payload):
    async with asyncio.timeout(10):
        reader, writer = await connect(server, payload)
        try:
            raw = await reader.read()
        finally:
            writer.close()
            await writer.wait_closed()
    head, body = raw.split(b"\r\n\r\n", 1)
    status = int(head.split()[1])
    if b"text/event-stream" in head:
        frames = body.split(b"\n\n")
        if frames[-2:] != [b"data: [DONE]", b""]:
            raise AssertionError("Incomplete SSE stream")
        return status, [json.loads(f.removeprefix(b"data: ")) for f in frames[:-2]]
    return status, json.loads(body)


async def idle(server):
    async with asyncio.timeout(4):
        while server.metrics()["outstanding"]:
            await asyncio.sleep(.005)


class Protocol(unittest.TestCase):
    def test_utf8_bpe_and_cross_piece_stops(self):
        bpe = hm.BPETokenizer([(97, 98)])
        self.assertEqual(bpe.token_bytes(256), b"ab")
        d = TextDecoder(("ab!", "abc"))
        self.assertEqual(d.push(b"\xf0\x9f", False), ("", False))
        self.assertEqual(d.push(b"\x8c\x8d" + bpe.token_bytes(256), False), ("🌍", False))
        self.assertEqual(d.push(b"!more", False), ("", True))
        d = TextDecoder(("abc",))
        self.assertEqual(d.push(b"xa", False), ("x", False))
        self.assertEqual(d.push(b"b", True), ("ab", False))
        self.assertEqual(TextDecoder(()).push(b"\xe2", True), ("\ufffd", False))

    def test_invalid_server_config(self):
        m = read_base(DEMO)
        for kw in (dict(api_key=""), dict(max_tokens=True), dict(max_requests=0),
                   dict(timeout=float("nan")), dict(model_id="a?"), dict(tokenizer=hm.BPETokenizer([(1, 2)]))):
            with self.assertRaises(ValueError):
                InferenceServer(m, **kw)

    def test_load_pretrain_and_check_tokenizer(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            pretrain.main(["--out", tmp, "--steps", "1"])
            run = SimpleNamespace(run=Path(tmp), adapter=None, format="int4")
            model, tokenizer = serve.load_model(run)
            self.assertIsInstance(model, hm.nn.QuantizedLM)
            InferenceServer(model, tokenizer=tokenizer)
            (Path(tmp)/"tokenizer.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Tokenizer differs"):
                serve.load_model(run)


class Serving(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.model = read_base(DEMO).eval()

    async def test_discovery_auth_and_metrics(self):
        async with InferenceServer(self.model, api_key="local").listen() as s:
            for key in (None, "wrong"):
                status, data = await send(s, packet("/v1/models", key=key))
                self.assertEqual(status, 401)
                self.assertEqual(data["error"]["type"], "authentication_error")
            _, models = await send(s, packet("/v1/models", key="local"))
            _, model = await send(s, packet("/v1/models/hemera-mini", key="local"))
            self.assertEqual(models["data"], [model])
            self.assertEqual(model["id"], BASE["model"])
            _, metrics = await send(s, packet("/metrics", key="local"))
            self.assertEqual(metrics["outstanding"], 0)
            self.assertGreater(metrics["kv_bytes"], 0)

    async def test_text_matches_direct_inference_and_stream(self):
        for model in (self.model, hm.nn.QuantizedLM(self.model, "nf4")):
            async with InferenceServer(model, max_batch_tokens=3).listen() as s:
                spec = dict(BASE, temperature=.6, seed=18, top_k=5)
                tokens = hm.ByteTokenizer.encode(spec["prompt"])
                expected = model.generate_batch([tokens], 12, temperature=.6, seed=18, top_k=5)[0]
                code, body = await send(s, packet(TEXT, spec))
                self.assertEqual(code, 200)
                answer = hm.ByteTokenizer.decode(expected[len(tokens):])
                self.assertEqual(body["choices"][0]["text"], answer)
                self.assertEqual(body["usage"]["total_tokens"], len(tokens)+12)
                _, frames = await send(s, packet(TEXT, dict(spec, stream=True, stream_options={"include_usage":True})))
                self.assertEqual(len({f["id"] for f in frames}), 1)
                self.assertEqual("".join(c["text"] for f in frames for c in f["choices"]), answer)
                self.assertEqual(frames[-2]["choices"][0]["finish_reason"], "length")
                self.assertEqual(frames[-1]["choices"], [])
                self.assertEqual(frames[-1]["usage"], body["usage"])
                self.assertEqual(s.metrics()["batch"]["used_pages"], 0)
                self.assertGreater(s.metrics()["mean_first_token_ms"], 0)

    async def test_chat_stream(self):
        async with InferenceServer(self.model).listen() as s:
            spec = dict(model="hemera-mini", messages=[dict(role="user", content="Hello")], max_completion_tokens=9)
            status, result = await send(s, packet(CHAT, spec))
            self.assertEqual(status, 200)
            self.assertEqual(result["object"], "chat.completion")
            _, chunks = await send(s, packet(CHAT, dict(spec, stream=True)))
            choices = [c["choices"][0] for c in chunks]
            self.assertEqual(choices[0]["delta"]["role"], "assistant")
            self.assertEqual(choices[-1]["finish_reason"], "length")
            text = "".join(c["delta"].get("content", "") for c in choices)
            self.assertEqual(result["choices"][0]["message"]["content"], text)
            self.assertEqual(result["usage"]["completion_tokens"], 9)

    async def test_stop_consumes_no_extra_tokens_and_releases_pages(self):
        async with InferenceServer(self.model).listen() as s:
            _, full = await send(s, packet(TEXT, BASE))
            text = full["choices"][0]["text"]
            stop = text[1:4]
            _, frames = await send(s, packet(TEXT, dict(BASE, stop=[stop], stream=True)))
            choices = [f["choices"][0] for f in frames]
            self.assertEqual(choices[-1]["finish_reason"], "stop")
            self.assertEqual("".join(c["text"] for c in choices), text.split(stop, 1)[0])
            self.assertEqual(s.metrics()["generated_tokens"], 12 + text.index(stop) + len(stop))
            self.assertEqual(s.metrics()["completed"], 2)
            self.assertEqual(s.metrics()["batch"]["reserved_pages"], 0)

    async def test_concurrent_requests_share_ticks_and_keep_rng_isolated(self):
        async with InferenceServer(self.model, max_batch_size=4, max_batch_tokens=4).listen() as s:
            specs = [dict(BASE, prompt="Hello "*i, temperature=.7, seed=i) for i in range(1, 7)]
            replies = await asyncio.gather(*(send(s, packet(TEXT, x)) for x in specs))
            self.assertGreater(s.metrics()["batch"]["peak_batch_size"], 1)
            self.assertLessEqual(s.metrics()["batch"]["peak_batch_size"], 4)
            for spec, (_, result) in zip(specs, replies):
                _, alone = await send(s, packet(TEXT, spec))
                self.assertEqual(result["choices"], alone["choices"])
            self.assertEqual(s.metrics()["batch"]["reserved_pages"], 0)

    async def test_overload_and_nonstream_disconnect_during_prefill(self):
        started, resume = Event(), Event()
        step = hm.ContinuousBatcher.step

        def blocked(batch):
            out = step(batch)
            started.set()
            resume.wait(5)
            return out

        with patch.object(hm.ContinuousBatcher, "step", blocked):
            async with InferenceServer(self.model, max_requests=1, max_batch_tokens=1).listen() as s:
                _, writer = await connect(s, packet(TEXT, BASE))
                try:
                    self.assertTrue(await asyncio.to_thread(started.wait, 3))
                    code, data = await send(s, packet(TEXT, BASE))
                    self.assertEqual((code, data["error"]["code"]), (429, "queue_full"))
                    self.assertEqual((await send(s, packet("/health")))[0], 200)
                    writer.close()
                    await writer.wait_closed()
                finally:
                    resume.set()
                await idle(s)
                self.assertEqual(s.metrics()["cancelled"], 1)
                self.assertEqual(s.metrics()["batch"]["used_pages"], 0)
                self.assertEqual((await send(s, packet(TEXT, BASE)))[0], 200)

    async def test_gpu_disconnect_reclaim_and_stream(self):
        devices = [d for d in ("metal", "webgpu") if d in hm.available_backends()]
        if not devices:
            self.skipTest("GPU required")
        tokens = hm.ByteTokenizer.encode(BASE["prompt"])
        expected = hm.ByteTokenizer.decode(self.model.generate(tokens, 3)[-3:])
        for device in devices:
            async with InferenceServer(self.model, device=device, max_tokens=2048).listen() as s:
                reader, writer = await connect(s, packet(TEXT, dict(BASE, max_tokens=2048, stream=True)))
                async with asyncio.timeout(10):
                    await reader.readuntil(b"\n\n")
                writer.close()
                await writer.wait_closed()
                await idle(s)
                self.assertEqual(s.metrics()["cancelled"], 1)
                self.assertEqual(s.metrics()["batch"]["used_pages"], 0)
                code, frames = await send(s, packet(TEXT, dict(BASE, max_tokens=3, stream=True)))
                self.assertEqual(code, 200)
                self.assertEqual("".join(c["text"] for f in frames for c in f["choices"]), expected)
                _, metrics = await send(s, packet("/metrics"))
                self.assertEqual(metrics["device"], str(hm.Device(device)))
                self.assertGreater(metrics["transfers"]["token_id_bytes"], 0)
                self.assertEqual(metrics["transfers"]["logit_bytes"], 0)
                self.assertEqual(metrics["batch"]["reserved_pages"], 0)

    async def test_stream_disconnect_and_shutdown(self):
        server = InferenceServer(self.model, max_tokens=8192)
        async with server.listen() as s:
            reader, writer = await connect(s, packet(TEXT, dict(BASE, max_tokens=8192, stream=True)))
            self.assertIn(b"data: ", await reader.readuntil(b"\n\n"))
            writer.close()
            await writer.wait_closed()
            await idle(s)
            self.assertEqual(s.metrics()["cancelled"], 1)
            self.assertEqual(s.metrics()["batch"]["used_pages"], 0)
            reader, writer = await connect(s, packet(TEXT, dict(BASE, max_tokens=8192, stream=True)))
            await reader.readuntil(b"\n\n")
        writer.close()
        await writer.wait_closed()
        self.assertEqual(server.metrics()["outstanding"], 0)
        self.assertEqual(server.metrics()["batch"]["reserved_pages"], 0)

    async def test_validation_and_capacity(self):
        async with InferenceServer(self.model, num_pages=1, page_size=4, max_tokens=16).listen() as s:
            for change in (dict(prompt=""), dict(prompt=["text"]), dict(n=2), dict(stream=1), dict(top_k=257),
                           dict(max_tokens=17), dict(temperature=float("nan")), dict(stop=[""]), dict(tools=[]),
                           dict(stream_options={"include_usage":True}), dict(max_tokens=True), dict(prompt="\ud800")):
                status, body = await send(s, packet(TEXT, BASE | change))
                self.assertEqual(status, 400)
                self.assertIn("error", body)
            for raw, expected in [(packet(TEXT, b'{"prompt":"x","prompt":"y"}'),400),
                                  (packet(TEXT, dict(BASE, model="wrong")),404),
                                  (packet(CHAT, BASE),400), (packet(TEXT),405),
                                  (packet(TEXT, b"x"*65537),413),
                                  (b"POST /v1/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n",400),
                                  (b"POST /v1/completions HTTP/1.1\r\nContent-Length: 1\r\nContent-Length: 2\r\n\r\n",400)]:
                self.assertEqual((await send(s, raw))[0], expected)
            _, data = await send(s, packet(TEXT, BASE))
            self.assertEqual(data["error"]["code"], "insufficient_pages")
            self.assertEqual(s.metrics()["accepted"], 0)
            self.assertEqual((await send(s, packet(TEXT, dict(BASE, prompt="a", max_tokens=1))))[0], 200)

    async def test_scheduler_failure_clears_jobs(self):
        with self.assertLogs("hemera._serving", level="ERROR"), patch.object(
                hm.ContinuousBatcher, "step", side_effect=ValueError("private")):
            async with InferenceServer(self.model).listen() as s:
                code, data = await send(s, packet(TEXT, BASE))
                self.assertEqual(code, 503)
                self.assertNotIn("private", str(data))
                self.assertEqual(s.metrics()["outstanding"], 0)
                self.assertEqual((await send(s, packet("/health")))[0], 503)

    async def test_slow_consumer_is_evicted_without_blocking_peer(self):
        from hemera._completions import parse_request
        from hemera._serving import Scheduler

        tok = hm.ByteTokenizer()
        scheduler = Scheduler(hm.ContinuousBatcher(self.model), tok, 2)
        slow = scheduler.submit(parse_request(dict(BASE, max_tokens=128), False, BASE["model"], tok, 128))
        fast = scheduler.submit(parse_request(BASE, False, BASE["model"], tok, 128))
        worker = asyncio.create_task(scheduler.run())
        try:
            async with asyncio.timeout(5):
                while scheduler.metrics()["outstanding"]:
                    await asyncio.sleep(.001)
            self.assertEqual(fast.count, 12)
            self.assertEqual(scheduler.metrics()["completed"], 1)
            self.assertEqual(scheduler.metrics()["cancelled"], 1)
            self.assertLess(slow.count, 128)
            self.assertEqual(scheduler.metrics()["batch"]["used_pages"], 0)
        finally:
            scheduler.stop()
            await worker

    async def test_bpe_and_local_client(self):
        from mini_gpt.client import complete
        from dataclasses import replace
        from mini_gpt.model import CONFIG

        tok = hm.BPETokenizer([(84, 104), (256, 101)])
        m = hm.nn.CausalLM(replace(CONFIG, vocab_size=tok.vocab_size)).eval()
        tokens = tok.encode(BASE["prompt"])
        async with InferenceServer(m, tokenizer=tok).listen() as server:
            output = await asyncio.to_thread(complete, BASE["prompt"], port=server.port, stream=True)
            self.assertEqual(output["usage"]["prompt_tokens"], len(tokens))
            answer = m.generate(tokens, 12)
            self.assertEqual(output["text"], tok.decode(answer[len(tokens):]))

    async def test_connection_deadline(self):
        async with InferenceServer(self.model, timeout=.1).listen() as s:
            code, data = await send(s, b"POST /v1/completions HTTP/1.1\r\n")
            self.assertEqual(code, 408)
            self.assertEqual(data["error"]["type"], "invalid_request_error")
            self.assertEqual(s.metrics()["accepted"], 0)

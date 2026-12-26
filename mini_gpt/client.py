"""A dependency-free client for a Hemera server on the local machine."""
import argparse
from http.client import HTTPConnection
import json
import os
import sys
from time import perf_counter
from typing import TypedDict


class ClientResult(TypedDict):
    text: str
    usage: dict[str, int]
    first_seconds: float | None
    seconds: float


def complete(prompt, *, port=8000, model="hemera-mini", tokens=12, stream=False,
             chat=False, api_key=None, on_text=None) -> ClientResult:
    payload: dict[str, object] = dict(model=model, max_tokens=tokens, stream=stream)
    if chat:
        payload["messages"] = [dict(role="user", content=prompt)]
    else:
        payload["prompt"] = prompt
    if stream:
        payload["stream_options"] = {"include_usage": True}
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    connection = HTTPConnection("127.0.0.1", port, timeout=65)
    start = perf_counter()
    first = usage = None
    pieces = []
    try:
        path = "/v1/chat/completions" if chat else "/v1/completions"
        connection.request("POST", path, json.dumps(payload), headers)
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError(f"HTTP {response.status} {response.read().decode('utf-8', 'replace')}")
        if stream:
            for line in response:
                if not line.startswith(b"data: "):
                    continue
                if line.strip() == b"data: [DONE]":
                    break
                event = json.loads(line[6:])
                if "error" in event:
                    raise ValueError(event["error"]["message"])
                if event.get("usage"):
                    usage = event["usage"]
                for choice in event["choices"]:
                    text = choice["delta"].get("content", "") if chat else choice["text"]
                    if text:
                        if first is None:
                            first = perf_counter() - start
                        pieces.append(text)
                        if on_text:
                            on_text(text)
            else:
                raise ValueError("Incomplete event stream")
        else:
            result = json.load(response)
            choice = result["choices"][0]
            pieces.append(choice["message"]["content"] if chat else choice["text"])
            usage = result["usage"]
        if not isinstance(usage, dict):
            raise ValueError("Missing completion usage")
        return ClientResult(text="".join(pieces), usage=usage, first_seconds=first, seconds=perf_counter() - start)
    finally:
        connection.close()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--model", default="hemera-mini")
    p.add_argument("--prompt", default="The model ")
    p.add_argument("--tokens", type=int, default=12)
    p.add_argument("--chat", action="store_true")
    p.add_argument("--stream", action="store_true")
    p.add_argument("--api-key-env")
    args = p.parse_args(argv)
    try:
        result = complete(args.prompt, port=args.port, model=args.model, tokens=args.tokens,
                          stream=args.stream, chat=args.chat,
                          api_key=os.environ[args.api_key_env] if args.api_key_env else None,
                          on_text=lambda text: print(text, end="", flush=True))
    except (OSError, KeyError, ValueError) as exc:
        p.error(str(exc))
    print("" if args.stream else result["text"])
    print(json.dumps(result["usage"]), file=sys.stderr)


if __name__ == "__main__":
    main()

"""Optional HTTPS fetch of public, pinned data files into an explicit local cache."""

import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from ._files import unique_keys
from .weights import read_json, shard_map


def fetch(model, revision, target):
    with urlopen(f"https://huggingface.co/api/models/{model}/revision/{revision}", timeout=30) as f:
        meta = json.loads(f.read(8 << 20), object_pairs_hook=unique_keys)
    commit = meta["sha"]
    if not re.fullmatch("[0-9a-f]{40}", commit):
        raise ValueError("Hub did not resolve an immutable checkpoint")
    names = {item["rfilename"] for item in meta["siblings"]}
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temp:
        path = Path(temp) / "model"
        path.mkdir()

        def get(name):
            if name not in names or Path(name).name != name:
                raise ValueError(f"Missing model file {name}")
            with urlopen(f"https://huggingface.co/{model}/resolve/{commit}/{name}", timeout=120) as f:
                if not f.geturl().startswith("https://"):
                    raise ValueError("HTTPS required for model files")
                with (path / name).open("xb") as out:
                    shutil.copyfileobj(f, out, 1 << 20)
                    if f.headers.get("Content-Length") and int(f.headers["Content-Length"]) != out.tell():
                        raise ValueError("Incomplete checkpoint file")

        for name in ("config.json", "tokenizer.json"):
            get(name)
        for name in ("tokenizer_config.json", "generation_config.json"):
            if name in names:
                get(name)
        index = "model.safetensors.index.json"
        if index in names:
            get(index)
            for name in sorted(set(shard_map(read_json(path / index)).values())):
                get(name)
        else:
            get("model.safetensors")
        (path / "REVISION").write_text(commit + "\n")
        path.rename(target)

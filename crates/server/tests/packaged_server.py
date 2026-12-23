"""Check that a packaged sweet-server can start and find its bundled dictionary."""

import http.client
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time


def smoke(executable):
    with tempfile.TemporaryDirectory(prefix="sweet-server-smoke-") as temp:
        env = os.environ.copy()
        for name in ("SWEET_IME_DICT", "SWEET_ZENZ"):
            env.pop(name, None)
        for name in ("HOME", "APPDATA", "LOCALAPPDATA", "XDG_DATA_HOME", "XDG_DATA_DIRS"):
            env[name] = temp
        stats = Path(temp, "invalid.ctx")
        stats.write_bytes(b"invalid")
        env["SWEET_CONTEXT_STATS"] = str(stats)
        log = Path(temp, "server.log")
        with log.open("wb") as stderr:
            process = subprocess.Popen(
                [executable, "--listen", "127.0.0.1:0"],
                env=env,
                stderr=stderr,
            )
        try:
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline and process.poll() is None:
                match = re.search(rb"listening on 127\.0\.0\.1:(\d+)", log.read_bytes())
                if match:
                    assert b"cannot load context stats" in log.read_bytes()
                    assert b"context stats none" in log.read_bytes()
                    break
                time.sleep(0.05)
            else:
                raise RuntimeError(log.read_text(encoding="utf-8", errors="replace"))
            client = http.client.HTTPConnection("127.0.0.1", int(match[1]), timeout=5)
            try:
                client.request("GET", "/api/health")
                health = client.getresponse()
                assert health.status == 200 and json.load(health) == {"status": "ok", "server": "sweet-server"}
                body = json.dumps({"hiragana": "かんじ", "num_candidates": 5})
                client.request("POST", "/api/kanji/convert", body)
                conversion = client.getresponse()
                assert conversion.status == 200 and "漢字" in json.load(conversion)["candidates"]
            finally:
                client.close()
        finally:
            if process.poll() is None:
                process.terminate()
            process.wait(timeout=5)


if __name__ == "__main__":
    smoke(sys.argv[1])
    print("Packaged sweet-server started and converted with its bundled dictionary")

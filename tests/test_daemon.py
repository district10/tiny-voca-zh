"""Protocol tests use a fake engine and never load neural weights."""

import base64
from pathlib import Path
import tempfile
import threading
import time
import unittest

from tiny_voca.daemon import InferenceDaemon, RemoteError, UnixClient, UnixDaemonServer
from tiny_voca.runtime import AudioResult
import numpy as np


class FakeEngine:
    voices = ("ZH_F1", "ZH_M1")
    sample_rate = 24000
    max_tokens = 512

    def __init__(self):
        self.calls = []

    def info(self):
        return {"voices": list(self.voices), "sample_rate": self.sample_rate,
                "max_tokens": self.max_tokens, "checkpoint": "fake.pt"}

    def speak(self, text, **options):
        self.calls.append((text, options))
        if text == "fail":
            raise ValueError("synthetic failure")
        return AudioResult(np.array([len(text), -len(text)], dtype=np.float32), self.sample_rate, (text,))


class DaemonTests(unittest.TestCase):
    def test_dispatch_keeps_session_defaults(self):
        daemon = InferenceDaemon(FakeEngine())
        first = daemon.dispatch({"id": 1, "action": "speak", "session": "a", "text": "one", "voice": "ZH_M1", "speed": 1.2})
        second = daemon.dispatch({"id": 2, "action": "speak", "session": "a", "text": "two"})
        self.assertTrue(first["ok"])
        self.assertEqual(second["phonemes"], ["two"])
        self.assertEqual(daemon.sessions["a"].voice, "ZH_M1")
        self.assertEqual(daemon.sessions["a"].speed, 1.2)
        self.assertEqual(daemon.engine.calls[1][1]["voice"], "ZH_M1")
        self.assertEqual(daemon.engine.calls[1][1]["speed"], 1.2)
        self.assertEqual(base64.b64decode(first["audio"])[:4], b"RIFF")

    def test_dispatch_returns_structured_errors(self):
        daemon = InferenceDaemon(FakeEngine())
        response = daemon.dispatch({"id": "x", "action": "speak", "text": "fail"})
        self.assertFalse(response["ok"])
        self.assertEqual(response["id"], "x")
        self.assertEqual(response["error"]["type"], "ValueError")

    def test_persistent_unix_client_can_make_multiple_turns(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tiny-voca.sock"
            server = UnixDaemonServer(path, InferenceDaemon(FakeEngine()))
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                for _ in range(50):
                    if path.exists():
                        break
                    time.sleep(0.01)
                with UnixClient(path) as client:
                    self.assertEqual(client.info()["voices"], ["ZH_F1", "ZH_M1"])
                    first = client.speak("hello", session="one")
                    second = client.speak("world", session="one")
                    self.assertEqual(first[:4], b"RIFF")
                    self.assertEqual(second[:4], b"RIFF")
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)
            self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()

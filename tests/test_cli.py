"""CLI tests cover file and daemon adapters with fake inference backends."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from tiny_voca.cli import client_main, main
from tiny_voca.runtime import AudioResult


class _Engine:
    def __init__(self, *args, **kwargs):
        pass

    def speak(self, text, **kwargs):
        return AudioResult(np.array([0.0, 0.5], dtype=np.float32), 24000, (text,))

    def info(self):
        return {"voices": ["ZH_F1"], "sample_rate": 24000}


class _Client:
    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def call(self, request):
        from tiny_voca.runtime import AudioResult
        import base64
        result = AudioResult(np.array([0.0, 0.25], dtype=np.float32), 24000)
        return {"audio": base64.b64encode(result.wav_bytes()).decode(), "sample_rate": 24000,
                "duration": result.duration, "utterances": 1}

    def info(self):
        return {"voices": ["ZH_F1"], "sample_rate": 24000}


class CliTests(unittest.TestCase):
    def test_local_speak_writes_wav(self):
        with tempfile.TemporaryDirectory() as directory, patch("tiny_voca.runtime.InferenceEngine", _Engine):
            output = Path(directory) / "audio.wav"
            self.assertEqual(main(["speak", "--checkpoint", "model.pt", "--text", "你好", "--output", str(output)]), 0)
            self.assertEqual(output.read_bytes()[:4], b"RIFF")

    def test_socket_speak_writes_daemon_wav(self):
        with tempfile.TemporaryDirectory() as directory, patch("tiny_voca.daemon.UnixClient", _Client):
            output = Path(directory) / "audio.wav"
            self.assertEqual(main(["speak", "--socket", "model.sock", "--text", "你好", "--output", str(output)]), 0)
            self.assertEqual(output.read_bytes()[:4], b"RIFF")

    def test_info_can_use_socket(self):
        with patch("tiny_voca.daemon.UnixClient", _Client):
            self.assertEqual(main(["info", "--socket", "model.sock"]), 0)

    def test_client_entrypoint_accepts_socket_option(self):
        with tempfile.TemporaryDirectory() as directory, patch("tiny_voca.daemon.UnixClient", _Client):
            output = Path(directory) / "audio.wav"
            self.assertEqual(client_main(["--socket", "model.sock", "--text", "你好", "--output", str(output)]), 0)
            self.assertEqual(output.read_bytes()[:4], b"RIFF")


if __name__ == "__main__":
    unittest.main()

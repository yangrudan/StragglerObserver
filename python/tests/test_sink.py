import os
import socket
import tempfile
import unittest

from megatron_straggler_patch.sink import UnixDatagramSink


class TestUnixDatagramSink(unittest.TestCase):
    def test_send_and_fail_open(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "agent.sock")
            receiver = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
            receiver.bind(path)
            receiver.settimeout(1)
            sink = UnixDatagramSink(path)
            try:
                self.assertTrue(sink.send(b"metric"))
                self.assertEqual(receiver.recv(64), b"metric")
            finally:
                sink.close()
                receiver.close()
            missing = UnixDatagramSink(path + ".missing")
            try:
                self.assertFalse(missing.send(b"metric"))
            finally:
                missing.close()

    def test_environment_accepts_legacy_socket_name(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "legacy.sock")
            previous = os.environ.pop("MCORE_STRAGGLER_AGENT_SOCKET", None)
            os.environ["MCORE_STRAGGLER_SOCKET"] = path
            try:
                sink = UnixDatagramSink.from_environment()
                self.assertEqual(sink.path, path)
                sink.close()
            finally:
                os.environ.pop("MCORE_STRAGGLER_SOCKET", None)
                if previous is not None:
                    os.environ["MCORE_STRAGGLER_AGENT_SOCKET"] = previous


if __name__ == "__main__":
    unittest.main()

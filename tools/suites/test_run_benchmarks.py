import socket
import unittest
from pathlib import Path
from unittest.mock import patch

import run_benchmarks


class BenchmarkServerTests(unittest.TestCase):
    def test_listen_uses_platform_backlog(self):
        # Exercise the actual listen call even on Python versions whose
        # TCPServer already uses the native backlog by default.
        with patch("socketserver.TCPServer.request_queue_size", 5):
            with patch.object(socket.socket, "listen", autospec=True) as listen:
                with patch("threading.Thread.start"):
                    server, _ = run_benchmarks.start_suite_server(Path.cwd(), "127.0.0.1")
                    self.addCleanup(server.server_close)
            listen.assert_called_once_with(socket.SOMAXCONN)

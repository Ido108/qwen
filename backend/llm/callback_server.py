"""The 127.0.0.1:1455/auth/callback listener, bound only while a sign-in waits (design 7.4, deviation 6).

weboss binds 1455 at app start. weboss, lip-reader and Qwen all want 1455 on this PC, so a permanent bind by one app
blocks the others: Qwen binds when a PKCE or Antigravity flow starts and closes 60 s after the last pending flow ended.
QWEN_OAUTH_CALLBACK=0 never binds (isolated test copies)."""
from __future__ import annotations
import logging
import os
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse
from . import config

log = logging.getLogger(__name__)

HOST = '127.0.0.1'
PORT = config.OAUTH_CALLBACK_PORT      # tests patch this
GRACE_MS = 60_000

_lock = threading.Lock()
_server: ThreadingHTTPServer | None = None
_release_at: int | None = None


class _Server(ThreadingHTTPServer):
    """On Windows SO_REUSEADDR lets a second socket bind a port another app already listens on (weboss or lip-reader
    on 1455), and the callbacks then reach either app. Qwen binds 1455 exclusively, so a taken port fails the bind."""
    allow_reuse_address = os.name != 'nt'
    daemon_threads = True

    def server_bind(self):
        if os.name == 'nt':
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):  # noqa: N802
        from . import flows
        url = urlparse(self.path)
        if url.path != '/auth/callback':
            body, status, kind = b'Not Found', 404, 'text/plain'
        else:
            status, page = flows.handle_callback(url.query)
            body, kind = page.encode('utf-8'), 'text/html; charset=utf-8'
        self.send_response(status)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def enabled() -> bool:
    return os.environ.get('QWEN_OAUTH_CALLBACK', '1') != '0'


def is_running() -> bool:
    return _server is not None


def ensure_running() -> bool:
    """Binds the listener if it is not bound yet and cancels a pending release. False when the port is taken
    (the paste field is the path then)."""
    global _server, _release_at
    with _lock:
        _release_at = None
        if _server is not None:
            return True
        if not enabled():
            return False
        try:
            server = _Server((HOST, PORT), _Handler)
        except OSError as error:
            log.warning('[OAUTH] Could not start callback server on port %s: %s. Manual paste fallback will be used.', PORT, error)
            return False
        _server = server
        threading.Thread(target=server.serve_forever, name='oauth-callback-1455', daemon=True).start()
        log.info('[OAUTH] Callback server listening on %s:%s', HOST, PORT)
        return True


def release_when_idle() -> None:
    """Arms the 60 s release (no pending flow is left). A new flow cancels it."""
    global _release_at
    with _lock:
        if _server is not None and _release_at is None:
            _release_at = config.now_ms() + GRACE_MS


def tick() -> None:
    with _lock:
        due = _server is not None and _release_at is not None and config.now_ms() >= _release_at
    if due:
        stop()


def stop() -> None:
    global _server, _release_at
    with _lock:
        server, _server, _release_at = _server, None, None
    if server is not None:
        server.shutdown()
        server.server_close()
        log.info('[OAUTH] Callback server closed')

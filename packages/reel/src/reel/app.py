"""``reel app``: the page in a window of its own, for the desktop.

It starts the same server as ``reel serve`` on a free port of this machine, signs its own window in, and shows the
page there. Closing the window ends the app and nothing else: launches, probes and rentguard's watches are
processes of their own and carry on. With no window toolkit on the machine (``pywebview`` is the ``app`` extra, and
is installed on a Mac by install.sh) it opens the page in the default browser instead.
"""
from __future__ import annotations

import socket
import threading
import time
import urllib.request

from . import web


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Bridge:
    """What the page can ask of the window: only to choose a file with the system's own dialog."""

    def __init__(self):
        self.window = None

    def pick_file(self):
        import webview
        found = self.window.create_file_dialog(webview.OPEN_DIALOG, allow_multiple=False) if self.window else None
        return found[0] if found else None


def start_server(port: int, token: str) -> threading.Thread:
    import uvicorn
    server = uvicorn.Server(uvicorn.Config(web.build(token=token, local_only=True), host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(100):                                         # until it answers
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=1)
            break
        except urllib.error.HTTPError:
            break                                                # it answered: 401 without the token is an answer
        except OSError:
            time.sleep(0.1)
    return thread


def run(browser: bool = False) -> int:
    token, port = web.app_token(), free_port()
    start_server(port, token)
    from . import notify
    from .index import Index
    notify.start(Index)                                          # desktop notifications while the app is open
    url = web.address("127.0.0.1", port, token)
    window = None
    if not browser:
        try:
            import webview
            bridge = Bridge()
            window = webview.create_window("Reel", url, width=1280, height=860, min_size=(420, 560), js_api=bridge)
            bridge.window = window
        except Exception as e:                                   # no toolkit, or no display
            print(f"reel: no window could be opened here ({type(e).__name__}: {e}); using the browser", flush=True)
    if window is not None:
        import webview
        webview.start()
        return 0
    import webbrowser
    print(f"reel: open {url}", flush=True)
    webbrowser.open(url)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        return 0

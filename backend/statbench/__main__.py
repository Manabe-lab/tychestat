"""`python -m statbench` — start the local server and open the browser.

If TycheStat is already running on the port (for example a second double-click on the desktop
icon), no second server is started: the browser is just pointed at the running one.
"""
from __future__ import annotations

import argparse
import json
import socket
import threading
import urllib.request
import webbrowser


def already_running(host: str, port: int) -> bool | None:
    """True if TycheStat answers on the port, False if the port is free, None if something else uses it."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        if s.connect_ex((host, port)) != 0:
            return False
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/api/meta", timeout=2) as r:
            return "version" in json.load(r)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(prog="statbench")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    url = f"http://{args.host}:{args.port}/"
    state = already_running(args.host, args.port)
    if state:
        print(f"TycheStat はすでに起動しています / TycheStat is already running: {url}")
        if not args.no_browser:
            webbrowser.open(url)
        return
    if state is None:
        raise SystemExit(f"ポート {args.port} はほかのプログラムが使っています。--port で別の番号を指定してください。\n"
                         f"Port {args.port} is used by another program. Choose another one with --port.")
    import uvicorn  # imported here so that the check above is quick

    if not args.no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    print(f"TycheStat: {url}")
    print("このウィンドウを閉じると TycheStat は終了します(Ctrl+C でも終了)。")
    print("Closing this window (or Ctrl+C) stops TycheStat.")
    uvicorn.run("statbench.server:app", host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()

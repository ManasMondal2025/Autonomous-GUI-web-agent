#!/usr/bin/env python3
"""Local CLI and Chrome native messaging host for the Ubuntu controller."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import queue
import re
import shlex
import shutil
import socket
import socketserver
import stat
import struct
import sys
import threading
import uuid

HOST = "org.venus.ubuntu_chrome_bridge"
LIMIT = 4 * 1024 * 1024
TIMEOUT = 25
RUNTIME = Path(f"/tmp/venus-ubuntu-{os.getuid()}")
ADDRESS = RUNTIME / "chrome.sock"


def private_runtime():
    RUNTIME.mkdir(mode=0o700, exist_ok=True)
    metadata = RUNTIME.lstat()
    if (not stat.S_ISDIR(metadata.st_mode) or metadata.st_uid != os.getuid()
            or stat.S_IMODE(metadata.st_mode) != 0o700):
        raise RuntimeError(f"Expected a private directory owned by this user at {RUNTIME}")


def install(extension_id):
    if not re.fullmatch(r"[a-p]{32}", extension_id):
        raise ValueError("Copy the 32-character extension ID from chrome://extensions")
    base = Path.home() / ".config/google-chrome/NativeMessagingHosts"
    base.mkdir(parents=True, exist_ok=True)
    launcher = base / f"{HOST}.sh"
    program = base / f"{HOST}.py"
    script = f"#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(program))} host \"$@\"\n"
    manifest = {
        "name": HOST, "description": "Venus Ubuntu Chrome Bridge",
        "path": str(launcher), "type": "stdio",
        "allowed_origins": [f"chrome-extension://{extension_id}/"],
    }
    for path, content, mode in [
        (program, Path(__file__).read_text(encoding="utf-8"), 0o600),
        (launcher, script, 0o700),
        (base / f"{HOST}.json", json.dumps(manifest, indent=2) + "\n", 0o600),
    ]:
        temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}")
        with os.fdopen(
            os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode), "w"
        ) as output:
            output.write(content)
        os.replace(temp, path)
    print("Installed the Chrome native host for this Ubuntu user.")


def receive_native():
    header = sys.stdin.buffer.read(4)
    if not header:
        return None
    if len(header) != 4:
        raise RuntimeError("Incomplete Chrome native message header")
    size, = struct.unpack("=I", header)
    if not 0 < size <= LIMIT:
        raise RuntimeError("Chrome native message exceeds the bridge limit")
    body = sys.stdin.buffer.read(size)
    if len(body) != size:
        raise RuntimeError("Incomplete Chrome native response")
    return json.loads(body)


def host(origin):
    if not re.fullmatch(r"chrome-extension://[a-p]{32}/?", origin):
        raise ValueError("This mode is started by the Chrome extension")
    private_runtime()
    lock_path = RUNTIME / "host.lock"
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("A Chrome bridge session is already attached") from error
        ADDRESS.unlink(missing_ok=True)
        pending = {}
        pending_lock = threading.Lock()
        send_lock = threading.Lock()

        class Handler(socketserver.StreamRequestHandler):
            def handle(self):
                self.request.settimeout(3)
                request_id = uuid.uuid4().hex
                try:
                    raw = self.rfile.readline(LIMIT + 1)
                    if not raw or len(raw) > LIMIT:
                        raise ValueError("Invalid local request size")
                    request = json.loads(raw)
                    if not isinstance(request, dict) or not isinstance(request.get("command"), str):
                        raise ValueError("Browser request must include a command")
                    args = request.get("args", {})
                    if not isinstance(args, dict):
                        raise ValueError("Browser request args must be an object")
                    body = json.dumps(
                        {"id": request_id, "command": request["command"], "args": args}
                    ).encode()
                    if len(body) > 1024 * 1024:
                        raise ValueError("Command exceeds Chrome's native message size")
                    replies = queue.Queue(maxsize=1)
                    with pending_lock:
                        pending[request_id] = replies
                    with send_lock:
                        sys.stdout.buffer.write(struct.pack("=I", len(body)) + body)
                        sys.stdout.buffer.flush()
                    response = replies.get(timeout=TIMEOUT)
                    response.pop("id", None)
                except queue.Empty:
                    response = {"error": "Chrome timed out. Inspect the current page before retrying."}
                except (OSError, ValueError, RuntimeError) as error:
                    response = {"error": str(error)}
                finally:
                    with pending_lock:
                        pending.pop(request_id, None)
                try:
                    self.wfile.write(json.dumps(response).encode() + b"\n")
                except OSError:
                    pass

        old_mask = os.umask(0o077)
        try:
            server = socketserver.ThreadingUnixStreamServer(str(ADDRESS), Handler)
        finally:
            os.umask(old_mask)
        server.daemon_threads = True
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            while (message := receive_native()) is not None:
                with pending_lock:
                    reply = pending.pop(message.get("id"), None)
                if reply is not None:
                    reply.put_nowait(message)
        finally:
            server.shutdown()
            server.server_close()
            ADDRESS.unlink(missing_ok=True)


def request(command, args=None):
    """Make one local browser RPC and return its result."""
    private_runtime()
    payload = json.dumps({"command": command, "args": args or {}}).encode() + b"\n"
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(TIMEOUT + 3)
        try:
            connection.connect(str(ADDRESS))
        except (FileNotFoundError, ConnectionRefusedError) as error:
            raise RuntimeError("No browser attached. Click the Venus bridge icon in the Chrome tab.") from error
        connection.sendall(payload)
        with connection.makefile("rb") as incoming:
            raw = incoming.readline(LIMIT + 1)
    if not raw or len(raw) > LIMIT:
        raise RuntimeError("Chrome bridge returned no response or exceeded its size limit")
    response = json.loads(raw)
    if "error" in response:
        raise RuntimeError(response["error"])
    return response["result"]


def save_download(download_id, directory):
    downloads = request("downloads")["downloads"]
    entry = next((item for item in downloads if item["id"] == download_id), None)
    if not entry or entry["state"] != "complete" or not entry["exists"] or not entry["filename"]:
        raise RuntimeError("The session has no confirmed completed download with that ID")
    source = Path(entry["filename"])
    destination_dir = Path(directory).expanduser()
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / source.name
    with source.open("rb") as incoming, os.fdopen(
        os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb"
    ) as output:
        try:
            shutil.copyfileobj(incoming, output)
        except BaseException:
            destination.unlink()
            raise
    return {"id": download_id, "path": str(destination.resolve())}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="mode", required=True)
    sub.add_parser("install").add_argument("extension_id")
    sub.add_parser("host", help=argparse.SUPPRESS).add_argument("origin")
    rpc = sub.add_parser("call", help="perform one browser command and print a JSON result")
    rpc.add_argument("command", choices=[
        "tabs", "open", "focus", "navigate", "back", "forward", "reload", "close",
        "inspect", "query", "click", "fill", "select", "stable", "downloads", "events",
        "screenshot", "prepare_view"
    ])
    rpc.add_argument("args_json", nargs="?", default="{}", help="JSON object or - to read stdin")
    save = sub.add_parser("save-download")
    save.add_argument("id", type=int)
    save.add_argument("directory")
    options = cli.parse_args()
    if options.mode == "install":
        install(options.extension_id)
    elif options.mode == "host":
        host(options.origin)
    elif options.mode == "save-download":
        print(json.dumps(save_download(options.id, options.directory), indent=2))
    else:
        args = json.load(sys.stdin) if options.args_json == "-" else json.loads(options.args_json)
        if not isinstance(args, dict):
            raise ValueError("The JSON arguments must be an object")
        print(json.dumps(request(options.command, args), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)

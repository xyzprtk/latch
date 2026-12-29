import http.client
import os
import ssl
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UPSTREAM_HOST = "opencode.ai"
UPSTREAM_BASE = "/inference/go/openai/v1"
HOP_BY_HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "authorization",
    "content-length",
}


class ProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    api_key = ""

    def log_message(self, fmt: str, *args: object) -> None:
        return

    def _respond_health(self) -> None:
        body = b"ok\n"
        self.send_response(200)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_request_body(self) -> bytes:
        length = self.headers.get("Content-Length")
        if length is not None:
            return self.rfile.read(int(length))
        return b""

    def _proxy(self) -> None:
        if self.path == "/health":
            self._respond_health()
            return
        body = self._read_request_body()
        path = self.path
        if path.startswith("/v1"):
            path = path[3:]
        target = UPSTREAM_BASE + path
        headers: dict[str, str] = {}
        for name, value in self.headers.items():
            lowered = name.lower()
            if lowered in HOP_BY_HOP:
                continue
            headers[name] = value
        headers["Authorization"] = f"Bearer {self.api_key}"
        headers["Host"] = UPSTREAM_HOST
        headers["Accept-Encoding"] = "identity"
        if body:
            headers["Content-Length"] = str(len(body))
        connection = http.client.HTTPSConnection(
            UPSTREAM_HOST,
            timeout=600,
            context=ssl.create_default_context(),
        )
        try:
            connection.request(self.command, target, body=body or None, headers=headers)
            response = connection.getresponse()
            self.send_response(response.status)
            for name, value in response.getheaders():
                lowered = name.lower()
                if lowered in HOP_BY_HOP or lowered == "content-length":
                    continue
                self.send_header(name, value)
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            while True:
                chunk = response.read(4096)
                if not chunk:
                    break
                self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:
            try:
                body = f"proxy error: {type(exc).__name__}: {exc}".encode()
                self.send_response(502)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except Exception:
                return
        finally:
            connection.close()

    def do_GET(self) -> None:
        self._proxy()

    def do_POST(self) -> None:
        self._proxy()

    def do_PUT(self) -> None:
        self._proxy()

    def do_DELETE(self) -> None:
        self._proxy()


def main() -> None:
    port = int(os.environ.get("PORT", "8080"))
    ProxyHandler.api_key = os.environ.get("OPENCODE_API_KEY", "").strip()
    if not ProxyHandler.api_key:
        print("OPENCODE_API_KEY is not set", file=sys.stderr)
        raise SystemExit(1)
    server = ThreadingHTTPServer(("0.0.0.0", port), ProxyHandler)
    server.serve_forever()


if __name__ == "__main__":
    main()

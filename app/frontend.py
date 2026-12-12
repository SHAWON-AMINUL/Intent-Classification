from __future__ import annotations

import json
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from app.router.intent_router import route, tool_probability

ROOT = Path(__file__).resolve().parent
STATIC_DIR = ROOT / "static"


class FrontendHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(STATIC_DIR), **kwargs)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/route":
            question = parse_qs(parsed.query).get("q", [""])[0].strip()
            probability = tool_probability(question)
            payload = {
                "question": question,
                "route": route(question),
                "tool_probability": probability,
            }
            self._send_json(payload)
            return
        super().do_GET()

    def _send_json(self, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args) -> None:
        return


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 8765), FrontendHandler)
    print("Router frontend: http://127.0.0.1:8765")
    server.serve_forever()


if __name__ == "__main__":
    main()

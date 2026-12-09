"""GET /api/sections -> every indexed subsection, for the Browse page. No model, no Claude."""
import json
from http.server import BaseHTTPRequestHandler
from pathlib import Path

DATA = (Path(__file__).resolve().parent.parent / "chunks.json").read_bytes()


class handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "public, max-age=3600, s-maxage=86400")
        self.end_headers()
        self.wfile.write(DATA)

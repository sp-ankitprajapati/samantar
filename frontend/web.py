"""Serves the web page and the sample programs through the HTTP API, so the
whole app lives behind one URL."""
import base64
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json",
    ".c": "text/plain; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
}
BINARY = {".png", ".ico"}


def _file(path: str):
    rel = (path or "/").lstrip("/") or "index.html"
    full = os.path.realpath(os.path.join(ROOT, rel))
    ext = os.path.splitext(full)[1].lower()
    if not full.startswith(ROOT + os.sep) or ext not in TYPES or not os.path.isfile(full):
        return None, None
    return full, ext


def handler(event, context=None):
    full, ext = _file(event.get("rawPath", "/"))
    if not full:
        return {"statusCode": 404, "headers": {"Content-Type": "text/plain"}, "body": "not found"}
    with open(full, "rb") as f:
        data = f.read()
    headers = {
        "Content-Type": TYPES[ext],
        "Cache-Control": "no-cache" if ext == ".html" else "public, max-age=300",
        "X-Content-Type-Options": "nosniff",
    }
    if ext in BINARY:
        return {"statusCode": 200, "headers": headers, "isBase64Encoded": True,
                "body": base64.b64encode(data).decode()}
    return {"statusCode": 200, "headers": headers, "body": data.decode("utf-8")}

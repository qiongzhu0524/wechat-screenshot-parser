import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from chat_parser.recognition.glm_media import GlmMediaAnalyzer


class _JsonHandler(BaseHTTPRequestHandler):
    request_payload = None

    def do_POST(self):
        length = int(self.headers["Content-Length"])
        type(self).request_payload = json.loads(self.rfile.read(length))
        response = {
            "response": json.dumps(
                {
                    "media_type": "sticker",
                    "description": "卡通猫捂脸",
                    "visible_text": "",
                    "confidence": 0.9,
                },
                ensure_ascii=False,
            ),
            "done": True,
        }
        body = json.dumps(response, ensure_ascii=False).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        return


def test_glm_media_analyzer_requests_strict_json(tmp_path):
    image = tmp_path / "crop.jpg"
    image.write_bytes(b"fake-image")
    server = HTTPServer(("127.0.0.1", 0), _JsonHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        analyzer = GlmMediaAnalyzer(
            endpoint=f"http://127.0.0.1:{server.server_port}", model="vision"
        )
        result = analyzer.analyze(image)
    finally:
        server.shutdown()
        thread.join()

    assert result["description"] == "卡通猫捂脸"
    payload = _JsonHandler.request_payload
    assert payload is not None
    assert payload["stream"] is False
    assert payload["format"] == "json"
    assert payload["options"]["temperature"] == 0

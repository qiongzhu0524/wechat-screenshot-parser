import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from chat_parser.recognition.glm_ollama import GlmOcrRecognizer


class _StreamingHandler(BaseHTTPRequestHandler):
    request_payload = None

    def do_POST(self):
        length = int(self.headers["Content-Length"])
        type(self).request_payload = json.loads(self.rfile.read(length))
        frames = [
            {"response": "第一行\n", "done": False},
            {"response": "第二行", "done": False},
        ]
        body = b"".join(
            json.dumps(frame, ensure_ascii=False).encode("utf-8") + b"\n"
            for frame in frames
        )
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        return


def test_glm_recognizer_collects_stream_even_without_done_frame(tmp_path):
    image = tmp_path / "crop.jpg"
    image.write_bytes(b"fake-image")
    server = HTTPServer(("127.0.0.1", 0), _StreamingHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        recognizer = GlmOcrRecognizer(
            endpoint=f"http://127.0.0.1:{server.server_port}",
            model="glm-ocr:q8_0",
        )
        result = recognizer.recognize(image)
    finally:
        server.shutdown()
        thread.join()

    assert result.text == "第一行\n第二行"
    assert result.recognizer == "glm-ocr:q8_0"
    assert result.completed is False
    assert _StreamingHandler.request_payload["stream"] is True
    assert _StreamingHandler.request_payload["options"]["temperature"] == 0
    assert _StreamingHandler.request_payload["prompt"] == "逐字识别图片中的文字，只输出原文。"
    assert _StreamingHandler.request_payload["options"]["num_predict"] == 256

"""LlmClient against a fake llama-server that streams like the real one."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from apa_local.llm import LlmUnavailable, LocalLlm, clean_for_speech, stream_sentences


class FakeServer:
    def __init__(self, chunks, status=200, timings=None):
        self.chunks, self.status, self.timings = chunks, status, timings or {}
        self.requests = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                self.send_response(200 if self.path == "/health" else 404)
                self.end_headers()
                self.wfile.write(b'{"status":"ok"}')

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append(body)
                if outer.status != 200:
                    self.send_response(outer.status)
                    self.end_headers()
                    self.wfile.write(b'{"error":"model failed"}')
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for c in outer.chunks:
                    ev = {"choices": [{"delta": {"content": c}}]}
                    self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
                    self.wfile.flush()
                final = {"choices": [{"delta": {}, "finish_reason": "stop"}], "timings": outer.timings}
                self.wfile.write(f"data: {json.dumps(final)}\n\ndata: [DONE]\n\n".encode())

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.httpd.server_port}/v1"

    def close(self):
        self.httpd.shutdown()


@pytest.fixture
def server():
    s = FakeServer(["There is a ", "**door** ahead. It ", "is on your left", "."],
                   timings={"prompt_n": 512, "predicted_n": 14, "predicted_per_second": 21.5, "prompt_ms": 800})
    yield s
    s.close()


def test_streams_sentences_and_parses_timings(server):
    llm = LocalLlm(server.url, max_tokens=50)
    got = []
    r = llm.chat([{"role": "user", "content": "hi"}], on_sentence=got.append)
    assert got == ["There is a door ahead.", "It is on your left."]
    assert r.text == "There is a door ahead. It is on your left."
    assert r.prompt_tokens == 512 and r.tokens_per_s == 21.5 and r.prompt_ms == 800
    assert r.first_sentence_s is not None and r.first_sentence_s <= r.total_s
    assert server.requests[0]["stream"] is True and server.requests[0]["max_tokens"] == 50
    assert server.requests[0]["cache_prompt"] is True
    llm.chat([{"role": "user", "content": "hi"}], cache_prompt=False)
    assert server.requests[1]["cache_prompt"] is False


def test_health(server):
    assert LocalLlm(server.url).health()
    assert not LocalLlm("http://127.0.0.1:9/v1").health(timeout_s=0.5)


def test_server_error_raises():
    s = FakeServer([], status=500)
    try:
        with pytest.raises(LlmUnavailable, match="500"):
            LocalLlm(s.url).chat([{"role": "user", "content": "hi"}])
    finally:
        s.close()


def test_unreachable_raises():
    with pytest.raises(LlmUnavailable):
        LocalLlm("http://127.0.0.1:9/v1", timeout_s=1).chat([{"role": "user", "content": "x"}])


def test_stream_sentences_keeps_decimals_together():
    got = []
    stream_sentences(["The chair is 2.5 ", "feet away. Go left"], got.append)
    assert got == ["The chair is 2.5 feet away.", "Go left"]


def test_clean_for_speech():
    assert clean_for_speech("## **Door**  on `left`") == "Door on left"


def test_bad_url_is_unavailable_not_a_crash():
    with pytest.raises(LlmUnavailable):
        LocalLlm("None").chat([{"role": "user", "content": "x"}])


def test_sentence_cap_stops_long_answers():
    # Qwen answered "describe this room" with five sentences despite "keep it short".
    got = []
    text = stream_sentences(["This is a bedroom. There's a bed. ", "Behind it a dresser. ",
                             "There are posters. And a closet."], got.append, max_sentences=2)
    assert got == ["This is a bedroom.", "There's a bed."]
    assert text == "This is a bedroom. There's a bed."


def test_sentence_cap_closes_stream_early():
    pulled = []

    def deltas():
        for d in ["One. ", "Two. ", "Three. ", "Four. "]:
            pulled.append(d)
            yield d

    stream_sentences(deltas(), lambda s: None, max_sentences=2)
    assert pulled == ["One. ", "Two. "]  # stops reading as soon as the cap is hit


def test_client_applies_cap():
    s = FakeServer(["First. ", "Second. ", "Third."])
    try:
        got = []
        r = LocalLlm(s.url, max_sentences=2).chat([{"role": "user", "content": "x"}], on_sentence=got.append)
        assert got == ["First.", "Second."] and r.text == "First. Second."
    finally:
        s.close()


def test_cap_counts_sentences_ending_in_quotes():
    # Mac, Oct 25: three sentences got through a 2-sentence cap because one ended in Beer."
    got = []
    stream_sentences(['The room has a bed. There are posters, one says "Ted\'s Hoot Beer." ',
                      "There's also a lamp."], got.append, max_sentences=2)
    assert got == ["The room has a bed.", 'There are posters, one says "Ted\'s Hoot Beer."']
    got = []
    stream_sentences(["It says (exit only.) Go right."], got.append)
    assert got == ["It says (exit only.)", "Go right."]


def test_token_count_blank_when_timings_missing():
    # The sentence cap closes the stream before llama-server's final timings; the total in
    # `usage` (cached photo included) must not be reported as newly read tokens.
    s = FakeServer(["One. ", "Two. ", "Three."], timings={"prompt_n": 19})
    try:
        r = LocalLlm(s.url, max_sentences=2).chat([{"role": "user", "content": "x"}])
        assert r.prompt_tokens is None
        r = LocalLlm(s.url).chat([{"role": "user", "content": "x"}])
        assert r.prompt_tokens == 19
    finally:
        s.close()


def test_warns_when_model_only_thinks(caplog):
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from apa_local.llm import LocalLlm

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for piece in ["Let me", " look at", " the image"]:
                ev = {"choices": [{"delta": {"reasoning_content": piece}}]}
                self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        with caplog.at_level("WARNING"):
            r = LocalLlm(f"http://127.0.0.1:{srv.server_port}/v1").chat([{"role": "user", "content": "x"}])
        assert r.text == "" and "--reasoning off" in caplog.text
    finally:
        srv.shutdown()

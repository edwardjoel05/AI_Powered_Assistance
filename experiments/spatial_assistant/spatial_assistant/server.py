"""Local diagnostic viewer. No external assets, microphone capture or cloud API."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import secrets
import threading


def start_server(experiment,port=8765):
    token=secrets.token_urlsafe(24)
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):
            pass

        def send(self,status,body,content_type="application/json"):
            payload=body.encode() if isinstance(body,str) else json.dumps(body,allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type",content_type)
            self.send_header("Content-Length",str(len(payload)))
            self.send_header("Cache-Control","no-store")
            self.send_header("X-Content-Type-Options","nosniff")
            self.send_header("Content-Security-Policy","default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(payload)

        def trusted_host(self):
            return self.headers.get("Host") in {f"127.0.0.1:{self.server.server_port}",f"localhost:{self.server.server_port}"}

        def do_GET(self):
            if not self.trusted_host():
                return self.send(403,{"error":"Local host required"})
            if self.path=="/":
                html=(Path(__file__).parent/"web"/"index.html").read_text().replace("__TOKEN__",token)
                return self.send(200,html,"text/html; charset=utf-8")
            if self.path=="/api/state":
                return self.send(200,experiment.state())
            return self.send(404,{"error":"Not found"})

        def do_POST(self):
            if not self.trusted_host() or self.headers.get("X-APA-Token")!=token:
                return self.send(403,{"error":"Local page token required"})
            if self.path!="/api/ask":
                return self.send(404,{"error":"Not found"})
            try:
                length=int(self.headers.get("Content-Length","0"))
                if not 0<length<=4096:
                    raise ValueError("Invalid request size")
                body=json.loads(self.rfile.read(length))
                accepted=experiment.ask(body.get("question"),body.get("include_image") is True)
                self.send(202 if accepted else 409,{"accepted":accepted,"message":"Thinking locally…" if accepted else "A question is already running"})
            except (ValueError,TypeError) as exc:
                self.send(400,{"error":str(exc)})
    server=ThreadingHTTPServer(("127.0.0.1",port),Handler)
    thread=threading.Thread(target=server.serve_forever,daemon=True,name="diagnostic-ui")
    thread.start()
    return server

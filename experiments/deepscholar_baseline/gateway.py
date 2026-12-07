"""Local-only OpenAI-compatible budget gateway used by BOTH model libraries."""

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
from urllib.parse import urlsplit

import httpx

from .budget import GuardError, Ledger, MatchedLedger


class GatewayHTTPServer(ThreadingHTTPServer):
    # LOTUS sends bursts of 64 connections. Python 3.12's default backlog of
    # five is inappropriate here; preserve inference concurrency, not serialize it.
    request_queue_size = 128


class ModelGateway:
    def __init__(self, ledger: Ledger, backend: str, model: str, api_key: str, *, client=None, frontend_key="gateway-local"):
        parsed = urlsplit(backend)
        if (parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "::1"}
                or parsed.username or parsed.password or parsed.query or parsed.fragment
                or parsed.path.rstrip("/") != "/v1"):
            raise ValueError("Only an explicit loopback vLLM /v1 endpoint is supported")
        self.ledger, self.backend, self.model = ledger, backend.rstrip("/"), model.removeprefix("openai/")
        self.api_key = api_key
        self.frontend_key = frontend_key
        self.client = client or httpx.Client(timeout=120, follow_redirects=False, trust_env=False)
        self.verified = False
        self.trace = None

    def verify_backend(self):
        response = self.client.get(self.backend + "/models", headers={"Authorization": f"Bearer {self.api_key}"})
        response.raise_for_status()
        matches = [m for m in response.json().get("data", []) if m.get("id") == self.model]
        if len(matches) != 1 or matches[0].get("max_model_len") != self.ledger.limits.context_tokens:
            raise GuardError("Backend must advertise the exact configured model/context length")
        self.verified = True

    def complete(self, body):
        if not self.verified:
            raise GuardError("Backend context bounds not verified")
        body = dict(body)
        if body.get("model") not in {self.model, "openai/" + self.model}:
            raise GuardError("Unexpected model")
        if body.get("stream") or body.get("n", 1) != 1:
            raise GuardError("Only one non-streamed completion is supported")
        if not isinstance(body.get("messages"), list) or not body["messages"]:
            raise GuardError("Missing chat messages")
        output = body.get("max_completion_tokens", body.get("max_tokens"))
        if type(output) is not int or output <= 0:
            raise GuardError("An explicit output allowance is required")
        body.pop("max_completion_tokens", None)
        body["model"] = self.model
        body["stream"] = False
        # Explicitly consistent across SDK and LOTUS; this is a runtime setting,
        # not a different model. vLLM must serve the matching Qwen chat template.
        body["chat_template_kwargs"] = {"enable_thinking": False}
        body.pop("stream_options", None)

        def dispatch(allowance):
            body["max_tokens"] = allowance
            if self.trace:
                self.trace({"phase": "request", "body": body})
            response = self.client.post(
                self.backend + "/chat/completions", json=body,
                headers={"Authorization": f"Bearer {self.api_key}"},
            )
            response.raise_for_status()
            result = response.json()
            if self.trace:
                self.trace({"phase": "response", "body": result})
            return result
        if isinstance(self.ledger, MatchedLedger):
            if body.get("tools") or any(k in body for k in (
                    "chat_template", "documents", "continue_final_message",
                    "add_generation_prompt", "add_special_tokens", "truncate_prompt_tokens")):
                raise GuardError("Matched arms require the fixed text-only chat template")
            # vLLM renders the SAME chat template as completion; no tokenizer
            # approximation or full-context reservation. No inference occurs.
            try:
                tok_url = self.backend.removesuffix("/v1") + "/tokenize"
                tok_payload = ({k: body[k] for k in ("model", "messages", "chat_template_kwargs")}
                               | {"add_generation_prompt": True, "add_special_tokens": False})
                for attempt in range(2):
                    try:
                        counted = self.client.post(tok_url, json=tok_payload)
                        break
                    except (httpx.RemoteProtocolError, httpx.ReadError):
                        if attempt == 1:
                            raise
                counted.raise_for_status()
                count = counted.json().get("count")
                if type(count) is not int or count < 0:
                    raise GuardError("Invalid backend prompt count")
            except Exception as exc:
                with self.ledger.lock:
                    self.ledger.fatal = "Backend tokenization failed"
                    self.ledger.events.append({"kind": "tokenization_failed",
                                               "error_type": type(exc).__name__})
                    self.ledger._record("tokenization_failed")
                raise GuardError(self.ledger.fatal) from exc
            return self.ledger.infer(output, dispatch, prompt_tokens=count)
        return self.ledger.infer(output, dispatch)

    def handle(self, request: httpx.Request):
        """Also usable as an in-process httpx.MockTransport for offline tests."""
        try:
            if request.method != "POST" or request.url.path != "/v1/chat/completions":
                return httpx.Response(404, json={"error": {"message": "Route not allowed", "type": "guard"}})
            if request.headers.get("authorization") != f"Bearer {self.frontend_key}":
                return httpx.Response(401, json={"error": {"message": "Unauthorized", "type": "guard"}})
            return httpx.Response(200, json=self.complete(json.loads(request.content)))
        except Exception as exc:
            # Do not leak backend keys, prompts or provider exception bodies.
            return httpx.Response(400, json={"error": {"message": type(exc).__name__, "type": "guard"}})

    @contextmanager
    def serve(self):
        gateway = self
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass
            def do_POST(self):
                size = int(self.headers.get("Content-Length", "0"))
                if size <= 0 or size > 8_000_000:
                    self.send_error(413)
                    return
                response = gateway.handle(httpx.Request(
                    "POST", "http://127.0.0.1" + self.path, content=self.rfile.read(size),
                    headers={"authorization": self.headers.get("Authorization", "")},
                ))
                self.send_response(response.status_code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(response.content)))
                self.end_headers()
                self.wfile.write(response.content)
            def do_GET(self):
                self.send_error(404)
        server = GatewayHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1"
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

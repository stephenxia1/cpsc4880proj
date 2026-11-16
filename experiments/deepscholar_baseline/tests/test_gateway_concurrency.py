"""Exercise the real loopback listener with LOTUS-sized bursts, no inference."""
from concurrent.futures import ThreadPoolExecutor
import threading

import httpx

from experiments.deepscholar_baseline.budget import Ledger, ObservationLimits
from experiments.deepscholar_baseline.gateway import GatewayHTTPServer, ModelGateway


def test_real_gateway_accepts_64_concurrent_clients():
    assert GatewayHTTPServer.request_queue_size >= 64
    ledger = Ledger(ObservationLimits(context_tokens=1000, output_tokens=100))
    def backend(request):
        if request.method == "GET":
            return httpx.Response(200, json={"data": [
                {"id": "fixture", "max_model_len": 1000},
            ]})
        return httpx.Response(200, json={
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        })
    gateway = ModelGateway(ledger, "http://127.0.0.1:9/v1", "fixture", "local",
        client=httpx.Client(transport=httpx.MockTransport(backend)))
    gateway.verify_backend()
    barrier = threading.Barrier(64)
    with gateway.serve() as base, httpx.Client(trust_env=False, timeout=10,
            limits=httpx.Limits(max_connections=64)) as client:
        def call(_):
            barrier.wait(timeout=20)
            response = client.post(base + "/chat/completions",
                headers={"Authorization": "Bearer gateway-local"},
                json={"model": "fixture", "messages": [
                    {"role": "user", "content": "OPAQUE_OFFLINE"},
                ], "max_tokens": 100})
            response.raise_for_status()
            return response.json()
        with ThreadPoolExecutor(max_workers=64) as pool:
            results = list(pool.map(call, range(64)))
    assert len(results) == ledger.model_calls == 64
    assert ledger.reported_tokens == 64 * 15
    assert ledger.fatal is None

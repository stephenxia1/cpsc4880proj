"""Loaded by Python at startup in DeepScholar-Bench's scorer process only (deepscholar.py puts
this folder on its PYTHONPATH). It changes nothing about what the scorer computes; it makes
its OpenAlex citation-count lookups (document_importance) dependable:

- adds our OPENALEX_API_KEY: without a key OpenAlex allows ~100 searches a day, so a single
  scoring run ran out partway and every later lookup failed;
- caches each successful response on disk (MOT_OA_SCORER_CACHE), so ground-truth references
  are looked up once for all runs and rescoring costs nothing;
- appends every failed lookup to MOT_OA_SCORER_FAILURES. The scorer treats a failed lookup
  as "no citation count" and carries on, which silently lowers the metric; deepscholar.py
  reads this file and withholds document_importance when it is not empty.
"""

import json
import os
import sqlite3
import threading
import time
from urllib.parse import urlencode

try:
    import requests
except ImportError:  # not the scorer's environment
    requests = None

if requests is not None and os.environ.get("MOT_OA_SCORER_CACHE"):
    _HOST = "https://api.openalex.org/"
    _get = requests.get
    _lock = threading.Lock()
    _db = sqlite3.connect(os.environ["MOT_OA_SCORER_CACHE"], check_same_thread=False, timeout=60)
    _db.execute("CREATE TABLE IF NOT EXISTS responses (url TEXT PRIMARY KEY, body TEXT)")
    _db.execute("CREATE TABLE IF NOT EXISTS cooldown (id INTEGER PRIMARY KEY, until_epoch REAL)")
    _db.commit()

    class _Cached:
        status_code = 200

        def __init__(self, body):
            self.text = body

        def json(self):
            return json.loads(self.text)

        def raise_for_status(self):
            return None

    def _record_failure(url, reason):
        path = os.environ.get("MOT_OA_SCORER_FAILURES")
        if path:
            with _lock, open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"url": url, "error": reason}) + "\n")

    def get(url, *args, **kwargs):
        if not isinstance(url, str) or not url.startswith(_HOST):
            return _get(url, *args, **kwargs)
        prefix = _HOST + "works?search="
        if url.startswith(prefix) and "&mailto=" in url:
            title, mail = url[len(prefix):].rsplit("&mailto=", 1)
            if any(c in title for c in "&\n#+%"):
                url = _HOST + "works?" + urlencode({"search": title, "mailto": mail})
        with _lock:
            row = _db.execute("SELECT body FROM responses WHERE url = ?", (url,)).fetchone()
            cooldown = _db.execute("SELECT until_epoch FROM cooldown WHERE id = 1").fetchone()
        if row is not None:
            return _Cached(row[0])
        if cooldown and cooldown[0] > time.time():
            _record_failure(url, "HTTP 429 (shared OpenAlex quota cooldown)")
            return _cooldown_response(url)
        params = dict(kwargs.pop("params", None) or {})
        if os.environ.get("OPENALEX_API_KEY"):
            params["api_key"] = os.environ["OPENALEX_API_KEY"]
        try:
            response = _get(url, *args, params=params, **kwargs)
        except Exception as e:
            _record_failure(url, type(e).__name__)
            raise
        if response.status_code == 200:
            with _lock:
                _db.execute("INSERT OR REPLACE INTO responses VALUES (?, ?)", (url, response.text))
                _db.commit()
        else:
            _record_failure(url, f"HTTP {response.status_code}")
            if response.status_code == 429:
                try:
                    delay = max(3.0, float(response.headers.get("Retry-After", 60)))
                except (TypeError, ValueError):
                    delay = 60.0
                with _lock:
                    _db.execute("INSERT INTO cooldown VALUES (1, ?) ON CONFLICT(id) DO UPDATE "
                                "SET until_epoch = max(until_epoch, excluded.until_epoch)",
                                (time.time() + delay,))
                    _db.commit()
        return response

    def _cooldown_response(url):
        response = requests.Response()
        response.status_code = 429
        response.url = url
        return response

    requests.get = get

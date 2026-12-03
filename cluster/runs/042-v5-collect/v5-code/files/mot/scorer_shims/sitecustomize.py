"""Loaded by Python at startup in DeepScholar-Bench's scorer process only (deepscholar.py puts
this folder on its PYTHONPATH). It changes nothing about what the scorer computes; it makes
its OpenAlex citation-count lookups (document_importance) dependable:

- adds our OPENALEX_API_KEY: [REDACTED] a key OpenAlex allows ~100 searches a day, so a single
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
        with _lock:
            row = _db.execute("SELECT body FROM responses WHERE url = ?", (url,)).fetchone()
        if row is not None:
            return _Cached(row[0])
        params = dict(kwargs.pop("params", None) or {})
        if os.environ.get("OPENALEX_API_KEY"):
            params["api_key"] = os.environ["OPENALEX_API_KEY"]
        try:
            response = _get(url, *args, params=params, **kwargs)
        except Exception as e:
            _record_failure(url, repr(e))
            raise
        if response.status_code == 200:
            with _lock:
                _db.execute("INSERT OR REPLACE INTO responses VALUES (?, ?)", (url, response.text))
                _db.commit()
        else:
            _record_failure(url, f"HTTP {response.status_code}")
        return response

    requests.get = get

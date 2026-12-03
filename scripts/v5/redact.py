"""Masks secrets in text before it is printed or copied into the repository.

Masks every value in the checkout's .env whose name looks like a key or token, the same for
the process environment, key-like URL/JSON parameters, bearer tokens and e-mail addresses.
"""
import os
import re
from pathlib import Path


def _secrets(checkout):
    values = set()
    try:
        from dotenv import dotenv_values
        for k, v in dotenv_values(Path(checkout) / ".env").items():
            if v and len(v.strip()) >= 6 and re.search(r"KEY|TOKEN|SECRET|PASS", k, re.I):
                values.add(v.strip())
    except Exception:
        pass
    for k, v in os.environ.items():
        if v and len(v.strip()) >= 6 and re.search(r"API_KEY|TOKEN|SECRET|PASSWORD", k):
            values.add(v.strip())
    return sorted(values, key=len, reverse=True)


SECRETS = _secrets(Path.cwd())
PATTERNS = [
    (re.compile(r"(api[_-]?key|apikey|x-api-key|token|mailto|email)(=|\":\s*\"|:\s*)([^&\s\"',}]+)", re.I),
     r"\1\2[REDACTED]"),
    (re.compile(r"sk-[A-Za-z0-9_-]{10,}"), "[REDACTED]"),
    (re.compile(r"Bearer\s+\S+"), "Bearer [REDACTED]"),
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "[EMAIL]"),
]


def redact(text):
    for s in SECRETS:
        text = text.replace(s, "[REDACTED]")
    for pat, rep in PATTERNS:
        text = pat.sub(rep, text)
    return text


class Out:
    def __init__(self, stream):
        self.stream = stream

    def write(self, s):
        return self.stream.write(redact(s))

    def flush(self):
        self.stream.flush()

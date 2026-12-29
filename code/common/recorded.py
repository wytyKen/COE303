"""Content-addressed responses for prospective experiments. No network in replay mode."""
from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import requests

from common.llm import LLMResponse, get_client
from common.schema import Usage


def digest(value):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf8")).hexdigest()


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    tmp.replace(path)


class Journal:
    """Identical requests share a response only within a caller-supplied task scope.

    A single worker owns each task. Commit responses before returning. A repeat
    after interruption reuses saved calls. The log excludes secrets and reasoning.
    """
    def __init__(self, path, *, live=False, limit=0, thinking=False, token_limit=0):
        self.path = Path(path)
        self.live = live
        self.max_tokens = 8192 if thinking else 1536
        self.thinking = thinking
        self.limit = limit
        self.token_limit = token_limit
        self.lock = threading.Lock()
        self.rows = {}
        self.pending = set()
        self.used = set()
        if self.path.exists():
            for line in self.path.read_text(encoding="utf8").splitlines():
                row = json.loads(line)
                if row["key"] in self.rows:
                    raise ValueError("Duplicate key in " + str(self.path))
                self.rows[row["key"]] = row
        self.attempts = len(self.rows)
        self.tokens = sum(r["usage"]["prompt_tokens"] + r["usage"]["completion_tokens"]
                          for r in self.rows.values())
        if live:
            self.client, _ = get_client("api")
            if self.client.base_url != "https://api.deepseek.com" or self.client.model != "deepseek-flash":
                raise ValueError("This protocol requires the configured DeepSeek Flash endpoint")
            self.path.parent.mkdir(exist_ok=True, parents=True)

    def ask(self, scope, messages, temperature):
        payload = dict(model="deepseek-flash", messages=messages, temperature=temperature,
                       max_tokens=self.max_tokens,
                       thinking={"type": "enabled" if self.thinking else "disabled"})
        key = digest([scope, payload])
        with self.lock:
            self.used.add(key)
            if key in self.rows:
                row = self.rows[key]
                return key, LLMResponse(row["answer"], Usage(**row["usage"]), row["finish"])
            if not self.live:
                raise ValueError(f"Missing recording for {scope} in {self.path.name}")
            if key in self.pending:
                raise ValueError("Concurrent duplicate request in same task scope")
            if self.attempts >= self.limit or self.tokens >= self.token_limit:
                raise RuntimeError("Study limit reached. Recorded calls have been preserved.")
            self.attempts += 1
            self.pending.add(key)
        try:
            obj = self._request(payload, scope)
        except Exception:
            with self.lock:
                self.pending.discard(key)
            raise
        usage = Usage(api_calls=1, prompt_tokens=obj["usage"]["prompt_tokens"],
                      completion_tokens=obj["usage"]["completion_tokens"])
        choice = obj["choices"][0]
        answer = choice["message"]["content"] or ""
        row = dict(key=key, scope=scope, model=obj["model"], finish=choice["finish_reason"],
                   timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   usage=vars(usage), answer=answer)
        with self.lock:
            with self.path.open("a", encoding="utf8", newline="\n") as out:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
            self.rows[key] = row
            self.pending.remove(key)
            self.tokens += usage.prompt_tokens + usage.completion_tokens
        return key, LLMResponse(answer, usage, row["finish"])

    def _request(self, payload, scope):
        """Use a short timeout for non-thinking calls. Charge retries to the limit."""
        for attempt in range(3):
            if attempt:
                time.sleep(2**attempt)
                with self.lock:
                    if self.attempts >= self.limit or self.tokens >= self.token_limit:
                        raise RuntimeError("Study limit reached on retry")
                    self.attempts += 1
            try:
                response = requests.post(
                    self.client.base_url + "/chat/completions", json=payload,
                    headers={"Authorization": "Bearer " + self.client.api_key},
                    allow_redirects=False, timeout=(10, 180 if self.thinking else 35))
            except (requests.Timeout, requests.ConnectionError):
                if attempt == 2:
                    raise
                continue
            if response.status_code == 200:
                return response.json()
            if response.status_code not in (429, 500, 502, 503, 504) or attempt == 2:
                raise RuntimeError(f"API returned {response.status_code} in {scope}")

    def stats(self):
        rows = [self.rows[k] for k in sorted(self.used)]
        return dict(api_calls=len(rows), unused=len(self.rows)-len(rows),
                    models=dict(Counter(r["model"] for r in rows)),
                    finish=dict(Counter(r["finish"] for r in rows)),
                    prompt_tokens=sum(r["usage"]["prompt_tokens"] for r in rows),
                    completion_tokens=sum(r["usage"]["completion_tokens"] for r in rows))


class ScopedClient:
    def __init__(self, journal, scope):
        self.journal = journal
        self.scope = scope
        self.keys = []

    def chat(self, messages, temperature=0., **kwargs):
        key, result = self.journal.ask(self.scope, messages, float(temperature))
        self.keys.append(key)
        return result

"""Minimal LLM client for the evolution (standard library only).

Backends
    ollama   local Ollama server (default http://127.0.0.1:11434), data never leaves the machine
    openai   any OpenAI-compatible endpoint (base URL + key from environment), for later comparisons
    dummy    no model: returns the baseline heuristic with random parameter changes (pipeline tests)

Only the prompt text is sent: it holds the heuristic API, code and fitness numbers, never timetable data.
Every prompt and reply is logged by the caller for audit.
"""
from __future__ import annotations

import json
import os
import random
import re
import time
import urllib.request


class LLM:
    RETRIES = 4                     # tries per call; waits 30, 60, 120 s between them (HTTP 5xx, timeouts)

    def __init__(self, backend="ollama", model="qwen3.8:27b", temperature=0.8, think=False,
                 num_ctx=16384, timeout=900, host=None, seed=None):
        self.backend, self.model = backend, model
        self.temperature, self.think, self.num_ctx, self.timeout = temperature, think, num_ctx, timeout
        self.host = host or os.environ.get("OLLAMA_HOST_URL", "http://127.0.0.1:11434")
        self.rng = random.Random(seed)
        self.calls = 0
        self.seconds = 0.0
        self.tokens_out = 0
        self.retries = 0                # calls that needed another try

    def chat(self, system: str, user: str) -> str:
        t = time.time()
        if self.backend == "ollama":
            out = self._ollama(system, user)
        elif self.backend == "openai":
            out = self._openai(system, user)
        elif self.backend == "dummy":
            out = self._dummy()
        else:
            raise ValueError(self.backend)
        self.calls += 1
        self.seconds += time.time() - t
        return out

    def _post(self, url, payload, headers=None):
        """POST with retries: a server error (5xx), a dropped connection or a timeout is tried again after a
        pause; a client error (4xx, e.g. an unknown model) is raised at once."""
        import urllib.error
        for attempt in range(self.RETRIES):
            req = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST",
                                         headers={"Content-Type": "application/json", **(headers or {})})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.loads(r.read().decode())
            except urllib.error.HTTPError as e:
                if e.code < 500 or attempt == self.RETRIES - 1:
                    raise
                err = e
            except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as e:
                if attempt == self.RETRIES - 1:
                    raise
                err = e
            self.retries += 1
            print(f"LLM call failed ({type(err).__name__}: {str(err)[:120]}); retry {attempt + 1} in "
                  f"{30 * 2 ** attempt} s", flush=True)
            time.sleep(30 * 2 ** attempt)

    def _ollama(self, system, user):
        payload = dict(model=self.model, stream=False, keep_alive="60m", think=self.think,
                       messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                       options=dict(temperature=self.temperature, num_ctx=self.num_ctx,
                                    seed=self.rng.randrange(1 << 30)))
        r = self._post(self.host.rstrip("/") + "/api/chat", payload)
        self.tokens_out += r.get("eval_count", 0) or 0
        return r["message"]["content"]

    def _openai(self, system, user):
        base = os.environ["OPENAI_BASE_URL"].rstrip("/")
        key = os.environ.get("OPENAI_API_KEY", "")
        r = self._post(base + "/chat/completions",
                       dict(model=self.model, temperature=self.temperature,
                            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}]),
                       headers={"Authorization": f"Bearer {key}"})
        self.tokens_out += r.get("usage", {}).get("completion_tokens", 0)
        return r["choices"][0]["message"]["content"]

    def _dummy(self):
        from heuristic_api import BASELINE_CODE
        pm = round(self.rng.uniform(0.2, 0.8), 2)
        pr = round(self.rng.uniform(0.0, 1 - pm), 2)
        code = BASELINE_CODE.replace("P_MOVE = 0.5", f"P_MOVE = {pm}").replace("P_ROOM = 0.2", f"P_ROOM = {pr}")
        return "{Baseline with move probabilities %s / %s.}\n```python\n%s\n```" % (pm, pr, code)


def model_info(model, host=None):
    """Name, digest, size and parameters of an Ollama model as the server reports them (for run.json)."""
    host = (host or os.environ.get("OLLAMA_HOST_URL", "http://127.0.0.1:11434")).rstrip("/")
    try:
        with urllib.request.urlopen(host + "/api/tags", timeout=30) as r:
            tags = json.loads(r.read().decode()).get("models", [])
        m = next((t for t in tags if t.get("name") == model or t.get("model") == model), None)
        if m is None:
            return dict(model=model, found=False)
        d = m.get("details", {})
        return dict(model=model, found=True, digest=m.get("digest"), size_bytes=m.get("size"),
                    modified=m.get("modified_at"), family=d.get("family"), parameter_size=d.get("parameter_size"),
                    quantization=d.get("quantization_level"))
    except Exception as e:                                    # noqa: BLE001
        return dict(model=model, error=f"{type(e).__name__}: {e}")


def parse_reply(text: str, required=("select_move",)):
    """-> (thought, code) from '{thought} ```python code```' (code None if absent).
    The code block is the one that defines the first required function."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    prose = re.sub(r"```.*?```", " ", text, flags=re.S)       # the idea is outside the code blocks
    m = re.search(r"\{([^{}]*)\}", prose, flags=re.S)
    thought = m.group(1).strip() if m else ""
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.S)
    key = f"def {required[0]}"
    code = next((b for b in blocks if key in b), None)
    if code is None and key in text:
        code = text[text.index(key):]
    if not thought and code:
        thought = text.split("```")[0].strip()[:500]
    return thought, code

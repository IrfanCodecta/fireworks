"""Lean Fireworks REST client through the Möbius key vault.

Every request goes to $API_BASE_URL/api/keys/use/fireworks/api.fireworks.ai/...
with the app's own token; the vault adds the key. Never the official SDK: it
would also send the bearer as X-API-Key and leak the Möbius token.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

KEY = "fireworks"
HOST = "api.fireworks.ai"
TRAIN = "/training/v1/serverless/api/v1"
SDK_VERSION = "1.2.44"


class FireworksError(Exception):
    """A failed Fireworks call. kind says what the caller can do about it:
    denied     - the vault refused (sites not approved yet, or key paused)
    locked     - the owner's vault key is locked right now (resumes once unlocked)
    no_credits - the Fireworks account needs credits (402)
    busy       - retry later (5xx, timeouts, rate limits, capacity)
    slot_taken - the free tier allows one run per model and it is in use
    gone       - the resource no longer exists
    rejected   - Fireworks refused the request; retrying won't help
    """

    def __init__(self, kind: str, message: str, status: int | None = None, detail: str = ""):
        super().__init__(message)
        self.kind, self.message, self.status, self.detail = kind, message, status, detail


def _fireworks_message(raw: str) -> str:
    try:
        body = json.loads(raw)
    except ValueError:
        return raw[:300]
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])[:400]
        for key in ("message", "detail", "reason", "error"):
            if isinstance(body.get(key), str):
                return body[key][:400]
    return raw[:300]


def classify(status: int, raw: str, denied: bool) -> FireworksError:
    message = _fireworks_message(raw)
    low = message.lower()
    if status == 423:
        return FireworksError("locked", "Your Fireworks key is locked. Unlock it in Settings › Keys.", status, raw[:300])
    if status == 402 or "balance" in low and "credit" in low:
        return FireworksError("no_credits", "Your Fireworks account is out of credits. Add credits at fireworks.ai → Billing.", status, raw[:300])
    if denied and status != 429:
        return FireworksError("denied", message or "The key vault refused this request.", status, raw[:300])
    if status == 429 and ("concurrent" in low or "in use" in low):
        return FireworksError("slot_taken", message, status, raw[:300])
    if status in (408, 425, 429, 500, 502, 503, 504) or "capacity" in low:
        return FireworksError("busy", message or f"Fireworks answered {status}.", status, raw[:300])
    if status == 404:
        return FireworksError("gone", message or "Not found on Fireworks.", status, raw[:300])
    return FireworksError("rejected", message or f"Fireworks answered {status}.", status, raw[:300])


class Fireworks:
    def __init__(self, token: str | None = None, base: str | None = None, free_tier: bool = False):
        self.token = token or os.environ["APP_TOKEN"]
        self.base = (base or os.environ.get("API_BASE_URL") or "http://127.0.0.1:8000").rstrip("/")
        self.free_tier = free_tier

    # -- transport
    def call(self, method: str, path: str, body=None, timeout: float = 60, training: bool = False):
        headers = {"Authorization": f"Bearer {self.token}"}
        if body is not None:
            headers["Content-Type"] = "application/json"
        if training and self.free_tier:
            headers["Fireworks-Training-Tier"] = "free"
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(f"{self.base}/api/keys/use/{KEY}/{HOST}{path}", data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = response.read()
                return json.loads(raw) if raw.strip() else {}
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", "replace")
            raise classify(exc.code, raw, bool(exc.headers.get("X-Vault-Denied"))) from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise FireworksError("busy", f"Could not reach Fireworks ({type(exc).__name__}).") from None
        except ValueError:
            raise FireworksError("busy", "Fireworks sent an unreadable answer.") from None

    # -- account and catalogue
    def account(self) -> str:
        accounts = self.call("GET", "/v1/accounts", timeout=20).get("accounts") or []
        if not accounts:
            raise FireworksError("rejected", "This key has no Fireworks account.")
        return accounts[0]["name"].split("/", 1)[1]

    def trainable_models(self) -> list[dict]:
        out, token = [], ""
        for _ in range(10):
            page = self.call("GET", f"/v1/accounts/fireworks/models?pageSize=200&pageToken={token}", timeout=40)
            for m in page.get("models") or []:
                if m.get("supportsServerlessTraining"):
                    out.append({
                        "id": m["name"],
                        "name": m.get("displayName") or m["name"].rsplit("/", 1)[-1],
                        "servable_after_tuning": bool(m.get("supportsServerlessLora")),
                        "training_context": int(m.get("trainingContextLength") or 0),
                        "context": int(m.get("contextLength") or 0),
                        "description": (m.get("description") or "")[:300],
                    })
            token = page.get("nextPageToken") or ""
            if not token:
                break
        return out

    def model(self, name: str) -> dict:
        return self.call("GET", f"/v1/{name}", timeout=20)

    # -- tokenization through the model's own chat template
    def render(self, model: str, messages: list[dict]) -> list[int]:
        body = {"model": model, "messages": messages, "max_tokens": 1, "raw_output": True, "temperature": 0}
        answer = self.call("POST", "/inference/v1/chat/completions", body, timeout=60)
        return answer["choices"][0]["raw_output"]["prompt_token_ids"]

    def chat(self, model: str, messages: list[dict], max_tokens: int = 300, temperature: float = 0.0, timeout: float = 60, **extra) -> dict:
        body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature, **extra}
        answer = self.call("POST", "/inference/v1/chat/completions", body, timeout=timeout)
        choice = (answer.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        return {
            "text": message.get("content") or "",
            "reasoning": message.get("reasoning_content") or "",
            "finish_reason": choice.get("finish_reason"),
            "usage": answer.get("usage") or {},
        }

    # -- training (Tinker JSON wire)
    def train(self, op: str, body: dict, timeout: float = 60) -> dict:
        return self.call("POST", f"{TRAIN}/{op}", body, timeout=timeout, training=True)

    def create_session(self, tags: list[str]) -> str:
        answer = self.train("create_session", {"tags": tags, "user_metadata": {}, "sdk_version": SDK_VERSION, "type": "create_session"})
        return answer["session_id"]

    def submit(self, op: str, body: dict) -> str:
        """Start a future-returning operation; returns its request id."""
        answer = self.train(op, {**body, "type": op})
        request_id = answer.get("request_id")
        if not request_id:
            raise FireworksError("rejected", f"{op} returned no request id.")
        return request_id

    def poll(self, request_id: str) -> dict | None:
        """One look at a future: None while it is still running, else its result."""
        answer = self.train("retrieve_future", {"request_id": request_id}, timeout=45)
        kind = answer.get("type")
        if kind == "try_again":
            return None
        if kind in ("request_failed", "error") or (isinstance(answer.get("error"), (str, dict)) and "metrics" not in answer):
            message = answer.get("error_message") or answer.get("error") or answer
            raise FireworksError("rejected" if answer.get("category") != "server" else "busy", f"Fireworks: {str(message)[:400]}")
        return answer

    def heartbeat(self, session_id: str) -> None:
        self.train("session_heartbeat", {"session_id": session_id, "type": "session_heartbeat"}, timeout=20)

    def end_session(self, account: str, session_id: str) -> None:
        self.call("DELETE", f"/v1/accounts/{account}/trainingSessions/{session_id}", timeout=30)

    def sessions(self, account: str) -> list[dict]:
        return self.call("GET", f"/v1/accounts/{account}/trainingSessions?pageSize=100", timeout=20).get("trainingSessions") or []

    def checkpoints(self, account: str, session_id: str) -> list[dict]:
        path = f"/v1/accounts/{account}/trainingSessions/{session_id}/checkpoints?pageSize=100"
        return self.call("GET", path, timeout=30).get("trainingSessionCheckpoints") or []

    # -- publishing
    def promote(self, checkpoint: str, output_model: str, base_model: str) -> dict:
        return self.call("POST", f"/v1/{checkpoint}:promote", {"output_model": output_model, "base_model": base_model}, timeout=120)

    def load_serverless(self, account: str, model: str) -> dict:
        return self.call("POST", f"/v1/accounts/{account}/deployedModels", {"model": model, "serverless": True}, timeout=60)

    def deployed(self, account: str) -> list[dict]:
        return self.call("GET", f"/v1/accounts/{account}/deployedModels?pageSize=200", timeout=20).get("deployedModels") or []

    def get(self, name: str) -> dict:
        return self.call("GET", f"/v1/{name}", timeout=20)

    def unload(self, deployed_name: str) -> None:
        self.call("DELETE", f"/v1/{deployed_name}", timeout=60)

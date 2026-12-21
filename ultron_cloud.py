"""Cloud brains (OpenAI Responses API, Google Gemini API), reusing Ultron's tool loop and requests."""
from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path

import requests

KEY_FILE = Path(__file__).resolve().parent / "data/openai-key.dpapi"


def protect(data, decrypt=False):
    """Windows DPAPI: only this Windows account can decrypt the saved key."""
    if os.name != "nt":
        raise ValueError("Saved API keys require Windows. Set OPENAI_API_KEY instead.")
    class Blob(ctypes.Structure):
        _fields_ = [("size", ctypes.c_uint32), ("data", ctypes.POINTER(ctypes.c_ubyte))]
    buffer = ctypes.create_string_buffer(data)
    source = Blob(len(data), ctypes.cast(buffer, ctypes.POINTER(ctypes.c_ubyte)))
    target = Blob()
    crypt = ctypes.WinDLL("crypt32", use_last_error=True)
    func = crypt.CryptUnprotectData if decrypt else crypt.CryptProtectData
    if not func(ctypes.byref(source), None, None, None, None, 1, ctypes.byref(target)):
        raise ValueError("Windows could not unlock the API key. Save it again in Systems.")
    kernel = ctypes.WinDLL("kernel32")
    kernel.LocalFree.argtypes = [ctypes.c_void_p]
    try:
        return ctypes.string_at(target.data, target.size)
    finally:
        kernel.LocalFree(target.data)


def api_key():
    if KEY_FILE.exists():
        return protect(KEY_FILE.read_bytes(), decrypt=True).decode("utf-8")
    return os.environ.get("OPENAI_API_KEY", "").strip()


def save_key(value):
    value = str(value).strip()
    if not value.startswith("sk-") or not 20 <= len(value) <= 1024 or not value.isascii() or any(c.isspace() for c in value):
        raise ValueError("Enter a valid OpenAI API key in the key field, not in chat.")
    encrypted = protect(value.encode("utf-8"))
    KEY_FILE.parent.mkdir(exist_ok=True)
    staged = KEY_FILE.with_suffix(".tmp")
    staged.write_bytes(encrypted)
    staged.replace(KEY_FILE)


class OpenAIClient:
    provider = "openai"
    host = "https://api.openai.com/v1"

    def __init__(self, config):
        self.cfg = config

    def resolve_model(self):
        return self.cfg.get("brain", "cloud_model", "gpt-6.2-sol")

    def is_up(self):
        return bool(api_key())

    def is_local(self):
        return False

    def ensure_running(self, **kwargs):
        return self.is_up()

    def list_models(self, **kwargs):
        return [self.resolve_model()]

    def headers(self):
        key = api_key()
        if not key:
            raise RuntimeError("Add your OpenAI API key in Systems → Brain connection, or choose Local Ollama.")
        return {"Authorization": "Bearer " + key, "Content-Type": "application/json"}

    @staticmethod
    def check(response):
        if response.ok:
            return
        messages = {401: "API key rejected. Save a valid OpenAI key in Systems.",
                    403: "Your OpenAI account cannot access this model.",
                    404: "The selected OpenAI model is unavailable for this account.",
                    429: "OpenAI quota or rate limit reached. Check API billing or use Local Ollama."}
        raise RuntimeError(messages.get(response.status_code, f"OpenAI request failed (HTTP {response.status_code})."))

    def load_best(self, log=None):
        try:
            with requests.get(f"{self.host}/models/{self.resolve_model()}", headers=self.headers(), timeout=(5, 15)) as r:
                self.check(r)
        except requests.RequestException:
            raise RuntimeError("Cannot reach OpenAI. Check the internet connection, or choose Local Ollama.") from None
        return self.resolve_model()

    @staticmethod
    def inputs(messages):
        items = []
        for message in messages:
            if message.get("response_output"):
                # Preserve reasoning, signatures, call IDs and assistant phase within this tool turn.
                items.extend(message["response_output"])
            elif message["role"] == "tool":
                items.append({"type": "function_call_output", "call_id": message["tool_call_id"], "output": message["content"]})
            else:
                content = message.get("content", "")
                if message.get("images"):
                    content = [{"type": "input_text", "text": content}] + [
                        {"type": "input_image", "image_url": "data:image/png;base64," + img} for img in message["images"]]
                items.append({"role": message["role"], "content": content})
        return items

    def chat_stream(self, messages, on_token, cancel, model_override=None, tools=None, tool_calls=None):
        if cancel.is_set():
            return ""
        payload = {"model": model_override or self.resolve_model(), "input": self.inputs(messages),
                   "stream": True, "store": False, "reasoning": {"effort": "low"}, "max_output_tokens": 4096}
        if tools:
            payload["tools"] = [{"type": "function", **t["function"], "strict": True} for t in tools]
            payload["parallel_tool_calls"] = False
        full, completed = [], None
        try:
            with requests.post(self.host + "/responses", headers=self.headers(), json=payload,
                               stream=True, timeout=(10, 90)) as response:
                self.check(response)
                for line in response.iter_lines():
                    if cancel.is_set():
                        return "".join(full)
                    if not line.startswith(b"data: ") or line == b"data: [DONE]":
                        continue
                    event = json.loads(line[6:])
                    kind = event.get("type")
                    if kind in ("response.output_text.delta", "response.refusal.delta"):
                        text = event.get("delta", "")
                        full.append(text)
                        on_token(text)
                    elif kind == "response.completed":
                        completed = event["response"]
                    elif kind in ("error", "response.failed", "response.incomplete"):
                        raise RuntimeError("OpenAI could not complete this response. Check connection, account limits, or shorten the request.")
        except requests.RequestException:
            raise RuntimeError("OpenAI connection interrupted. No automatic retry was made; check any app actions before retrying.") from None
        if completed is None:
            raise RuntimeError("OpenAI stream ended without completion. Check results before retrying.")
        if tool_calls is not None:
            for item in completed.get("output", []):
                if item.get("type") == "function_call":
                    tool_calls.append({"id": item["call_id"], "function": {"name": item["name"], "arguments": item["arguments"]},
                                       "response_output": completed["output"]})
        return "".join(full)


# ══════════════════════════════════════════════════════════════════
#  Google Gemini
# ══════════════════════════════════════════════════════════════════
GEMINI_KEY_FILE = Path(__file__).resolve().parent / "data/gemini-key.dpapi"
GEMINI_DEFAULT = "gemini-3.5-flash-lite"


class CloudUnavailable(RuntimeError):
    """The cloud brain could not start an answer (quota, outage, no connection).
    Nothing was said or done yet, so the question can safely go to the local model."""


def gemini_key():
    if GEMINI_KEY_FILE.exists():
        return protect(GEMINI_KEY_FILE.read_bytes(), decrypt=True).decode("utf-8")
    return os.environ.get("GEMINI_API_KEY", "").strip()


def save_gemini_key(value):
    value = str(value).strip()
    if value.startswith("sk-") or not 20 <= len(value) <= 1024 or not value.isascii() or any(c.isspace() for c in value):
        raise ValueError("Enter a valid Gemini API key from Google AI Studio in the key field, not in chat.")
    encrypted = protect(value.encode("utf-8"))
    GEMINI_KEY_FILE.parent.mkdir(exist_ok=True)
    staged = GEMINI_KEY_FILE.with_suffix(".tmp")
    staged.write_bytes(encrypted)
    staged.replace(GEMINI_KEY_FILE)


class GeminiClient:
    provider = "gemini"
    host = "https://generativelanguage.googleapis.com/v1beta"

    def __init__(self, config):
        self.cfg = config

    def resolve_model(self):
        return self.cfg.get("brain", "gemini_model", GEMINI_DEFAULT) or GEMINI_DEFAULT

    def is_up(self):
        return bool(gemini_key())

    def is_local(self):
        return False

    def ensure_running(self, **kwargs):
        return self.is_up()

    def headers(self):
        key = gemini_key()
        if not key:
            raise RuntimeError("Add your Gemini API key in Setup → Brain connection, or choose Local Ollama.")
        return {"x-goog-api-key": key, "Content-Type": "application/json"}

    def check(self, response, starting=False):
        if response.ok:
            return
        detail = ""
        try:
            detail = str(response.json().get("error", {}).get("message", ""))[:200]
        except ValueError:
            pass
        code = response.status_code
        if code == 429:
            error = "Gemini quota or rate limit reached. The free tier allows only a few requests per minute and per day."
        elif code >= 500:
            error = f"Gemini is temporarily unavailable (HTTP {code})."
        elif code in (401, 403) or "API key" in detail:
            raise RuntimeError("Gemini rejected the API key. Save a valid key in Setup → Brain connection.")
        elif code == 404:
            raise RuntimeError(f"The Gemini model {self.resolve_model()} is not available for this key. Choose another in Setup → Brain connection.")
        else:
            raise RuntimeError(f"Gemini request failed (HTTP {code}). {detail}".strip())
        raise (CloudUnavailable if starting else RuntimeError)(error)

    def list_models(self, **kwargs):
        """Text models this key can call; the selected model first."""
        chosen = self.resolve_model()
        try:
            with requests.get(f"{self.host}/models", params={"pageSize": 200}, headers=self.headers(),
                              timeout=(5, kwargs.get("timeout") or 15)) as r:
                if not r.ok:
                    return [chosen]
                found = [m["name"].split("/", 1)[-1] for m in r.json().get("models", [])
                         if "generateContent" in m.get("supportedGenerationMethods", [])]
        except (requests.RequestException, RuntimeError, ValueError, KeyError):
            return [chosen]
        skip = ("tts", "image", "live", "embedding", "transcribe", "robotics", "computer-use", "audio", "banana", "omni")
        found = sorted(n for n in found if n.startswith("gemini-") and not any(word in n for word in skip))
        return [chosen] + [n for n in found if n != chosen]

    def load_best(self, log=None):
        try:
            with requests.get(f"{self.host}/models/{self.resolve_model()}", headers=self.headers(), timeout=(5, 15)) as r:
                self.check(r)
        except requests.RequestException:
            raise RuntimeError("Cannot reach Gemini. Check the internet connection, or choose Local Ollama.") from None
        return self.resolve_model()

    @staticmethod
    def schema(value):
        """Gemini's function schema is an OpenAPI subset; drop the keys it rejects."""
        if isinstance(value, dict):
            return {k: GeminiClient.schema(v) for k, v in value.items() if k not in ("additionalProperties", "strict", "$schema")}
        if isinstance(value, list):
            return [GeminiClient.schema(v) for v in value]
        return value

    @staticmethod
    def contents(messages):
        system, items = [], []
        def add(role, parts):
            if items and items[-1]["role"] == role and role == "user" and all("functionResponse" in p for p in items[-1]["parts"] + parts):
                items[-1]["parts"].extend(parts)      # results of parallel calls travel together
            else:
                items.append({"role": role, "parts": parts})
        for message in messages:
            role, text = message["role"], message.get("content", "") or ""
            if role == "system":
                system.append(text)
            elif message.get("response_output"):
                # The model's own parts, with thought signatures, exactly as received.
                add("model", list(message["response_output"]))
            elif role == "tool":
                add("user", [{"functionResponse": {"name": message.get("tool_name", "unknown"), "response": {"result": text}}}])
            else:
                parts = [{"text": text}] if text else []
                parts += [{"inlineData": {"mimeType": "image/png", "data": img}} for img in message.get("images", [])]
                if parts:
                    add("model" if role == "assistant" else "user", parts)
        return "\n".join(system), items

    def chat_stream(self, messages, on_token, cancel, model_override=None, tools=None, tool_calls=None):
        if cancel.is_set():
            return ""
        system, contents = self.contents(messages)
        payload = {"contents": contents, "generationConfig": {"maxOutputTokens": 4096,
                   "temperature": self.cfg.get("brain", "temperature", 0.6)}}
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        if tools:
            payload["tools"] = [{"functionDeclarations": [self.schema(t["function"]) for t in tools]}]
        # Before any tool has run in this turn, a failure can be handed to the local model.
        starting = not any(m["role"] == "tool" for m in messages)
        full, parts, finished = [], [], False
        try:
            with requests.post(f"{self.host}/models/{model_override or self.resolve_model()}:streamGenerateContent",
                               params={"alt": "sse"}, headers=self.headers(), json=payload,
                               stream=True, timeout=(10, 90)) as response:
                self.check(response, starting)
                for line in response.iter_lines():
                    if cancel.is_set():
                        return "".join(full)
                    if not line.startswith(b"data: "):
                        continue
                    event = json.loads(line[6:])
                    if event.get("error"):
                        raise RuntimeError("Gemini could not complete this response. Check account limits or shorten the request.")
                    if (event.get("promptFeedback") or {}).get("blockReason"):
                        raise RuntimeError("Gemini declined this request (" + str(event["promptFeedback"]["blockReason"]).lower() + ").")
                    for candidate in event.get("candidates", [])[:1]:
                        for part in (candidate.get("content") or {}).get("parts", []):
                            parts.append(part)
                            if part.get("text") and not part.get("thought"):
                                full.append(part["text"])
                                on_token(part["text"])
                        if candidate.get("finishReason"):
                            finished = True
        except requests.RequestException:
            error = "Cannot reach Gemini. Check the internet connection."
            if starting and not full:
                raise CloudUnavailable(error) from None
            raise RuntimeError(error + " No automatic retry was made; check any app actions before retrying.") from None
        if not finished and not parts:
            raise RuntimeError("Gemini returned an empty answer. Try again or rephrase the request.")
        if tool_calls is not None:
            calls = [p for p in parts if p.get("functionCall")]
            for index, part in enumerate(calls):
                call = part["functionCall"]
                tool_calls.append({"id": call.get("id") or f"gemini-{index}", "response_output": parts,
                                   "function": {"name": call.get("name", "unknown"), "arguments": call.get("args") or {}}})
        return "".join(full)


def client_for(provider, config):
    """The cloud client for a provider name, or None for the local brain."""
    return {"openai": OpenAIClient, "gemini": GeminiClient}.get(provider, lambda _: None)(config)

"""Local inference adapters.

Two real routes to VisionPsy2 are implemented. The llama.cpp route talks
to a model server on this same machine. The Transformers route loads the
weights in process. When neither runtime is present the adapter refuses
plainly. No route ever invents an answer.
"""
from __future__ import annotations

import base64
import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import urlparse

from .imageguard import PreparedImage
from .prompt import MODEL_ID


class ModelUnavailable(RuntimeError):
    """The local model runtime is not reachable or not installed."""


@dataclass(frozen=True)
class ModelReply:
    text: str
    model_id: str
    runtime: str
    latency_ms: int


class Adapter(Protocol):
    name: str

    def describe(self) -> dict: ...
    def answer(self, image: PreparedImage, prompt: str) -> ModelReply: ...


class UnavailableAdapter:
    """Honest refusal used until a local runtime is installed."""

    name = "unavailable"

    def describe(self) -> dict:
        return {"runtime": self.name, "model_id": MODEL_ID, "ready": False,
                "reason": "No local VisionPsy2 runtime is installed yet."}

    def answer(self, image: PreparedImage, prompt: str) -> ModelReply:
        raise ModelUnavailable(
            "No local VisionPsy2 runtime is installed yet, so PsyLens will "
            "not invent an answer. Install llama.cpp with the GGUF build or "
            "Transformers with the model weights, then run again."
        )


class LlamaCppAdapter:
    """OpenAI compatible chat endpoint served by llama.cpp on this machine.

    Only loopback hosts are accepted, so an image can never be sent to a
    remote server through this route by accident or by configuration.
    """

    name = "llama.cpp"

    def __init__(self, base_url: str = "http://127.0.0.1:8080", timeout: float = 180.0):
        parsed = urlparse(base_url)
        if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("The llama.cpp endpoint must be plain http on this machine.")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def describe(self) -> dict:
        return {"runtime": self.name, "model_id": MODEL_ID,
                "endpoint": self.base_url, "ready": self._healthy()}

    def _healthy(self) -> bool:
        try:
            request = urllib.request.Request(self.base_url + "/health")
            with urllib.request.urlopen(request, timeout=3) as response:
                return response.status == 200
        except (urllib.error.URLError, OSError):
            return False

    def answer(self, image: PreparedImage, prompt: str) -> ModelReply:
        import time

        encoded = base64.b64encode(image.png_bytes).decode("ascii")
        payload = {
            "model": MODEL_ID,
            "temperature": 0,
            "max_tokens": 384,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/png;base64,{encoded}"}},
                    {"type": "text", "text": prompt},
                ],
            }],
        }
        request = urllib.request.Request(
            self.base_url + "/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        started = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, OSError, json.JSONDecodeError) as exc:
            raise ModelUnavailable(
                f"The local llama.cpp server at {self.base_url} did not answer: {exc}"
            ) from exc
        try:
            text = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ModelUnavailable("The local server reply had no answer text.") from exc
        if not isinstance(text, str) or not text.strip():
            raise ModelUnavailable("The local server returned empty answer text.")
        latency = int((time.monotonic() - started) * 1000)
        return ModelReply(text=text, model_id=MODEL_ID, runtime=self.name, latency_ms=latency)


class TransformersAdapter:
    """In process route using the official Transformers example shape.

    Imports stay lazy so the harness runs on machines without torch. The
    image goes before the text and thinking stays off, exactly as the
    model card instructs.
    """

    name = "transformers"

    def __init__(self, model_id: str = MODEL_ID, max_new_tokens: int = 384):
        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        self._model = None
        self._processor = None

    def describe(self) -> dict:
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
            ready, reason = True, "torch and transformers import cleanly"
        except ImportError as exc:
            ready, reason = False, f"missing runtime package: {exc.name}"
        return {"runtime": self.name, "model_id": self.model_id,
                "ready": ready, "reason": reason}

    def _load(self):
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor
        except ImportError as exc:
            raise ModelUnavailable(
                "Transformers route needs Python 3.10 or newer, "
                "transformers 5.9 or newer, torch 2.4 or newer and torchvision. "
                f"Missing package: {exc.name}."
            ) from exc
        self._processor = AutoProcessor.from_pretrained(self.model_id)
        self._model = AutoModelForImageTextToText.from_pretrained(
            self.model_id, dtype=torch.bfloat16, device_map="auto")

    def answer(self, image: PreparedImage, prompt: str) -> ModelReply:
        import io
        import time

        from PIL import Image

        self._load()
        picture = Image.open(io.BytesIO(image.png_bytes)).convert("RGB")
        messages = [{"role": "user", "content": [
            {"type": "image", "image": picture},
            {"type": "text", "text": prompt},
        ]}]
        inputs = self._processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt", enable_thinking=False,
        ).to(self._model.device)
        started = time.monotonic()
        output = self._model.generate(
            **inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        text = self._processor.decode(
            output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        latency = int((time.monotonic() - started) * 1000)
        return ModelReply(text=text, model_id=self.model_id,
                          runtime=self.name, latency_ms=latency)


def choose_adapter(kind: str, base_url: str = "http://127.0.0.1:8080") -> Adapter:
    if kind == "llamacpp":
        return LlamaCppAdapter(base_url)
    if kind == "transformers":
        return TransformersAdapter()
    if kind == "none":
        return UnavailableAdapter()
    raise ValueError(f"Unknown adapter kind: {kind}")

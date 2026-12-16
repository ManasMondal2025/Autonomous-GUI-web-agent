"""Text-model backends that satisfy the agent's ``generate(image, prompt)`` API.

The image argument is intentionally ignored.  Keeping the same interface lets
one text model power task compilation, planning, and intent checks without
forcing those components to know which backend is in use.
"""

from __future__ import annotations

import json
import logging
import os
import urllib.request
from typing import Any, Dict, List, Optional

from PIL import Image

from .base_vlm import BaseVLM

logger = logging.getLogger(__name__)


class OllamaTextModel(BaseVLM):
    def __init__(self, model: str, url: Optional[str] = None,
                 timeout_s: float = 300.0,
                 options: Optional[Dict[str, Any]] = None, **kwargs):
        super().__init__(name="ollama-text", **kwargs)
        self.model = model
        self.url = (url or os.getenv("OLLAMA_URL",
                                     "http://localhost:11434")).rstrip("/")
        self.timeout_s = float(timeout_s)
        self.options = {"temperature": 0.0, **dict(options or {})}

    def generate(self, image: Image.Image, prompt: str,
                 history: Optional[List[Dict[str, Any]]] = None) -> str:
        messages = []
        for turn in history or []:
            messages.append({"role": turn.get("role", "user"),
                             "content": str(turn.get("content", ""))})
        messages.append({"role": "user", "content": prompt})
        payload = json.dumps({"model": self.model, "messages": messages,
                              "stream": False,
                              "options": self.options}).encode()
        req = urllib.request.Request(
            f"{self.url}/api/chat", data=payload,
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout_s) as response:
            data = json.loads(response.read().decode())
        return str(data["message"]["content"])


class TransformersTextModel(BaseVLM):
    """Lazy Hugging Face causal-LM wrapper for GPT-OSS/Qwen text models."""

    def __init__(self, model_path: str, device: str = "cuda",
                 dtype: str = "auto", max_new_tokens: int = 1024, **kwargs):
        super().__init__(name="transformers-text", **kwargs)
        self.model_path = model_path
        self.device = device
        self.dtype = dtype
        self.max_new_tokens = int(max_new_tokens)
        self._model = None
        self._tokenizer = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def unload(self) -> None:
        """Unload model and tokenizer weights from memory and free caches."""
        import gc
        if self._model is not None:
            try:
                self._model.to("cpu")
            except Exception:
                pass
            del self._model
            self._model = None
        if self._tokenizer is not None:
            del self._tokenizer
            self._tokenizer = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()
        except Exception:
            pass
        logger.info("TransformersTextModel unloaded from memory")

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype_name = self.dtype
        if dtype_name in (None, "auto"):
            dtype_name = ("bfloat16" if self.device.startswith("cuda")
                          else "float16" if self.device == "mps"
                          else "float32")
        torch_dtype = {"bfloat16": torch.bfloat16,
                       "float16": torch.float16,
                       "float32": torch.float32}[dtype_name]
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_path, trust_remote_code=True, local_files_only=True)
        kwargs = {"torch_dtype": torch_dtype, "trust_remote_code": True,
                  "local_files_only": True}
        if self.device.startswith("cuda"):
            kwargs["device_map"] = "auto" if self.device == "cuda" else self.device
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_path, **kwargs)
        if not self.device.startswith("cuda") and self.device != "cpu":
            self._model.to(self.device)
        self._model.eval()

    def generate(self, image: Image.Image, prompt: str,
                 history: Optional[List[Dict[str, Any]]] = None,
                 thinking: bool = False, **kwargs) -> str:
        self._load()
        import torch
        messages = list(history or []) + [{"role": "user", "content": prompt}]
        if hasattr(self._tokenizer, "apply_chat_template"):
            try:
                text = self._tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True,
                    enable_thinking=thinking)
            except TypeError:
                text = self._tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True)
        else:
            text = "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}"
                              for m in messages) + "\nassistant:"
        inputs = self._tokenizer(text, return_tensors="pt")
        target = next(self._model.parameters()).device
        inputs = {k: v.to(target) for k, v in inputs.items()}
        max_tokens = int(kwargs.get("max_new_tokens", self.max_new_tokens))
        with torch.no_grad():
            output = self._model.generate(
                **inputs, max_new_tokens=max_tokens,
                do_sample=False, pad_token_id=self._tokenizer.eos_token_id)
        new_tokens = output[0, inputs["input_ids"].shape[1]:]
        return self._tokenizer.decode(new_tokens, skip_special_tokens=True)


class PromptOnlyAdapter:
    """Expose a BaseVLM as ``generate(prompt)`` for HybridGate."""

    def __init__(self, model: BaseVLM):
        self.model = model
        self.calls = 0

    def generate(self, prompt: str) -> str:
        self.calls += 1
        return self.model.generate(Image.new("RGB", (32, 32), "white"), prompt)

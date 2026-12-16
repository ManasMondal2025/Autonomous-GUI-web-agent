"""Liquid AI LFM3-VL (Vision-Language Model) backend.

Provides integration for LiquidAI/LFM3-VL-2B supporting dynamic per-request
thinking mode (enable_thinking=True for planning, False for visual grounding).
"""

from __future__ import annotations

import gc
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional
from PIL import Image

from .base_vlm import BaseVLM

logger = logging.getLogger(__name__)

DEFAULT_LFM3_VL_MODEL = "LiquidAI/LFM3-VL-2B"


class LFM3VL(BaseVLM):
    """Liquid AI LFM3-VL inference wrapper supporting per-request thinking mode.

    The chat template in LFM3-VL-2B accepts ``enable_thinking=True/False``:
      - enable_thinking=True: Assistant block opened with ``<think>``, allowing CoT.
      - enable_thinking=False: Assistant block opened with ``<think></think>``,
        forcing immediate direct structured output.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        device: str = "cuda",
        dtype: str = "auto",
        max_new_tokens: int = 2048,
        max_image_side: int = 1280,
        default_thinking: bool = False,
        **kwargs,
    ):
        super().__init__(name="lfm3-vl", **kwargs)
        self.model_path = model_path or DEFAULT_LFM3_VL_MODEL
        self.device = device
        self.dtype = dtype
        self.max_new_tokens = max_new_tokens
        self.max_image_side = max_image_side
        self.default_thinking = bool(default_thinking)

        self._model = None
        self._processor = None
        self._loaded = False
        self.load_count = 0

        self.last_original_size: Optional[tuple] = None
        self.last_input_size: Optional[tuple] = None
        self.last_inference_time_s: float = 0.0
        self.last_token_count: Optional[int] = None

        logger.info(
            f"LFM3VL configured (path={self.model_path}, device={self.device}, "
            f"default_thinking={self.default_thinking})"
        )

    @property
    def is_loaded(self) -> bool:
        return self._loaded and self._model is not None

    def _resolve_device_and_dtype(self):
        import torch

        req_device = self.device
        if req_device == "mps":
            try:
                torch.ones(1).to("mps")
            except RuntimeError as exc:
                logger.warning("MPS probe failed (%s); falling back to CPU", exc)
                req_device = "cpu"
        elif req_device.startswith("cuda") and not torch.cuda.is_available():
            logger.warning("CUDA requested but not available; falling back to CPU")
            req_device = "cpu"

        dtype_name = self.dtype
        if dtype_name in (None, "auto"):
            dtype_name = (
                "bfloat16" if req_device.startswith("cuda")
                else "float16" if req_device == "mps"
                else "float32"
            )
        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        torch_dtype = dtype_map.get(dtype_name, torch.float32)
        return req_device, torch_dtype

    def _load(self) -> None:
        """Lazy-load the model and processor."""
        if self._loaded and self._model is not None:
            return

        try:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor
        except ImportError as exc:
            raise ImportError(
                "LFM3VL requires `transformers` and `torch`. "
                "Install with: pip install transformers torch accelerate"
            ) from exc

        device, torch_dtype = self._resolve_device_and_dtype()
        self.device = device

        logger.info(f"Loading LFM3-VL from {self.model_path} on {device} ({torch_dtype})...")
        try:
            self._processor = AutoProcessor.from_pretrained(
                self.model_path,
                trust_remote_code=True,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load LFM3-VL processor from {self.model_path}: {exc}"
            ) from exc

        try:
            if device.startswith("cuda"):
                self._model = AutoModelForImageTextToText.from_pretrained(
                    self.model_path,
                    dtype=torch_dtype,
                    device_map=device,
                    trust_remote_code=True,
                )
            else:
                self._model = AutoModelForImageTextToText.from_pretrained(
                    self.model_path,
                    dtype=torch_dtype,
                    device_map=None,
                    trust_remote_code=True,
                )
                if device == "mps":
                    try:
                        self._model.to("mps")
                    except RuntimeError as exc:
                        logger.warning(
                            "MPS allocation failed during model move (%s); using CPU", exc
                        )
                        self.device = "cpu"
                        self._model.to("cpu")
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load LFM3-VL model from {self.model_path}: {exc}"
            ) from exc

        self._model.eval()
        self._loaded = True
        self.load_count += 1
        logger.info(f"LFM3-VL loaded successfully (load_count={self.load_count})")

    def unload(self) -> None:
        """Unload model weights from memory and free device caches."""
        if self._model is not None:
            try:
                self._model.to("cpu")
            except Exception:
                pass
            del self._model
            self._model = None
        if self._processor is not None:
            del self._processor
            self._processor = None
        self._loaded = False
        gc.collect()

        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()
        except Exception:
            pass
        logger.info("LFM3-VL model unloaded from memory")

    def generate(
        self,
        image: Optional[Image.Image],
        prompt: str,
        history: Optional[List[Dict[str, Any]]] = None,
        thinking: Optional[bool] = None,
        max_new_tokens: Optional[int] = None,
        **kwargs,
    ) -> str:
        """Generate response with controllable per-request thinking mode."""
        import time
        import torch

        self._load()

        enable_thinking = self.default_thinking if thinking is None else bool(thinking)
        tokens_limit = int(max_new_tokens or self.max_new_tokens)

        # Downscale large screenshot while preserving aspect ratio if needed
        fed_image = image
        if image is not None:
            self.last_original_size = image.size
            w, h = image.size
            if max(w, h) > self.max_image_side:
                scale = self.max_image_side / max(w, h)
                nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
                fed_image = image.resize((nw, nh), Image.Resampling.LANCZOS)
            self.last_input_size = fed_image.size
        else:
            self.last_original_size = None
            self.last_input_size = None

        # Build multimodal or text-only user message
        content: List[Dict[str, Any]] = []
        if fed_image is not None:
            content.append({"type": "image", "image": fed_image})
        content.append({"type": "text", "text": prompt})

        messages = []
        if history:
            for turn in history:
                role = turn.get("role", "user")
                c = turn.get("content", "")
                if isinstance(c, str):
                    messages.append({"role": role, "content": [{"type": "text", "text": c}]})
                elif isinstance(c, list):
                    messages.append({"role": role, "content": c})
        messages.append({"role": "user", "content": content})

        start_t = time.time()
        try:
            inputs = self._processor.apply_chat_template(
                messages,
                enable_thinking=enable_thinking,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            )
            # Move inputs to target model device
            target_device = self._model.device if hasattr(self._model, "device") else self.device
            inputs = {k: v.to(target_device) if hasattr(v, "to") else v for k, v in inputs.items()}

            gen_kwargs = {
                "do_sample": False,
                "max_new_tokens": tokens_limit,
                "pad_token_id": getattr(self._processor.tokenizer, "pad_token_id", None)
                or getattr(self._model.config, "pad_token_id", None)
                or 124893,
            }
            gen_kwargs.update(kwargs)

            with torch.inference_mode():
                outputs = self._model.generate(**inputs, **gen_kwargs)

            in_len = inputs["input_ids"].shape[1]
            generated_tokens = outputs[:, in_len:]
            self.last_token_count = int(generated_tokens.shape[1])
            text = self._processor.batch_decode(
                generated_tokens,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0]
        finally:
            self.last_inference_time_s = time.time() - start_t

        return text


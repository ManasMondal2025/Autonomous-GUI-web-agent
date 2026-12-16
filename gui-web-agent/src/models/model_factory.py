"""VLM factory: returns a VLM instance by name.

Adding a new backend = adding a new branch here, plus an import. No agent
code needs to change.
"""

import logging
from pathlib import Path
from typing import Optional, Dict, Any

from .base_vlm import BaseVLM, MockVLM

logger = logging.getLogger(__name__)


def _ollama_tag(model_path: Optional[str], default: str) -> str:
    """Accept either an Ollama tag or the path to its manifest."""
    raw = str(model_path or default)
    marker = "/manifests/registry.ollama.ai/library/"
    if marker in raw:
        tail = raw.split(marker, 1)[1].strip("/").split("/")
        if len(tail) >= 2:
            return f"{tail[0]}:{tail[1]}"
    return raw


def get_vlm(
    name: str = "mock",
    model_path: Optional[str] = None,
    device: str = "cuda",
    **kwargs,
) -> BaseVLM:
    """Factory for VLM instances.

    Supported names: "mock", "qwen2.5-vl", "gui-actor" (require
    transformers + torch) and "ollama" (local Ollama vision model).
    """
    name = name.lower()

    if name == "mock":
        return MockVLM(**kwargs)

    if name in ("qwen2.5-vl-3b", "qwen2.5vl:3b", "qwen-3b", "qwen3b"):
        backend = kwargs.pop("backend", None)
        if backend == "transformers" or (model_path and Path(model_path).expanduser().is_dir()):
            from .qwen_vlm import QwenVL
            return QwenVL(
                model_path=model_path or "Qwen/Qwen2.5-VL-3B-Instruct",
                device=device,
                **kwargs,
            )
        # Default to local Ollama qwen2.5vl:3b (instant, verified, hardware-accelerated on Mac)
        from .ollama_vlm import OllamaVLM
        return OllamaVLM(
            model=_ollama_tag(model_path, "qwen2.5vl:3b"),
            **kwargs,
        )

    if name in ("qwen2.5-vl", "qwen-vl", "qwen"):
        # A real local Transformers snapshot wins over the historical
        # ``3b`` Ollama-tag heuristic. Snapshot paths commonly contain
        # ``3B`` in their directory name, so checking the filesystem first is
        # required for the CLI's explicit local-model option.
        if model_path and Path(model_path).expanduser().is_dir():
            from .qwen_vlm import QwenVL
            return QwenVL(model_path=model_path, device=device, **kwargs)
        if model_path and ("3b" in str(model_path).lower() or model_path == "qwen2.5vl:3b"):
            from .ollama_vlm import OllamaVLM
            return OllamaVLM(model="qwen2.5vl:3b", **kwargs)
        from .qwen_vlm import QwenVL
        return QwenVL(
            model_path=model_path,
            device=device,
            **kwargs,
        )

    if name in ("gui-actor", "guiactor", "gui_actor"):
        from .gui_actor_vlm import GUIActorVLM
        return GUIActorVLM(
            model_path=model_path,
            device=device,
            **kwargs,
        )

    if name in ("ollama", "ollama-vlm"):
        from .ollama_vlm import OllamaVLM
        return OllamaVLM(
            model=_ollama_tag(model_path or kwargs.pop("model", None),
                              "qwen2.5vl:3b"),
            **kwargs,
        )

    if name in ("ollama-text", "ollama-llm"):
        from .text_llm import OllamaTextModel
        return OllamaTextModel(
            model=_ollama_tag(model_path or kwargs.pop("model", None),
                              "qwen2.5:7b"), **kwargs)

    if name in ("transformers-text", "hf-text", "gpt-oss"):
        if not model_path:
            raise ValueError(f"{name} requires --*-model-path")
        from .text_llm import TransformersTextModel
        return TransformersTextModel(
            model_path=model_path, device=device, **kwargs)

    if name in ("lfm3-vl", "lfm3_vl", "lfm3-vl-2b", "liquid-vl", "lfm3vl"):
        from .lfm3_vl import LFM3VL
        return LFM3VL(
            model_path=model_path,
            device=device,
            **kwargs,
        )

    if name in ("d1", "d1-2b", "liquid-d1", "d1_decision"):
        from .d1_decision import D1DecisionModel
        return D1DecisionModel(
            model_path=model_path,
            device=device,
            **kwargs,
        )

    if name in ("lfm3-text", "lfm3-1.7b", "liquid-text"):
        from .text_llm import TransformersTextModel
        return TransformersTextModel(
            model_path=model_path or "/Users/manasmondal/Desktop/gui-new/pretrained/LFM3-1.7B",
            device=device,
            **kwargs,
        )

    raise ValueError(
        f"Unknown VLM name: {name}. Supported: 'mock', 'qwen2.5-vl', "
        f"'qwen2.5-vl-3b', 'gui-actor', 'ollama', 'ollama-text', "
        f"'transformers-text', 'lfm3-vl', 'd1-2b', 'lfm3-text'. For other backends, add a new branch in "
        f"model_factory.py."
    )

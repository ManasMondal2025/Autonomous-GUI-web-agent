"""Centralized, Memory-Aware ModelManager for Liquid AI and baseline models.

Designed for memory-constrained environments (e.g. 16GB unified memory Apple Silicon M4):
  - Lazy loading: load a model only when needed.
  - Model reuse: keep active models cached across consecutive calls.
  - Configurable residency policies:
      * 'resident': keep models loaded within a memory budget.
      * 'lazy': strictly unload previous models before loading the next one.
  - Explicit unloading: frees PyTorch MPS/CUDA caches and runs garbage collection.
  - Detailed telemetry: captures process RSS, system memory, swap, and MPS allocation.
"""

from __future__ import annotations

import gc
import logging
import os
import sys
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import psutil

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = REPO_ROOT.parent

DEFAULT_CHECKPOINTS = {
    "intent": str((WORKSPACE_ROOT / "pretrained" / "LFM3-1.7B").resolve()),
    "grounder": "qwen2.5vl:3b",
    "stv": str((WORKSPACE_ROOT / "pretrained" / "d1-2B").resolve()),
    "micro_planner": "qwen2.5vl:3b",
}


class ResidencyPolicy(str, Enum):
    RESIDENT = "resident"
    LAZY = "lazy"


@dataclass
class MemorySnapshot:
    timestamp: float
    process_rss_mb: float
    system_used_mb: float
    system_total_mb: float
    system_percent: float
    swap_used_mb: float
    mps_allocated_mb: float
    mps_driver_mb: float
    loaded_models: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "process_rss_mb": round(self.process_rss_mb, 2),
            "system_used_mb": round(self.system_used_mb, 2),
            "system_total_mb": round(self.system_total_mb, 2),
            "system_percent": round(self.system_percent, 2),
            "swap_used_mb": round(self.swap_used_mb, 2),
            "mps_allocated_mb": round(self.mps_allocated_mb, 2),
            "mps_driver_mb": round(self.mps_driver_mb, 2),
            "loaded_models": list(self.loaded_models),
        }


class ModelManager:
    """Centralized lifecycle and memory manager for agent models."""

    def __init__(
        self,
        residency_policy: str = "resident",
        memory_budget_mb: float = 12000.0,
        device: str = "mps",
        unload_after_use: bool = False,
        custom_paths: Optional[Dict[str, str]] = None,
    ):
        self.policy = (
            ResidencyPolicy.LAZY
            if str(residency_policy).lower() in ("lazy", "three_model_lazy")
            else ResidencyPolicy.RESIDENT
        )
        self.memory_budget_mb = float(memory_budget_mb)
        self.device = device
        self.unload_after_use = bool(unload_after_use)
        self.model_paths = dict(DEFAULT_CHECKPOINTS)
        if custom_paths:
            self.model_paths.update(custom_paths)

        self._models: Dict[str, Any] = {}
        self._load_latencies: Dict[str, float] = {}
        self._load_counts: Dict[str, int] = {}
        self._reload_counts: Dict[str, int] = {}
        self._last_used: Dict[str, float] = {}
        self._peak_rss_mb: float = 0.0
        self._peak_mps_mb: float = 0.0
        self._baseline_memory: MemorySnapshot = self.get_memory_snapshot()

        logger.info(
            f"ModelManager initialized: policy={self.policy.value}, "
            f"budget={self.memory_budget_mb:.0f}MB, device={self.device}, "
            f"unload_after_use={self.unload_after_use}"
        )

    def get_memory_snapshot(self) -> MemorySnapshot:
        """Capture comprehensive process, system, swap, and MPS memory."""
        proc = psutil.Process()
        rss_mb = proc.memory_info().rss / (1024 * 1024)
        vmem = psutil.virtual_memory()
        swap = psutil.swap_memory()

        mps_alloc_mb = 0.0
        mps_driver_mb = 0.0
        try:
            import torch
            if hasattr(torch, "mps") and torch.backends.mps.is_available():
                mps_alloc_mb = torch.mps.current_allocated_memory() / (1024 * 1024)
                if hasattr(torch.mps, "driver_allocated_memory"):
                    mps_driver_mb = torch.mps.driver_allocated_memory() / (1024 * 1024)
        except Exception:
            pass

        self._peak_rss_mb = max(self._peak_rss_mb, rss_mb)
        self._peak_mps_mb = max(self._peak_mps_mb, mps_alloc_mb)

        return MemorySnapshot(
            timestamp=time.time(),
            process_rss_mb=rss_mb,
            system_used_mb=vmem.used / (1024 * 1024),
            system_total_mb=vmem.total / (1024 * 1024),
            system_percent=vmem.percent,
            swap_used_mb=swap.used / (1024 * 1024),
            mps_allocated_mb=mps_alloc_mb,
            mps_driver_mb=mps_driver_mb,
            loaded_models=self.get_loaded_models(),
        )

    def get_loaded_models(self) -> List[str]:
        """Return roles that currently have models loaded in memory."""
        loaded = []
        for role, model in self._models.items():
            if model is not None and getattr(model, "is_loaded", True):
                loaded.append(role)
        return loaded

    def _unload_internal(self, role: str) -> None:
        """Internal worker to cleanly release model weights and free device caches."""
        model = self._models.get(role)
        if model is None:
            return

        logger.info(f"[ModelManager] Unloading role '{role}'...")
        if hasattr(model, "unload"):
            try:
                model.unload()
            except Exception as exc:
                logger.warning(f"Error during {role} unload: {exc}")

        del self._models[role]
        gc.collect()

        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()
        except Exception:
            pass

        logger.info(f"[ModelManager] Role '{role}' successfully unloaded.")

    def unload_model(self, model_role: str) -> None:
        """Explicitly unload a specific model by role."""
        role = model_role.lower().strip()
        if role in self._models:
            self._unload_internal(role)

    def unload_all(self) -> None:
        """Unload all active models."""
        roles = list(self._models.keys())
        for r in roles:
            self._unload_internal(r)
        self.get_memory_snapshot()

    def _check_memory_pressure(self) -> bool:
        """Check if memory usage exceeds configured budget."""
        snap = self.get_memory_snapshot()
        if snap.process_rss_mb > self.memory_budget_mb:
            return True
        if snap.system_percent > 90.0:
            return True
        return False

    def get_model(self, model_role: str) -> Any:
        """Obtain a model for the specified role, handling lazy loading and residency."""
        role = model_role.lower().strip()

        # 1. If already resident and loaded, reuse it
        if role in self._models:
            model = self._models[role]
            if getattr(model, "is_loaded", True):
                self._last_used[role] = time.time()
                return model

        # 2. Enforce strict lazy policy: unload other resident models before loading a new one
        if self.policy == ResidencyPolicy.LAZY:
            current_loaded = self.get_loaded_models()
            for loaded_role in current_loaded:
                if loaded_role != role:
                    logger.info(
                        f"[ModelManager Lazy Policy] Evicting '{loaded_role}' "
                        f"to load '{role}'"
                    )
                    self._unload_internal(loaded_role)

        # 3. Check memory pressure in resident mode
        elif self._check_memory_pressure():
            # Evict least recently used model
            loaded = [r for r in self.get_loaded_models() if r != role]
            if loaded:
                lru_role = min(loaded, key=lambda r: self._last_used.get(r, 0.0))
                logger.warning(
                    f"[ModelManager Memory Pressure] Evicting LRU model '{lru_role}' "
                    f"to make headroom for '{role}'"
                )
                self._unload_internal(lru_role)

        # 4. Instantiate and load model
        model_path = self.model_paths.get(role)
        from models.model_factory import get_vlm

        logger.info(f"[ModelManager] Loading model for role '{role}' from '{model_path}'...")
        t0 = time.time()
        snap_before = self.get_memory_snapshot()

        try:
            if role in ("intent", "task_compiler", "language"):
                # LFM3-1.7B text model
                model = get_vlm(
                    "transformers-text",
                    model_path=model_path or DEFAULT_CHECKPOINTS["intent"],
                    device=self.device,
                    dtype="float16" if self.device == "mps" else "auto",
                    max_new_tokens=1024,
                )
            elif role in ("grounder", "micro_planner", "vlm"):
                target_path = model_path or DEFAULT_CHECKPOINTS["grounder"]
                vlm_kind = "qwen2.5-vl-3b" if "qwen" in str(target_path).lower() else "lfm3-vl"
                model = get_vlm(
                    vlm_kind,
                    model_path=target_path,
                    device=self.device,
                    dtype="float16" if self.device == "mps" else "auto",
                )
            elif role in ("stv", "decision", "d1"):
                # d1-2B Decision Model
                model = get_vlm(
                    "d1",
                    model_path=model_path or DEFAULT_CHECKPOINTS["stv"],
                    device=self.device,
                    dtype="bfloat16" if self.device == "mps" else "auto",
                )
            else:
                raise ValueError(f"Unknown model role: '{role}'")

            # Force weight load if lazy model
            if hasattr(model, "_load"):
                model._load()

            load_duration = time.time() - t0
            self._load_latencies[role] = load_duration
            self._load_counts[role] = self._load_counts.get(role, 0) + 1
            if self._load_counts[role] > 1:
                self._reload_counts[role] = self._reload_counts.get(role, 0) + 1

            self._models[role] = model
            self._last_used[role] = time.time()

            snap_after = self.get_memory_snapshot()
            delta_rss = snap_after.process_rss_mb - snap_before.process_rss_mb
            delta_mps = snap_after.mps_allocated_mb - snap_before.mps_allocated_mb

            logger.info(
                f"[ModelManager] '{role}' loaded in {load_duration:.2f}s | "
                f"RSS: +{delta_rss:.1f}MB (total: {snap_after.process_rss_mb:.1f}MB) | "
                f"MPS: +{delta_mps:.1f}MB (total: {snap_after.mps_allocated_mb:.1f}MB)"
            )
            return model

        except Exception as exc:
            logger.error(f"[ModelManager] Failed to load role '{role}': {exc}")
            # Try memory cleanup and re-raise
            self.unload_all()
            raise RuntimeError(f"ModelManager failed to load '{role}': {exc}") from exc

    def get_telemetry(self) -> Dict[str, Any]:
        """Return comprehensive memory and latency telemetry."""
        cur = self.get_memory_snapshot()
        return {
            "policy": self.policy.value,
            "device": self.device,
            "memory_budget_mb": self.memory_budget_mb,
            "baseline_rss_mb": round(self._baseline_memory.process_rss_mb, 2),
            "peak_rss_mb": round(self._peak_rss_mb, 2),
            "peak_mps_mb": round(self._peak_mps_mb, 2),
            "current_rss_mb": round(cur.process_rss_mb, 2),
            "current_mps_mb": round(cur.mps_allocated_mb, 2),
            "swap_used_mb": round(cur.swap_used_mb, 2),
            "swap_delta_mb": round(cur.swap_used_mb - self._baseline_memory.swap_used_mb, 2),
            "load_latencies_s": {k: round(v, 3) for k, v in self._load_latencies.items()},
            "load_counts": dict(self._load_counts),
            "reload_counts": dict(self._reload_counts),
            "loaded_models": self.get_loaded_models(),
        }


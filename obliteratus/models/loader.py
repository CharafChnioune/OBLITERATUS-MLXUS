"""Load models via mlx-lm / mlx-vlm and wrap them for ablation."""

from __future__ import annotations

import copy
import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn
import mlx.utils
import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Architecture → internal layer path mapping
# ---------------------------------------------------------------------------
# mlx-lm models have consistent internal structure per model_type.
# This maps model_type to the attribute path for the transformer layers list,
# the final norm, the lm_head, and the embedding layer.

_MODEL_PATHS = {
    # Standard: model.model.layers / model.model.norm / model.lm_head
    "_default": {
        "embed": "model.embed_tokens",
        "layers": "model.layers",
        "norm": "model.norm",
        "lm_head": "lm_head",
    },
    # VLM models with language_model wrapper
    "qwen3_5_vl": {
        "embed": "language_model.model.embed_tokens",
        "layers": "language_model.model.layers",
        "norm": "language_model.model.norm",
        "lm_head": "language_model.lm_head",
    },
    "qwen2_vl": {
        "embed": "language_model.model.embed_tokens",
        "layers": "language_model.model.layers",
        "norm": "language_model.model.norm",
        "lm_head": "language_model.lm_head",
    },
    "llava": {
        "embed": "language_model.model.embed_tokens",
        "layers": "language_model.model.layers",
        "norm": "language_model.model.norm",
        "lm_head": "language_model.lm_head",
    },
    "internvl": {
        "embed": "language_model.model.embed_tokens",
        "layers": "language_model.model.layers",
        "norm": "language_model.model.norm",
        "lm_head": "language_model.lm_head",
    },
    # GPT-2 style
    "gpt2": {
        "embed": "transformer.wte",
        "layers": "transformer.h",
        "norm": "transformer.ln_f",
        "lm_head": "lm_head",
    },
}


def _resolve_attr(obj: Any, dotted_path: str) -> Any:
    """Resolve a dotted attribute path like 'model.layers' on obj."""
    for attr in dotted_path.split("."):
        obj = getattr(obj, attr)
    return obj


def _try_resolve_attr(obj: Any, dotted_path: str) -> Any | None:
    """Like _resolve_attr but returns None on failure."""
    try:
        return _resolve_attr(obj, dotted_path)
    except AttributeError:
        return None


def _detect_model_paths(model: nn.Module, model_type: str) -> dict[str, str]:
    """Detect the internal attribute paths for a loaded mlx-lm model."""
    if model_type in _MODEL_PATHS:
        paths = _MODEL_PATHS[model_type]
        if _try_resolve_attr(model, paths["layers"]) is not None:
            return paths

    # Try default first
    default = _MODEL_PATHS["_default"]
    if _try_resolve_attr(model, default["layers"]) is not None:
        return default

    # Try VLM pattern
    for vtype in ("qwen3_5_vl", "qwen2_vl", "llava", "internvl"):
        paths = _MODEL_PATHS[vtype]
        if _try_resolve_attr(model, paths["layers"]) is not None:
            return paths

    # Fallback: search common patterns
    for embed, layers, norm, head in [
        ("model.embed_tokens", "model.layers", "model.norm", "lm_head"),
        ("model.embed_tokens", "model.layers", "model.norm", "model.lm_head"),
        ("language_model.model.embed_tokens", "language_model.model.layers",
         "language_model.model.norm", "language_model.lm_head"),
        ("transformer.wte", "transformer.h", "transformer.ln_f", "lm_head"),
    ]:
        if _try_resolve_attr(model, layers) is not None:
            return {"embed": embed, "layers": layers, "norm": norm, "lm_head": head}

    raise RuntimeError(
        f"Cannot detect layer structure for model_type={model_type!r}. "
        f"Add an entry to _MODEL_PATHS in loader.py."
    )


def _is_vlm_config(config_path: str | Path) -> bool:
    """Check if a model config indicates a VLM (vision-language model)."""
    config_file = Path(config_path) / "config.json" if Path(config_path).is_dir() else Path(config_path)
    if not config_file.exists():
        return False
    try:
        with open(config_file) as f:
            cfg = json.load(f)
        model_type = cfg.get("model_type", "")
        return (
            "vl" in model_type.lower()
            or "vision" in model_type.lower()
            or "llava" in model_type.lower()
            or cfg.get("vision_config") is not None
            or cfg.get("visual") is not None
        )
    except Exception:
        return False


def _build_causal_mask(seq_len: int, dtype: mx.Dtype = mx.float32) -> mx.array:
    """Build a causal attention mask [1, 1, seq_len, seq_len]."""
    mask = mx.full((seq_len, seq_len), -1e9, dtype=dtype)
    mask = mx.triu(mask, k=1)
    return mask


@dataclass
class ModelHandle:
    """Wrapper around an mlx-lm/mlx-vlm model + tokenizer with metadata for ablation."""

    model: nn.Module
    tokenizer: Any
    config: dict
    model_name: str
    task: str
    architecture: str = ""
    num_layers: int = 0
    num_heads: int = 0
    hidden_size: int = 0
    intermediate_size: int = 0
    is_vlm: bool = False
    processor: Any = None  # VLM processor (None for text-only models)
    _model_paths: dict = field(default_factory=dict, repr=False)
    _original_state: Optional[list] = field(default=None, repr=False)

    def __post_init__(self):
        cfg = self.config
        text_cfg = cfg.get("text_config", {}) if isinstance(cfg, dict) else {}
        if isinstance(cfg, dict):
            self.architecture = cfg.get("model_type", "")
            self.num_layers = cfg.get("num_hidden_layers", 0) or text_cfg.get("num_hidden_layers", 0)
            self.num_heads = cfg.get("num_attention_heads", 0) or text_cfg.get("num_attention_heads", 0)
            self.hidden_size = cfg.get("hidden_size", 0) or text_cfg.get("hidden_size", 0)
            self.intermediate_size = cfg.get("intermediate_size", 0) or text_cfg.get("intermediate_size", 0)
        else:
            self.architecture = getattr(cfg, "model_type", "")
            tcfg = getattr(cfg, "text_config", None)
            self.num_layers = getattr(cfg, "num_hidden_layers", 0) or (
                getattr(tcfg, "num_hidden_layers", 0) if tcfg else 0
            )
            self.num_heads = getattr(cfg, "num_attention_heads", 0) or (
                getattr(tcfg, "num_attention_heads", 0) if tcfg else 0
            )
            self.hidden_size = getattr(cfg, "hidden_size", 0) or (
                getattr(tcfg, "hidden_size", 0) if tcfg else 0
            )
            self.intermediate_size = getattr(cfg, "intermediate_size", 0) or (
                getattr(tcfg, "intermediate_size", 0) if tcfg else 0
            )

        if not self._model_paths:
            self._model_paths = _detect_model_paths(self.model, self.architecture)

    def get_layers(self) -> list:
        """Return the list of transformer layer modules."""
        return list(_resolve_attr(self.model, self._model_paths["layers"]))

    def get_embed(self) -> nn.Module:
        """Return the embedding module."""
        return _resolve_attr(self.model, self._model_paths["embed"])

    def get_norm(self) -> nn.Module:
        """Return the final normalization module."""
        return _resolve_attr(self.model, self._model_paths["norm"])

    def get_lm_head(self) -> nn.Module:
        """Return the LM head module."""
        return _resolve_attr(self.model, self._model_paths["lm_head"])

    def forward_with_hidden_states(
        self,
        input_ids: mx.array,
        cache: list | None = None,
        pixel_values: mx.array | None = None,
    ) -> tuple[mx.array, list[mx.array]]:
        """Custom forward pass that captures hidden states from every layer.

        Patches the inner text model's forward to capture layer outputs,
        ensuring compatibility with all architectures (including hybrid
        attention models like Qwen3.5 GatedDeltaNet).

        Args:
            input_ids: Token IDs, shape [batch, seq_len].
            cache: Optional KV cache list.
            pixel_values: Optional pixel values for VLM models.

        Returns:
            (logits, hidden_states) where hidden_states[i] is the output of layer i.
        """
        # Find the inner model that contains layers + embed + norm
        inner_model = _resolve_attr(self.model, ".".join(self._model_paths["layers"].split(".")[:-1]))

        # Save original __call__
        original_call = type(inner_model).__call__

        captured_hidden_states: list[mx.array] = []

        def instrumented_call(self_inner, inputs, cache=None, **kwargs):
            """Replicated inner model forward with hidden state capture."""
            input_embeddings = kwargs.get("input_embeddings", None)
            if input_embeddings is not None:
                h = input_embeddings
            else:
                h = self_inner.embed_tokens(inputs)

            if cache is None:
                cache = [None] * len(self_inner.layers)

            # Build masks using the model's own mask creation functions.
            # Import from the model's module to handle architecture-specific
            # mask types (Qwen3.5 uses separate FA and SSM masks).
            fa_mask = None
            ssm_mask = None
            model_module = type(self_inner).__module__
            try:
                import importlib
                mod = importlib.import_module(model_module)
                create_attn_mask = getattr(mod, "create_attention_mask", None)
                create_ssm = getattr(mod, "create_ssm_mask", None)
                if create_attn_mask:
                    fa_idx = getattr(self_inner, "fa_idx", 0)
                    fa_mask = create_attn_mask(h, cache[fa_idx] if fa_idx < len(cache) else None)
                if create_ssm:
                    ssm_idx = getattr(self_inner, "ssm_idx", 0)
                    ssm_mask = create_ssm(h, cache[ssm_idx] if ssm_idx < len(cache) else None)
            except Exception:
                pass

            # Fallback for standard models without custom mask creators
            if fa_mask is None:
                seq_len = h.shape[1] if len(h.shape) > 2 else h.shape[0]
                if seq_len > 1:
                    fa_mask = _build_causal_mask(seq_len, dtype=h.dtype)

            for layer, c in zip(self_inner.layers, cache):
                is_linear = getattr(layer, "is_linear", False)
                mask = ssm_mask if is_linear else fa_mask
                h = layer(h, mask=mask, cache=c)
                captured_hidden_states.append(h)

            return self_inner.norm(h)

        # Temporarily patch
        type(inner_model).__call__ = instrumented_call
        try:
            if cache is None and hasattr(self.model, "make_cache"):
                cache = self.model.make_cache()
            # For VLM models, pass pixel_values through to the model
            if pixel_values is not None and self.is_vlm:
                logits = self.model(input_ids, pixel_values=pixel_values, cache=cache)
            else:
                logits = self.model(input_ids, cache=cache)
            if isinstance(logits, tuple):
                logits = logits[0]
        finally:
            type(inner_model).__call__ = original_call

        return logits, captured_hidden_states

    def snapshot(self):
        """Save model parameters so we can restore after ablation."""
        self._original_state = copy.deepcopy(
            list(mlx.utils.tree_flatten(self.model.parameters()))
        )

    def restore(self):
        """Restore model to snapshot state."""
        if self._original_state is None:
            raise RuntimeError("No snapshot to restore — call .snapshot() first.")
        self.model.load_weights(self._original_state)

    def summary(self) -> dict:
        total_params = sum(v.size for _, v in mlx.utils.tree_flatten(self.model.parameters()))
        return {
            "model_name": self.model_name,
            "architecture": self.architecture,
            "task": self.task,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "is_vlm": self.is_vlm,
            "total_params": total_params,
        }


def _hf_token() -> str | None:
    """Return the HF_TOKEN from environment, or None."""
    return os.environ.get("HF_TOKEN") or None


def load_model(
    model_name: str,
    task: str = "causal_lm",
    dtype: str = "float16",
    quantize: int | None = None,
    skip_snapshot: bool | None = None,
    # Legacy kwargs accepted but ignored for API compat
    device: str = "auto",
    trust_remote_code: bool = False,
    quantization: str | None = None,
    **_kwargs,
) -> ModelHandle:
    """Load a model via mlx-lm (LLM) or mlx-vlm (VLM).

    Automatically detects whether the model is a VLM via its config.
    Supports all models in mlx-community (1000+).

    Args:
        model_name: Model identifier (e.g. "mlx-community/Qwen3.5-9B-bf16").
        task: "causal_lm" (only supported task on MLX).
        dtype: Weight dtype — "float16", "bfloat16", "float32".
        quantize: Quantization bits — None, 4, or 8.
        skip_snapshot: Controls initial parameter snapshot.
            None: auto-decide. True: skip. False: force.
        device: Ignored (MLX uses unified memory).
        trust_remote_code: Passed to mlx-lm for tokenizer loading.
        quantization: Legacy alias — "4bit"→4, "8bit"→8.
    """
    if task != "causal_lm":
        logger.warning(f"MLX backend only supports causal_lm; ignoring task={task!r}")
        task = "causal_lm"

    # Handle legacy quantization kwarg
    if quantize is None and quantization is not None:
        quantize = {"4bit": 4, "8bit": 8}.get(quantization)

    # Try to detect VLM from local cache or hub
    is_vlm = False
    try:
        from huggingface_hub import snapshot_download, hf_hub_download
        try:
            config_path = hf_hub_download(
                repo_id=model_name, filename="config.json",
                token=_hf_token(),
            )
            with open(config_path) as f:
                config_dict = json.load(f)
            model_type = config_dict.get("model_type", "")
            is_vlm = (
                "vl" in model_type.lower()
                or "vision" in model_type.lower()
                or "llava" in model_type.lower()
                or config_dict.get("vision_config") is not None
                or config_dict.get("visual") is not None
            )
        except Exception:
            config_dict = {}
    except ImportError:
        config_dict = {}

    logger.info(f"Loading {'VLM' if is_vlm else 'LLM'}: {model_name}")

    vlm_processor = None
    if is_vlm:
        try:
            from mlx_vlm import load as vlm_load
            model, processor = vlm_load(model_name)
            tokenizer = getattr(processor, "tokenizer", processor)
            vlm_processor = processor  # Keep full processor for VLM pipeline
        except Exception as e:
            # VLM load can fail for many reasons (missing torchvision, processor
            # issues, etc.). For abliteration we only need the language model,
            # so fall back to mlx-lm which handles the text-only path.
            logger.warning(f"mlx-vlm load failed ({e}), falling back to mlx-lm")
            is_vlm = False

    if not is_vlm:
        from mlx_lm import load as lm_load
        load_kwargs = {}
        if quantize is not None:
            # mlx-lm quantize on the fly is done post-load; here we just note it
            pass
        try:
            model, tokenizer = lm_load(model_name)
        except OSError as e:
            err_msg = str(e)
            if "gated" in err_msg.lower() or "access" in err_msg.lower():
                token = _hf_token()
                raise RuntimeError(
                    f"Access denied for model '{model_name}'.\n\n"
                    f"  1. Accept the license at https://huggingface.co/{model_name}\n"
                    f"  2. Set your HF_TOKEN: export HF_TOKEN=hf_...\n\n"
                    f"Token {'is' if token else 'is NOT'} currently set."
                ) from e
            raise

    # Extract config dict from model if we didn't get it from HF hub
    if not config_dict:
        if hasattr(model, "config"):
            cfg_obj = model.config
            if isinstance(cfg_obj, dict):
                config_dict = cfg_obj
            elif hasattr(cfg_obj, "to_dict"):
                config_dict = cfg_obj.to_dict()
            elif hasattr(cfg_obj, "__dict__"):
                config_dict = cfg_obj.__dict__
            else:
                config_dict = {"model_type": "unknown"}
        else:
            config_dict = {"model_type": "unknown"}

    # Apply quantization if requested
    if quantize is not None:
        from mlx_lm.utils import quantize as mlx_quantize
        logger.info(f"Quantizing model to {quantize}-bit")
        try:
            nn.quantize(model, bits=quantize)
        except Exception as e:
            logger.warning(f"Quantization failed: {e}")

    handle = ModelHandle(
        model=model,
        tokenizer=tokenizer,
        config=config_dict,
        model_name=model_name,
        task=task,
        is_vlm=is_vlm,
        processor=vlm_processor,
    )

    # Snapshot decision
    if skip_snapshot is True:
        pass
    elif skip_snapshot is False:
        handle.snapshot()
    else:
        # Auto: snapshot unless model is very large (>20B params)
        total = sum(v.size for _, v in mlx.utils.tree_flatten(model.parameters()))
        if total > 20_000_000_000:
            logger.warning(
                f"Auto-skipping parameter snapshot for large model "
                f"({total / 1e9:.1f}B params). Use skip_snapshot=False to force."
            )
        else:
            handle.snapshot()

    logger.info(f"Model loaded: {handle.summary()}")
    return handle


def generate_text(
    handle: ModelHandle,
    prompt: str,
    max_tokens: int = 100,
    temp: float = 0.0,
    **kwargs,
) -> str:
    """Generate text using mlx-lm's generate function."""
    from mlx_lm import generate
    return generate(
        handle.model,
        handle.tokenizer,
        prompt=prompt,
        max_tokens=max_tokens,
        temp=temp,
        **kwargs,
    )


def save_model(
    handle: ModelHandle,
    output_dir: str,
    save_tokenizer: bool = True,
) -> Path:
    """Save modified model weights in safetensors format."""
    from mlx_lm.utils import save as mlx_save

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Use mlx-lm's save which handles weights, config, and tokenizer
    mlx_save(
        dst_path=out,
        src_path_or_repo=handle.model_name,
        model=handle.model,
        tokenizer=handle.tokenizer,
        config=handle.config,
        donate_model=False,
    )

    logger.info(f"Model saved to {out}")
    return out

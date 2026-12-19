"""Single-node Sparkles inference runtime for Sparkrun on NVIDIA DGX Spark GB10."""

from __future__ import annotations

import logging
from pathlib import PurePosixPath
import shlex
from typing import Any, Mapping

from ._compat import HAS_SPARKRUN, RuntimePluginBase

logger = logging.getLogger(__name__)

DEFAULT_SPARKLES_IMAGE = "ghcr.io/devteapot/sparkles:sm121a-cu135"
DEFAULT_SPARKLES_BINARY = "sparkles_server"
DEFAULT_STOP_GRACE_SECONDS = 15

# Native APIs matching sparkrun.runtimes.base.RuntimePlugin.native_protocols().
_NATIVE_APIS = ("chat_completions", "responses", "messages")

# Parallelism keys rejected above 1 because Sparkles is single-node only.
_PARALLELISM_KEYS = (
    "tensor_parallel",
    "pipeline_parallel",
    "data_parallel",
    "expert_parallel",
    "ep_size",
)

# Structured config keys mapped to sparkles_server CLI flags.
# Standard Sparkrun keys (served_model_name, max_model_len, max_num_seqs, host, port)
# and Sparkles-native aliases (model_name, max_ctx, max_batch) are both supported.
_SPARKLES_FLAG_MAP: dict[str, str] = {
    "arch": "--arch",
    "served_model_name": "--model-name",
    "host": "--host",
    "port": "--port",
    "max_num_seqs": "--max-batch",
    "max_model_len": "--max-ctx",
    "tokenizer_dir": "--tokenizer-dir",
    "chat_template": "--chat-template",
    "prefill_quantum": "--prefill-quantum",
    "prefill_chunk": "--prefill-chunk",
    "kv_pages": "--kv-pages",
    "prefix_cache_slots": "--prefix-cache-slots",
    "kv_disk_dir": "--kv-disk-dir",
    "kv_disk_max_gb": "--kv-disk-max-gb",
    "max_queue": "--max-queue",
    "dense_mode": "--dense-mode",
    "mtp_depth": "--mtp-depth",
    "ple_dir": "--ple-dir",
    "ple_fp8_file": "--ple-fp8-file",
    "dflash2": "--dflash2",
    "dflash2_max_draft": "--dflash2-max-draft",
    "dflash2_tree_cap": "--dflash2-tree-cap",
    "prefill_mode": "--prefill-mode",
    "draft_vocab": "--draft-vocab",
    "vision_weights": "--vision-weights",
    "steering_proj": "--steering-proj",
    "steering_add": "--steering-add",
    # Boolean flags must also be present in the flag map for build_flags_from_map.
    "no_paged_kv": "--no-paged-kv",
    "no_graph": "--no-graph",
    "no_pin_pcores": "--no-pin-pcores",
    "qwen4_card_defaults": "--qwen4-card-defaults",
    "dense_int8": "--dense-int8",
    "dense_fp8": "--dense-fp8",
    "dense_bf16": "--dense-bf16",
    "dense_nvfp4_attn": "--dense-nvfp4-attn",
    "kv_fp8": "--kv-fp8",
    "kv_bf16": "--kv-bf16",
    "kv_nvfp4": "--kv-nvfp4",
    "indexer_fp8": "--indexer-fp8",
    "gdn_state_bf16": "--gdn-state-bf16",
    "dspark": "--dspark",
    "dspark_nvfp4": "--dspark-nvfp4",
    "dspark_fp8": "--dspark-fp8",
    "dspark_bf16": "--dspark-bf16",
    "dflash2_nvfp4": "--dflash2-nvfp4",
    "dflash2_fp8": "--dflash2-fp8",
    "dflash2_bf16": "--dflash2-bf16",
    "experts_nvfp4": "--experts-nvfp4",
    "no_mtp": "--no-mtp",
    "no_mtp_adaptive": "--no-mtp-adaptive",
    "no_sdsa": "--no-sdsa",
    "no_suffix": "--no-suffix",
    "no_vision": "--no-vision",
    "vision_fp8": "--vision-fp8",
}

_SPARKLES_BOOL_FLAGS: frozenset[str] = frozenset(
    {
        "no_paged_kv",
        "no_graph",
        "no_pin_pcores",
        "qwen4_card_defaults",
        "dense_int8",
        "dense_fp8",
        "dense_bf16",
        "dense_nvfp4_attn",
        "kv_fp8",
        "kv_bf16",
        "kv_nvfp4",
        "indexer_fp8",
        "gdn_state_bf16",
        "dspark",
        "dspark_nvfp4",
        "dspark_fp8",
        "dspark_bf16",
        "dflash2_nvfp4",
        "dflash2_fp8",
        "dflash2_bf16",
        "experts_nvfp4",
        "no_mtp",
        "no_mtp_adaptive",
        "no_sdsa",
        "no_suffix",
        "no_vision",
        "vision_fp8",
    }
)

# Canonical alias pairs: (sparkles_native_key, sparkrun_standard_key).
_ALIAS_PAIRS: tuple[tuple[str, str], ...] = (
    ("max_ctx", "max_model_len"),
    ("max_batch", "max_num_seqs"),
    ("model_name", "served_model_name"),
)

_EXTRA_KNOWN_KEYS: frozenset[str] = frozenset(
    {
        "max_ctx",
        "max_batch",
        "model_name",
        "checkpoint_file",
        "extra_args",
        "command_binary",
        "steering_vec",
    }
)


def _single_line_str(value: Any, key: str) -> str:
    if not isinstance(value, str) or not value.strip() or any(ch in value for ch in ("\x00", "\n", "\r")):
        raise ValueError(f"{key} must be a non-empty single-line string")
    return value.strip()


def _parse_positive_int(value: Any, key: str, *, minimum: int = 1, maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError(f"{key} must be an integer >= {minimum}")
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(f"{key} must be an integer >= {minimum}") from exc
    if parsed < minimum:
        raise ValueError(f"{key} must be an integer >= {minimum}")
    if maximum is not None and parsed > maximum:
        raise ValueError(f"{key} must be <= {maximum}")
    return parsed


def _parse_extra_args(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        stripped = raw.strip()
        return shlex.split(stripped) if stripped else []
    if isinstance(raw, (list, tuple)):
        out: list[str] = []
        for item in raw:
            if not isinstance(item, str) or not item.strip() or any(ch in item for ch in ("\x00", "\n", "\r")):
                raise ValueError("extra_args entries must be non-empty single-line strings")
            out.append(item.strip())
        return out
    raise ValueError("extra_args must be a string or list of strings")


def _join_model_subpath(base: str, subpath: str) -> str:
    if PurePosixPath(subpath).is_absolute():
        return subpath
    return "%s/%s" % (base.rstrip("/"), subpath.lstrip("/"))


def build_graceful_stop_script(container_name: str, *, grace_seconds: int = DEFAULT_STOP_GRACE_SECONDS) -> str:
    """Build a POSIX shell script that sends SIGTERM to sparkles_server before container removal.

    Uses only ``/bin/sh`` and ``/proc`` inside the container so slim runtime
    images without ``procps`` (``pkill``/``pgrep``) still drain cleanly.
    """
    grace = _parse_positive_int(grace_seconds, "grace_seconds", minimum=1)
    quoted_name = shlex.quote(container_name)
    inner = (
        "sent=0; "
        "for p in /proc/[0-9]*; do "
        '[ -r "$p/comm" ] || continue; '
        'read -r comm < "$p/comm" || continue; '
        'if [ "$comm" = "sparkles_server" ]; then '
        'kill -TERM "${p#/proc/}" 2>/dev/null && sent=1 || true; '
        "fi; "
        "done; "
        'if [ "$sent" -eq 0 ]; then exit 0; fi; '
        f"ticks=$(( {grace} * 5 )); "
        "i=0; "
        'while [ "$i" -lt "$ticks" ]; do '
        "alive=0; "
        "for p in /proc/[0-9]*; do "
        '[ -r "$p/comm" ] || continue; '
        'read -r comm < "$p/comm" || continue; '
        'if [ "$comm" = "sparkles_server" ]; then alive=1; break; fi; '
        "done; "
        '[ "$alive" -eq 0 ] && exit 0; '
        "sleep 0.2; "
        "i=$((i + 1)); "
        "done; "
        "exit 0"
    )
    return (
        f"if [ \"$(docker inspect -f '{{{{.State.Running}}}}' {quoted_name} 2>/dev/null || true)\" = \"true\" ]; then\n"
        f"  docker exec {quoted_name} sh -c {shlex.quote(inner)} >/dev/null 2>&1 || true\n"
        "fi\n"
    )


class SparklesRuntime(RuntimePluginBase):
    """Sparkrun runtime plugin for Sparkles (single-node SM121a CUDA inference)."""

    runtime_name = "sparkles"
    default_image_prefix = "ghcr.io/devteapot/sparkles"
    DEFAULT_IMAGE = DEFAULT_SPARKLES_IMAGE
    DEFAULT_BINARY = DEFAULT_SPARKLES_BINARY

    requires_capability = frozenset({"cuda"})
    readiness_styles = (
        "openai-chat-stream-v1",
        "openai-responses-stream-v1",
        "anthropic-messages-stream-v1",
    )
    readiness_health_path = "/health"
    readiness_models_path = "/v1/models"
    supports_heterogeneous_images = False
    supports_per_node_env = True
    stop_grace_seconds = DEFAULT_STOP_GRACE_SECONDS

    # --- image and executor configuration ---

    def default_image_for(self, host_hardware: Any = None) -> str:
        """Return the default Sparkles SM121a CUDA 13.5 container image."""
        return self.DEFAULT_IMAGE

    def resolve_container(self, recipe: Any, *, host_hardware: Any = None) -> str:
        """Resolve container image, honoring explicit recipe ``container:`` or ``image:``."""
        explicit = getattr(recipe, "container", None) or getattr(recipe, "image", None)
        if isinstance(explicit, str) and explicit.strip():
            return explicit.strip()
        return self.default_image_for(host_hardware)

    def default_executor(self) -> str | None:
        """Use Sparkrun's default Docker executor unless overridden."""
        return None

    def default_executor_config(self) -> dict[str, Any]:
        """Default single-node Docker settings for Sparkles on DGX Spark GB10."""
        return {
            "network": "host",
            "ipc": "host",
            "gpus": "all",
            "gpu_access_mode": "gpus",
            "entrypoint": "",
            "ulimit": ["nofile=65535:65535", "memlock=-1:-1"],
        }

    # --- environment and capabilities ---

    def get_common_env(self) -> dict[str, str]:
        """Disable online HuggingFace checks once Sparkrun has synced the weights."""
        return {
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
        }

    def native_api_options(self) -> list[str]:
        return list(_NATIVE_APIS)

    def native_apis(self, recipe: Any) -> list[str]:
        if (getattr(recipe, "metadata", None) or {}).get("native_apis") is None:
            return list(_NATIVE_APIS)
        return super().native_apis(recipe)

    def known_config_keys(self) -> frozenset[str]:
        return frozenset(_SPARKLES_FLAG_MAP) | _EXTRA_KNOWN_KEYS

    def serve_flag_map(self) -> Mapping[str, str]:
        return {
            **_SPARKLES_FLAG_MAP,
            "max_ctx": "--max-ctx",
            "max_batch": "--max-batch",
            "model_name": "--model-name",
        }

    def version_commands(self) -> dict[str, str]:
        return {
            "cuda": (
                "nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null "
                "| head -1 || echo unknown"
            ),
            "sparkles": "command -v sparkles_server >/dev/null 2>&1 && echo sparkles_server || echo unknown",
        }

    # --- single-node topology validation ---

    def _validate_single_node(
        self,
        recipe: Any,
        config: Mapping[str, Any],
        *,
        is_cluster: bool = False,
        num_nodes: int = 1,
    ) -> None:
        if is_cluster or num_nodes != 1:
            raise ValueError("sparkles supports single-node execution only (min_nodes: 1, max_nodes: 1)")

        mode = getattr(recipe, "mode", None)
        if mode == "cluster":
            raise ValueError("sparkles supports single-node execution only (mode: cluster is unsupported)")

        min_nodes = getattr(recipe, "min_nodes", None)
        if min_nodes is not None:
            parsed_min = _parse_positive_int(min_nodes, "min_nodes", minimum=1)
            if parsed_min != 1:
                raise ValueError("sparkles supports single-node execution only (min_nodes must be 1)")

        max_nodes = getattr(recipe, "max_nodes", None)
        if max_nodes is not None:
            parsed_max = _parse_positive_int(max_nodes, "max_nodes", minimum=1)
            if parsed_max != 1:
                raise ValueError("sparkles supports single-node execution only (max_nodes must be 1)")

        for key in _PARALLELISM_KEYS:
            value = config.get(key)
            if value is not None and _parse_positive_int(value, key, minimum=1) != 1:
                raise ValueError(f"sparkles supports single-node execution only ({key} must be 1)")

    def _normalize_structured_config(self, recipe: Any, config: Mapping[str, Any]) -> dict[str, Any]:
        """Validate and canonicalize structured config values without mutating *config*."""
        normalized: dict[str, Any] = dict(config)

        # Reconcile Sparkles-native aliases with Sparkrun's portable keys.
        for alias_key, canonical_key in _ALIAS_PAIRS:
            alias_val = normalized.get(alias_key)
            canon_val = normalized.get(canonical_key)
            if alias_val is not None and canon_val is not None and str(alias_val) != str(canon_val):
                raise ValueError(f"{alias_key} and {canonical_key} conflict ({alias_val!r} != {canon_val!r})")
            if alias_val is not None and canon_val is None:
                normalized[canonical_key] = alias_val

        if normalized.get("arch") is not None:
            normalized["arch"] = _single_line_str(normalized["arch"], "arch")

        if normalized.get("host") is not None:
            normalized["host"] = _single_line_str(normalized["host"], "host")

        if normalized.get("port") is not None:
            normalized["port"] = _parse_positive_int(normalized["port"], "port", minimum=1, maximum=65535)

        if normalized.get("max_model_len") is not None:
            normalized["max_model_len"] = _parse_positive_int(normalized["max_model_len"], "max_model_len", minimum=1)

        if normalized.get("max_num_seqs") is not None:
            normalized["max_num_seqs"] = _parse_positive_int(normalized["max_num_seqs"], "max_num_seqs", minimum=1, maximum=32)

        if normalized.get("dense_mode") is not None:
            normalized["dense_mode"] = _single_line_str(normalized["dense_mode"], "dense_mode")

        for key in ("prefill_quantum", "prefill_chunk", "kv_pages", "prefix_cache_slots", "kv_disk_max_gb", "max_queue", "mtp_depth"):
            if normalized.get(key) is not None:
                minimum = 0 if key in {"kv_pages", "prefix_cache_slots", "mtp_depth"} else 1
                normalized[key] = _parse_positive_int(normalized[key], key, minimum=minimum)

        if normalized.get("extra_args") is not None:
            normalized["extra_args"] = _parse_extra_args(normalized["extra_args"])

        steering_vecs = normalized.get("steering_vec")
        if steering_vecs is not None:
            if isinstance(steering_vecs, str):
                steering_vecs = [steering_vecs]
            if not isinstance(steering_vecs, (list, tuple)) or len(steering_vecs) > 8:
                raise ValueError("steering_vec must be a path or a list of at most 8 paths")
            normalized["steering_vec"] = [_single_line_str(p, "steering_vec") for p in steering_vecs]

        return normalized

    def validate_recipe(self, recipe: Any) -> list[Any]:
        """Validate single-node topology, required model, and structured config values."""
        issues = super().validate_recipe(recipe)
        config = recipe.build_config_chain({}) if hasattr(recipe, "build_config_chain") else dict(getattr(recipe, "defaults", None) or {})
        try:
            self._validate_single_node(recipe, config)
            self._normalize_structured_config(recipe, config)
            self.native_apis(recipe)
        except (TypeError, ValueError) as exc:
            issues.append(self.recipe_error(str(exc)))
        return issues

    def world_size(self, parallelism: Any, *, recipe: Any, cluster: Any) -> int:
        for key in _PARALLELISM_KEYS:
            value = getattr(parallelism, key, 1)
            if value is not None and _parse_positive_int(value, key, minimum=1) != 1:
                raise ValueError(f"sparkles supports single-node execution only ({key} must be 1)")
        config = recipe.build_config_chain({}) if hasattr(recipe, "build_config_chain") else {}
        self._validate_single_node(recipe, config)
        return 1

    # --- command generation ---

    def _build_structured_command(
        self,
        recipe: Any,
        config: Mapping[str, Any],
        skip_keys: set[str] | frozenset[str] = frozenset(),
    ) -> str:
        normalized = self._normalize_structured_config(recipe, config)

        model_base = normalized.get("resolved_model_path") or getattr(recipe, "model", None)
        if not model_base or not isinstance(model_base, str) or not model_base.strip():
            raise ValueError("model is required")
        model_base = model_base.strip()

        checkpoint_file = normalized.get("checkpoint_file")
        if checkpoint_file is not None:
            checkpoint_file = _single_line_str(checkpoint_file, "checkpoint_file")
            model_arg = _join_model_subpath(model_base, checkpoint_file)
        else:
            model_arg = model_base

        ple_fp8_file = normalized.get("ple_fp8_file")
        if ple_fp8_file is not None:
            ple_fp8_file = _single_line_str(ple_fp8_file, "ple_fp8_file")
            if checkpoint_file is not None and not PurePosixPath(ple_fp8_file).is_absolute():
                normalized["ple_fp8_file"] = _join_model_subpath(model_base, ple_fp8_file)

        # Default bind host/port so the server is reachable from the host network.
        if normalized.get("host") is None and "host" not in skip_keys:
            normalized["host"] = "0.0.0.0"
        if normalized.get("port") is None and "port" not in skip_keys:
            normalized["port"] = 8000

        binary = normalized.get("command_binary")
        binary = self.DEFAULT_BINARY if binary is None else str(binary)
        parts: list[str] = [binary] if binary else []

        # Emit --arch before --model when explicitly configured.
        effective_skip = set(skip_keys)
        if normalized.get("arch") is not None and "arch" not in effective_skip:
            parts.extend(["--arch", shlex.quote(str(normalized["arch"]))])
        effective_skip.add("arch")

        parts.extend(["--model", shlex.quote(model_arg)])

        flag_parts = self.build_flags_from_map(
            normalized,
            _SPARKLES_FLAG_MAP,
            bool_keys=_SPARKLES_BOOL_FLAGS,
            skip_keys=effective_skip,
        )
        parts.extend(flag_parts)

        for vec_path in normalized.get("steering_vec") or ():
            parts.extend(["--steering-vec", shlex.quote(vec_path)])

        for extra in normalized.get("extra_args") or ():
            parts.append(shlex.quote(extra))

        return " ".join(parts)

    def generate_command(
        self,
        recipe: Any,
        overrides: dict[str, Any] | None,
        is_cluster: bool,
        num_nodes: int = 1,
        head_ip: str | None = None,
        skip_keys: set[str] | frozenset[str] = frozenset(),
    ) -> str:
        """Generate the single-node ``sparkles_server`` serve command."""
        config = recipe.build_config_chain(overrides or {})
        self._validate_single_node(recipe, config, is_cluster=is_cluster, num_nodes=num_nodes)

        rendered = recipe.render_command(config) if hasattr(recipe, "render_command") else None
        if rendered:
            # Validate numeric/typed config overrides even when using an explicit template.
            self._normalize_structured_config(recipe, config)
            if skip_keys:
                rendered = self.strip_flags_from_command(
                    rendered,
                    skip_keys,
                    _SPARKLES_FLAG_MAP,
                    bool_keys=_SPARKLES_BOOL_FLAGS,
                )
            rendered = self._augment_served_model_name(
                rendered,
                config,
                "--model-name",
                skip_keys=skip_keys,
            )
            return rendered

        return self._build_structured_command(recipe, config, skip_keys=skip_keys)

    def generate_node_command(
        self,
        recipe: Any,
        overrides: dict[str, Any] | None,
        head_ip: str,
        num_nodes: int,
        node_rank: int,
        init_port: int = 25000,
        skip_keys: set[str] | frozenset[str] = frozenset(),
        hosts: list[str] | None = None,
        placement: Any = None,
    ) -> str:
        raise NotImplementedError("sparkles supports single-node execution only (min_nodes: 1, max_nodes: 1)")

    # --- lifecycle ---

    def _run_cluster(
        self,
        hosts: list[str],
        image: str,
        serve_command: str = "",
        recipe: Any = None,
        overrides: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> int:
        raise NotImplementedError("sparkles supports single-node execution only (min_nodes: 1, max_nodes: 1)")

    def _stop_cluster(
        self,
        hosts: list[str],
        cluster_id: str,
        config: Any = None,
        dry_run: bool = False,
    ) -> int:
        raise NotImplementedError("sparkles supports single-node execution only (min_nodes: 1, max_nodes: 1)")

    def _stop_solo(
        self,
        host: str,
        cluster_id: str = "sparkrun0",
        config: Any = None,
        dry_run: bool = False,
    ) -> int:
        """Send graceful SIGTERM to sparkles_server before removing the solo container."""
        if HAS_SPARKRUN:
            from sparkrun.orchestration.primitives import build_ssh_kwargs, run_script_on_host

            executor = self._resolve_executor()
            container_name = executor.container_name(cluster_id, "solo")
            ssh_kwargs = build_ssh_kwargs(config)
            stop_script = build_graceful_stop_script(container_name, grace_seconds=self.stop_grace_seconds)
            run_script_on_host(
                host,
                stop_script,
                ssh_kwargs=ssh_kwargs,
                timeout=self.stop_grace_seconds + 10,
                dry_run=dry_run,
            )
        return super()._stop_solo(host=host, cluster_id=cluster_id, config=config, dry_run=dry_run)

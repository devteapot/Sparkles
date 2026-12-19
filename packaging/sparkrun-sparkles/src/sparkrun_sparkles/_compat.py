"""Compatibility boundary for Sparkrun's RuntimePlugin base class.

Imports ``RuntimePlugin`` from ``sparkrun.plugins`` when Sparkrun is installed.
Falls back to a lightweight protocol-compatible base class when imported in
standalone test environments without Sparkrun installed.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
import shlex
from typing import Any, Mapping

try:
    from sparkrun.plugins import RuntimePlugin as _SparkrunRuntimePlugin

    HAS_SPARKRUN = True
    RuntimePluginBase: type = _SparkrunRuntimePlugin
except ModuleNotFoundError as exc:
    if exc.name not in {"sparkrun", "sparkrun.plugins"}:
        raise
    HAS_SPARKRUN = False

    @dataclass(frozen=True)
    class _StandaloneRecipeIssue:
        severity: str
        code: str
        message: str
        hint: str | None = None
        deprecation: bool = False

    def _parse_bool(value: Any) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return bool(value)
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on"}
        return bool(value)

    def _render_flag_value(value: Any) -> str:
        if isinstance(value, (dict, list, tuple)):
            return shlex.quote(json.dumps(value, separators=(",", ":"), sort_keys=False, default=str))
        if isinstance(value, str) and value.strip()[:1] in ("{", "["):
            return shlex.quote(value.strip())
        return str(value)

    def _strip_dangling_continuations(command: str) -> str:
        return re.sub(r"(?:\s*\\\s*)+$", "", (command or "").rstrip())

    class _StandaloneRuntimePlugin:
        """Minimal protocol-compatible stand-in for ``sparkrun.plugins.RuntimePlugin``."""

        eager = False
        runtime_name: str = ""
        default_image_prefix: str = ""
        readiness_styles: tuple[str, ...] = ()
        readiness_health_path: str | None = None
        requires_capability: frozenset[str] = frozenset()
        supports_heterogeneous_images: bool = False
        supports_per_node_env: bool = True
        replica_service_domains: bool = False
        executor: Any = None

        def name(self) -> str:
            return "sparkrun.runtime.%s" % self.runtime_name

        def extension_point_name(self, v: Any = None) -> str:
            return "sparkrun.runtime"

        def is_enabled(self, v: Any = None) -> bool:
            return False

        def is_multi_extension(self, v: Any = None) -> bool:
            return True

        def initialize(self, v: Any, logger: Any) -> "_StandaloneRuntimePlugin":
            return self

        def resolve_container(self, recipe: Any, *, host_hardware: Any = None) -> str:
            return getattr(recipe, "container", None) or self.default_image_for(host_hardware) or ""

        def default_image_for(self, host_hardware: Any = None) -> str | None:
            return None

        def get_common_env(self) -> dict[str, str]:
            return {}

        def get_solo_env(self) -> dict[str, str]:
            return {}

        def get_cluster_env(self, head_ip: str, num_nodes: int) -> dict[str, str]:
            return {}

        def get_extra_env(self) -> dict[str, str]:
            return {"HF_HOME": "/cache/huggingface", "HF_HUB_CACHE": "/cache/huggingface/hub"}

        def get_extra_volumes(self) -> dict[str, str]:
            return {}

        def get_extra_docker_opts(self) -> list[str]:
            return []

        def default_executor(self) -> str | None:
            return None

        def default_executor_config(self) -> dict[str, Any]:
            return {}

        def cluster_strategy(self) -> str:
            return "ray"

        def native_api_options(self) -> list[str]:
            return ["chat_completions"]

        def native_apis(self, recipe: Any) -> list[str]:
            declared = (getattr(recipe, "metadata", None) or {}).get("native_apis")
            if declared is None:
                return ["chat_completions"]
            if not isinstance(declared, list) or not declared or any(api not in self.native_api_options() for api in declared):
                raise ValueError("metadata.native_apis must be a nonempty list of APIs supported by the runtime family")
            if "responses" in declared and "chat_completions" not in declared:
                raise ValueError("responses requires chat_completions for this runtime")
            return list(dict.fromkeys(declared))

        def native_protocols(self, recipe: Any) -> list[str]:
            families = {"chat_completions": "openai", "responses": "openai", "messages": "anthropic"}
            return list(dict.fromkeys(families[api] for api in self.native_apis(recipe)))

        def native_capabilities(self, recipe: Any) -> list[str]:
            return ["responses"] if "responses" in self.native_apis(recipe) else []

        def validate_recipe(self, recipe: Any) -> list[Any]:
            issues: list[Any] = []
            if not getattr(recipe, "model", None):
                issues.append(self.recipe_error("model is required"))
            return issues

        def recipe_error(self, message: str, code: str = "runtime-field") -> _StandaloneRecipeIssue:
            return _StandaloneRecipeIssue("error", code, "[%s] %s" % (self.runtime_name, message))

        def recipe_warning(self, message: str, code: str = "runtime-field") -> _StandaloneRecipeIssue:
            return _StandaloneRecipeIssue("warning", code, "[%s] %s" % (self.runtime_name, message))

        def known_config_keys(self) -> frozenset[str] | None:
            return None

        def serve_flag_map(self) -> Mapping[str, str] | None:
            return None

        def world_size(self, parallelism: Any, *, recipe: Any, cluster: Any) -> int:
            return int(getattr(parallelism, "total_gpus", 1))

        @staticmethod
        def command_has_flag(command: str, flag: str) -> bool:
            return re.search(r"(?<!\S)%s(?=[=\s]|$)" % re.escape(flag), command or "") is not None

        @staticmethod
        def append_args(command: str, *args: str) -> str:
            parts = [str(a) for a in args if a]
            if not command:
                return " ".join(parts)
            return " ".join([_strip_dangling_continuations(command), *parts])

        @staticmethod
        def reconcile_flag_in_command(command: str, flag: str, value: object, *, override: bool = False) -> str:
            if _StandaloneRuntimePlugin.command_has_flag(command, flag):
                if not override:
                    return command
                replaced, count = re.subn(
                    r"(?<!\S)%s(=|\s+(?:\\\n\s*)?)\S+" % re.escape(flag),
                    lambda m: "%s%s%s" % (flag, m.group(1), value),
                    command,
                    count=1,
                )
                if count:
                    return replaced
            return _StandaloneRuntimePlugin.append_args(command, "%s %s" % (flag, value))

        @staticmethod
        def _augment_served_model_name(
            command: str,
            config: Mapping[str, Any],
            flag: str,
            skip_keys: set[str] | frozenset[str] = frozenset(),
        ) -> str:
            if "served_model_name" in skip_keys:
                return command
            value = config.get("served_model_name")
            if value is None:
                return command
            return _StandaloneRuntimePlugin.reconcile_flag_in_command(command, flag, value, override=False)

        @staticmethod
        def build_flags_from_map(
            config: Mapping[str, Any],
            flag_map: Mapping[str, str],
            bool_keys: set[str] | frozenset[str] = frozenset(),
            skip_keys: set[str] | frozenset[str] = frozenset(),
            negatable_keys: set[str] | frozenset[str] = frozenset(),
        ) -> list[str]:
            parts: list[str] = []
            for key, flag in flag_map.items():
                if key in skip_keys:
                    continue
                value = config.get(key)
                if value is None:
                    continue
                if key in bool_keys:
                    if _parse_bool(value):
                        parts.append(flag)
                    elif key in negatable_keys and flag.startswith("--"):
                        parts.append("--no-" + flag[2:])
                else:
                    parts.extend([flag, _render_flag_value(value)])
            return parts

        @staticmethod
        def strip_flags_from_command(
            command: str,
            skip_keys: set[str] | frozenset[str],
            flag_map: Mapping[str, str],
            bool_keys: set[str] | frozenset[str] = frozenset(),
            flag_aliases: Mapping[str, list[str]] | None = None,
        ) -> str:
            for key in skip_keys:
                flags_to_strip: list[str] = []
                canonical = flag_map.get(key)
                if canonical:
                    flags_to_strip.append(canonical)
                if flag_aliases and key in flag_aliases:
                    flags_to_strip.extend(flag_aliases[key])
                for flag in flags_to_strip:
                    escaped = re.escape(flag)
                    if key in bool_keys:
                        command = re.sub(r"\s*(?<!\S)" + escaped + r"(?=\s|$)", "", command)
                    else:
                        command = re.sub(
                            r"(?<!\S)" + escaped + r"(?:=|\s+)\S+\s*\\?\s*\n?",
                            "",
                            command,
                        )
            command = re.sub(r"\\\s*\\\s*\n", "\\\n", command)
            command = re.sub(r"\\\s*\n(\s*\\\s*\n)", r"\\\n", command)
            command = re.sub(r"\n\s*\n", "\n", command)
            return command

        def version_commands(self) -> dict[str, str]:
            return {}

        def _stop_solo(
            self,
            host: str,
            cluster_id: str = "sparkrun0",
            config: Any = None,
            dry_run: bool = False,
        ) -> int:
            return 0

        def __repr__(self) -> str:
            return "%s(runtime_name=%r)" % (self.__class__.__name__, self.runtime_name)

    RuntimePluginBase = _StandaloneRuntimePlugin

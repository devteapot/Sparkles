"""CPU-only unit tests for the sparkrun-sparkles external runtime plugin."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import importlib.util
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tomllib
from types import SimpleNamespace
from typing import Any
import unittest

import yaml

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PACKAGE_ROOT.parents[1]
SRC_ROOT = PACKAGE_ROOT / "src"
RECIPES_ROOT = REPO_ROOT / "packaging" / "sparkrun" / "recipes"

if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import sparkrun_sparkles  # noqa: E402
from sparkrun_sparkles import SparklesRuntime  # noqa: E402
from sparkrun_sparkles.runtime import (  # noqa: E402
    DEFAULT_SPARKLES_IMAGE,
    build_graceful_stop_script,
)

# Mirrors sparkrun.runtimes.base.BASE_CONSUMED_CONFIG_KEYS for unmapped-key checks.
BASE_CONSUMED_CONFIG_KEYS = frozenset(
    {
        "model",
        "resolved_model_path",
        "tensor_parallel",
        "pipeline_parallel",
        "data_parallel",
        "expert_parallel",
        "ep_size",
        "init_port",
        "max_model_len",
        "gpu_memory_utilization",
        "kv_cache_dtype",
        "served_model_name",
        "api_key",
        "port",
        "host",
        "executor",
        "image_prefix",
        "launcher_image",
        "use_sentinel_image",
        "save_build_logs",
        "transformers",
        "kubectl",
        "benchmark_framework",
        "benchmark_output_dir",
    }
)


@dataclass
class RecipeStub:
    """Minimal Recipe stand-in matching Sparkrun's build_config_chain and render_command."""

    model: str = ""
    runtime: str = "sparkles"
    container: str | None = None
    image: str | None = None
    min_nodes: int | None = 1
    max_nodes: int | None = 1
    mode: str | None = None
    defaults: dict[str, Any] = field(default_factory=dict)
    env: dict[str, str] = field(default_factory=dict)
    command: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    distribution_config: dict[str, Any] = field(default_factory=dict)
    benchmark: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_yaml_file(cls, path: Path) -> "RecipeStub":
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        return cls(
            model=raw.get("model", ""),
            runtime=raw.get("runtime", ""),
            container=raw.get("container"),
            image=raw.get("image"),
            min_nodes=raw.get("min_nodes"),
            max_nodes=raw.get("max_nodes"),
            mode=raw.get("mode"),
            defaults=dict(raw.get("defaults") or {}),
            env=dict(raw.get("env") or {}),
            command=raw.get("command"),
            metadata=dict(raw.get("metadata") or {}),
            distribution_config=dict(raw.get("distribution_config") or {}),
            benchmark=dict(raw.get("benchmark") or {}),
        )

    def build_config_chain(self, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
        chain: dict[str, Any] = {"model": self.model}
        chain.update(self.defaults)
        if overrides:
            chain.update(overrides)
        return chain

    def render_command(self, config: dict[str, Any]) -> str | None:
        if not self.command:
            return None

        def _replace(match: re.Match[str]) -> str:
            key = match.group(1)
            if key in config and config[key] is not None:
                return str(config[key])
            return match.group(0)

        return re.sub(r"\{([A-Za-z_][A-Za-z0-9_]*)\}", _replace, self.command).strip()


def _literal_ast_attr(path: Path, attr_name: str) -> Any:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == attr_name:
                    return ast.literal_eval(node.value)
    return None


class TestPluginMetadataAndRegistration(unittest.TestCase):
    def test_pyproject_and_plugin_manifest_match(self) -> None:
        pyproject = tomllib.loads((PACKAGE_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        manifest = tomllib.loads((PACKAGE_ROOT / "plugin.toml").read_text(encoding="utf-8"))

        project = pyproject["project"]
        self.assertEqual(project["name"], "sparkrun-sparkles")
        self.assertEqual(project["version"], sparkrun_sparkles.__version__)
        self.assertEqual(project["license"], "MIT")
        self.assertEqual(project["requires-python"], ">=3.12")
        self.assertEqual(project["entry-points"]["sparkrun.plugins"]["sparkles"], "sparkrun_sparkles")

        self.assertEqual(manifest["schema"], 1)
        self.assertEqual(manifest["name"], "sparkles")
        self.assertEqual(manifest["module"], "sparkrun_sparkles")
        self.assertEqual(manifest["source"], "src/sparkrun_sparkles")
        self.assertTrue((PACKAGE_ROOT / manifest["source"] / "__init__.py").is_file())
        self.assertTrue((PACKAGE_ROOT / "LICENSE").is_file())

        sparkrun_deps = [d for d in project["dependencies"] if d.startswith("sparkrun")]
        self.assertEqual(len(sparkrun_deps), 1)
        self.assertEqual(sparkrun_deps[0], f"sparkrun{manifest['sparkrun']}")

    def test_literal_api_version_and_exports(self) -> None:
        init_file = SRC_ROOT / "sparkrun_sparkles" / "__init__.py"
        self.assertEqual(_literal_ast_attr(init_file, "SPARKRUN_PLUGIN_API_VERSION"), 1)
        self.assertEqual(sparkrun_sparkles.SPARKRUN_PLUGIN_API_VERSION, 1)
        self.assertFalse(sparkrun_sparkles.SPARKRUN_PLUGIN_SCAN_SUBMODULES)
        self.assertIs(sparkrun_sparkles.SparklesRuntime, SparklesRuntime)

    def test_saf_runtime_plugin_contract(self) -> None:
        rt = SparklesRuntime()
        self.assertEqual(rt.runtime_name, "sparkles")
        self.assertEqual(rt.name(), "sparkrun.runtime.sparkles")
        self.assertEqual(rt.extension_point_name(None), "sparkrun.runtime")
        self.assertFalse(rt.is_enabled(None))
        self.assertTrue(rt.is_multi_extension(None))
        self.assertIs(rt.initialize(None, None), rt)
        self.assertEqual(rt.requires_capability, frozenset({"cuda"}))
        self.assertEqual(rt.readiness_health_path, "/health")
        self.assertEqual(rt.readiness_models_path, "/v1/models")
        self.assertIn("openai-chat-stream-v1", rt.readiness_styles)
        self.assertEqual(rt.default_image_for(), DEFAULT_SPARKLES_IMAGE)

    def test_docker_defaults_and_env(self) -> None:
        rt = SparklesRuntime()
        exec_cfg = rt.default_executor_config()
        self.assertIsNone(rt.default_executor())
        self.assertEqual(exec_cfg["gpus"], "all")
        self.assertEqual(exec_cfg["gpu_access_mode"], "gpus")
        self.assertEqual(exec_cfg["ipc"], "host")
        self.assertEqual(exec_cfg["network"], "host")
        self.assertEqual(exec_cfg["entrypoint"], "")
        self.assertIn("memlock=-1:-1", exec_cfg["ulimit"])

        common_env = rt.get_common_env()
        self.assertEqual(common_env["HF_HUB_OFFLINE"], "1")
        self.assertEqual(common_env["TRANSFORMERS_OFFLINE"], "1")

        extra_env = rt.get_extra_env()
        self.assertEqual(extra_env["HF_HOME"], "/cache/huggingface")
        self.assertEqual(extra_env["HF_HUB_CACHE"], "/cache/huggingface/hub")

    def test_graceful_sigterm_stop_script(self) -> None:
        script = build_graceful_stop_script("sparkrun0_solo", grace_seconds=12)
        self.assertIn("docker inspect -f '{{.State.Running}}' sparkrun0_solo", script)
        self.assertIn("docker exec sparkrun0_solo sh -c", script)
        self.assertIn("kill -TERM", script)
        self.assertIn("/proc/[0-9]*", script)
        self.assertIn("sparkles_server", script)
        self.assertIn("12 * 5", script)
        # Must work in slim runtime images without procps.
        self.assertNotIn("pkill", script)
        self.assertNotIn("pgrep", script)

        with self.assertRaises(ValueError):
            build_graceful_stop_script("sparkrun0_solo", grace_seconds=0)

    def test_simulated_sparkrun_plugin_discovery(self) -> None:
        """Verify SparklesRuntime subclasses sparkrun.plugins.RuntimePlugin when sparkrun is present."""
        probe = f"""
import sys, types
fake_pkg = types.ModuleType("sparkrun")
fake_plugins = types.ModuleType("sparkrun.plugins")
class FakeRuntimePlugin:
    runtime_name = ""
    def native_apis(self, recipe): return ["chat_completions"]
    def validate_recipe(self, recipe): return []
    def recipe_error(self, message, code="runtime-field"): return ("error", code, message)
    def get_extra_env(self): return {{"HF_HOME": "/cache/huggingface", "HF_HUB_CACHE": "/cache/huggingface/hub"}}
fake_plugins.RuntimePlugin = FakeRuntimePlugin
sys.modules["sparkrun"] = fake_pkg
sys.modules["sparkrun.plugins"] = fake_plugins
sys.path.insert(0, {str(SRC_ROOT)!r})
import sparkrun_sparkles
from sparkrun_sparkles._compat import HAS_SPARKRUN
assert HAS_SPARKRUN is True
assert issubclass(sparkrun_sparkles.SparklesRuntime, FakeRuntimePlugin)
assert sparkrun_sparkles.SparklesRuntime.runtime_name == "sparkles"
"""
        proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    @unittest.skipUnless(importlib.util.find_spec("sparkrun") is not None, "sparkrun not installed in local venv")
    def test_real_sparkrun_manifest_and_subclass(self) -> None:
        from sparkrun.core.plugin_manifest import read_manifest
        from sparkrun.plugins import RuntimePlugin

        manifest = read_manifest(PACKAGE_ROOT)
        self.assertEqual(manifest.name, "sparkles")
        self.assertEqual(manifest.module, "sparkrun_sparkles")
        self.assertEqual(manifest.plugin_api, 1)
        self.assertTrue(issubclass(SparklesRuntime, RuntimePlugin))


class TestCommunityRecipes(unittest.TestCase):
    def setUp(self) -> None:
        self.rt = SparklesRuntime()
        self.recipe_files = sorted(RECIPES_ROOT.rglob("*.yaml"))

    def test_four_community_recipes_present(self) -> None:
        self.assertEqual(len(self.recipe_files), 4, f"Expected 4 recipes under {RECIPES_ROOT}")

    def test_all_four_recipes_validate_and_render_cleanly(self) -> None:
        known = self.rt.known_config_keys() | BASE_CONSUMED_CONFIG_KEYS
        extra_env_keys = set(self.rt.get_extra_env())

        expected_by_name = {
            "nemochonk-nano-95b-a7b-mxfp4-fp8-mtp-sparkles-devteapot.yaml": {
                "arch": "m5",
                "model": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
                "served_name": "NemoChonk-Nano-95B-A7B-Preview",
                "required_tokens": ["--arch", "m5", "--model", "$MODEL_PATH", "--port", "8000"],
                "forbidden_tokens": ["--dense-mode", "--dflash2", "--dspark-nvfp4"],
            },
            "nemochonk-nano-95b-a7b-mxfp4-nvfp4-mtp-sparkles-devteapot.yaml": {
                "arch": "m5",
                "model": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
                "served_name": "NemoChonk-Nano-95B-A7B-Preview",
                "required_tokens": ["--arch", "m5", "--dense-mode", "nvfp4", "--model", "$MODEL_PATH", "--port", "8000"],
                "forbidden_tokens": ["--dflash2", "--dspark-nvfp4"],
            },
            "inkling-2-mini-nvfp4-dspark-sparkles-devteapot.yaml": {
                "arch": "inkling2",
                "model": "thinkingmachines/Inkling-2-Mini",
                "served_name": "Inkling-2-Mini",
                "required_tokens": [
                    "--arch",
                    "inkling2",
                    "--dense-int8",
                    "--kv-fp8",
                    "--dspark-nvfp4",
                    "--model",
                    "$MODEL_PATH",
                    "--port",
                    "8000",
                ],
                "forbidden_tokens": ["--dense-mode", "--dflash2"],
            },
            "qwen4-35b-a3b-nvfp4-dflash2-sparkles-devteapot.yaml": {
                "arch": "qwen4",
                "model": "carlid/Sparkles",
                "served_name": "Qwen4-35B-A3B",
                "required_tokens": [
                    "--arch",
                    "qwen4",
                    "--model",
                    "$MODEL_PATH/qwen4_recipe_b_plus_h2.q4gb10",
                    "--ple-fp8-file",
                    "$MODEL_PATH/qwen4_ple_fp8.bin",
                    "--tokenizer-dir",
                    "$TOK_DIR",
                    "--dflash2",
                    "$DFLASH_DIR",
                    "--port",
                    "8000",
                ],
                "forbidden_tokens": ["--dense-mode", "--dspark-nvfp4"],
                "additional_models": ["Qwen/Qwen4-35B-A3B", "RadixArk/Qwen4-35B-A3B-Dflash2"],
            },
        }

        for recipe_path in self.recipe_files:
            spec = expected_by_name[recipe_path.name]
            with self.subTest(recipe=recipe_path.name):
                recipe = RecipeStub.from_yaml_file(recipe_path)
                self.assertEqual(recipe.runtime, "sparkles")
                self.assertEqual(recipe.model, spec["model"])
                self.assertEqual(recipe.min_nodes, 1)
                self.assertEqual(recipe.max_nodes, 1)
                self.assertEqual(self.rt.resolve_container(recipe), DEFAULT_SPARKLES_IMAGE)

                # Zero validation issues
                issues = self.rt.validate_recipe(recipe)
                self.assertEqual(issues, [], f"Unexpected issues for {recipe_path.name}: {issues}")

                # Every defaults key is known to Sparkrun or SparklesRuntime
                unmapped = set(recipe.defaults) - known
                self.assertEqual(unmapped, set(), f"Unmapped defaults in {recipe_path.name}: {unmapped}")

                # No env collision with RuntimePlugin.get_extra_env()
                colliding_env = set(recipe.env) & extra_env_keys
                self.assertEqual(colliding_env, set(), f"Overridden cache env in {recipe_path.name}: {colliding_env}")
                self.assertEqual(recipe.env.get("MODEL_PATH"), "{launch.model_path}")

                # Native APIs and protocols align with Sparkrun's RuntimePlugin contract
                self.assertEqual(self.rt.native_apis(recipe), ["chat_completions", "responses", "messages"])
                self.assertEqual(self.rt.native_protocols(recipe), ["openai", "anthropic"])

                # Render command and verify exact flags with zero stray placeholders
                cmd = self.rt.generate_command(recipe, overrides={}, is_cluster=False, num_nodes=1)
                self.assertNotRegex(cmd, r"\{[A-Za-z_][A-Za-z0-9_]*\}")
                self.assertIn("sparkles_server", cmd)
                self.assertIn(f"--model-name {spec['served_name']}", cmd)
                self.assertIn("--host 0.0.0.0", cmd)
                self.assertIn("--max-batch 32", cmd)
                self.assertIn("--max-ctx 1048576", cmd)

                tokens = shlex.split(cmd.replace("\\\n", " "))
                for token in spec["required_tokens"]:
                    self.assertIn(token, tokens, f"Missing token {token!r} in {cmd}")
                for forbidden in spec["forbidden_tokens"]:
                    self.assertNotIn(forbidden, tokens, f"Unexpected stray token {forbidden!r} in {cmd}")

                if "additional_models" in spec:
                    self.assertEqual(
                        recipe.distribution_config.get("additional_models"),
                        spec["additional_models"],
                    )

                # Verify CLI port override flows into rendered command
                override_cmd = self.rt.generate_command(recipe, overrides={"port": 8123}, is_cluster=False)
                self.assertIn("--port 8123", override_cmd)
                self.assertNotIn("--port 8000", override_cmd)


class TestStructuredConfigAndEdgeCases(unittest.TestCase):
    def setUp(self) -> None:
        self.rt = SparklesRuntime()

    def test_structured_recipe_builds_clean_command(self) -> None:
        recipe = RecipeStub(
            model="/data/Mistral-5-Nano",
            defaults={
                "arch": "m5",
                "host": "0.0.0.0",
                "port": 8080,
                "served_model_name": "NemoChonk-Nano-95B-A7B-Preview",
                "max_ctx": 65536,
                "max_batch": 16,
                "dense_mode": "nvfp4",
                "kv_fp8": True,
                "no_graph": False,
                "extra_args": ["--mtp-depth", "3"],
            },
        )
        self.assertEqual(self.rt.validate_recipe(recipe), [])
        cmd = self.rt.generate_command(recipe, overrides={}, is_cluster=False)
        tokens = shlex.split(cmd)
        self.assertEqual(tokens[0], "sparkles_server")
        self.assertEqual(tokens[1:5], ["--arch", "m5", "--model", "/data/Mistral-5-Nano"])
        self.assertIn("--model-name", tokens)
        self.assertIn("NemoChonk-Nano-95B-A7B-Preview", tokens)
        self.assertIn("--host", tokens)
        self.assertIn("0.0.0.0", tokens)
        self.assertIn("--port", tokens)
        self.assertIn("8080", tokens)
        self.assertIn("--max-batch", tokens)
        self.assertIn("16", tokens)
        self.assertIn("--max-ctx", tokens)
        self.assertIn("65536", tokens)
        self.assertIn("--dense-mode", tokens)
        self.assertIn("nvfp4", tokens)
        self.assertIn("--kv-fp8", tokens)
        self.assertNotIn("--no-graph", tokens)
        self.assertEqual(tokens[-2:], ["--mtp-depth", "3"])

    def test_structured_defaults_for_host_and_port(self) -> None:
        recipe = RecipeStub(model="/data/Inkling-2-Mini", defaults={"arch": "inkling2", "dense_int8": True})
        cmd = self.rt.generate_command(recipe, overrides={}, is_cluster=False)
        tokens = shlex.split(cmd)
        self.assertIn("--host", tokens)
        self.assertIn("0.0.0.0", tokens)
        self.assertIn("--port", tokens)
        self.assertIn("8000", tokens)
        self.assertIn("--dense-int8", tokens)

    def test_structured_qwen4_checkpoint_and_ple_paths(self) -> None:
        recipe = RecipeStub(
            model="/data/qwen4-pack",
            defaults={
                "arch": "qwen4",
                "checkpoint_file": "qwen4_recipe_b_plus_h2.q4gb10",
                "ple_fp8_file": "qwen4_ple_fp8.bin",
                "tokenizer_dir": "/data/Qwen4-35B-A3B",
                "dflash2": "/data/Qwen4-35B-A3B-Dflash2",
                "dflash2_nvfp4": True,
            },
        )
        cmd = self.rt.generate_command(recipe, overrides={}, is_cluster=False)
        tokens = shlex.split(cmd)
        self.assertIn("/data/qwen4-pack/qwen4_recipe_b_plus_h2.q4gb10", tokens)
        self.assertIn("/data/qwen4-pack/qwen4_ple_fp8.bin", tokens)
        self.assertIn("--tokenizer-dir", tokens)
        self.assertIn("/data/Qwen4-35B-A3B", tokens)
        self.assertIn("--dflash2", tokens)
        self.assertIn("/data/Qwen4-35B-A3B-Dflash2", tokens)
        self.assertIn("--dflash2-nvfp4", tokens)

    def test_custom_image_override_and_default_fallback(self) -> None:
        default_recipe = RecipeStub(model="/data/model")
        self.assertEqual(self.rt.resolve_container(default_recipe), DEFAULT_SPARKLES_IMAGE)

        container_override = RecipeStub(model="/data/model", container="ghcr.io/example/sparkles:custom")
        self.assertEqual(self.rt.resolve_container(container_override), "ghcr.io/example/sparkles:custom")

        image_override = RecipeStub(model="/data/model", image="ghcr.io/example/sparkles:from-image-field")
        self.assertEqual(self.rt.resolve_container(image_override), "ghcr.io/example/sparkles:from-image-field")

    def test_custom_command_and_skip_keys(self) -> None:
        recipe = RecipeStub(
            model="/data/model",
            defaults={"host": "0.0.0.0", "port": 8000, "served_model_name": "my-model"},
            command="sparkles_server --arch m5 --model /data/model --host {host} --port {port}",
        )
        cmd = self.rt.generate_command(recipe, overrides={}, is_cluster=False)
        # served_model_name is augmented when omitted from command: template
        self.assertIn("--model-name my-model", cmd)

        stripped = self.rt.generate_command(
            recipe,
            overrides={},
            is_cluster=False,
            skip_keys={"served_model_name", "port"},
        )
        self.assertNotIn("--model-name", stripped)
        self.assertNotIn("--port", stripped)

    def test_missing_required_model_rejected(self) -> None:
        recipe = RecipeStub(model="", defaults={"arch": "m5"})
        issues = self.rt.validate_recipe(recipe)
        self.assertTrue(any("model is required" in str(i.message) for i in issues))
        with self.assertRaisesRegex(ValueError, "model is required"):
            self.rt.generate_command(recipe, overrides={}, is_cluster=False)

    def test_single_node_constraints_reject_multinode(self) -> None:
        multi_max = RecipeStub(model="/data/model", min_nodes=1, max_nodes=2)
        issues = self.rt.validate_recipe(multi_max)
        self.assertTrue(any("max_nodes must be 1" in str(i.message) for i in issues))
        with self.assertRaisesRegex(ValueError, "max_nodes must be 1"):
            self.rt.generate_command(multi_max, overrides={}, is_cluster=False)

        multi_min = RecipeStub(model="/data/model", min_nodes=2, max_nodes=2)
        with self.assertRaisesRegex(ValueError, "min_nodes must be 1"):
            self.rt.generate_command(multi_min, overrides={}, is_cluster=False)

        cluster_mode = RecipeStub(model="/data/model", mode="cluster")
        with self.assertRaisesRegex(ValueError, "single-node"):
            self.rt.generate_command(cluster_mode, overrides={}, is_cluster=False)

        tp2 = RecipeStub(model="/data/model", defaults={"tensor_parallel": 2})
        issues_tp = self.rt.validate_recipe(tp2)
        self.assertTrue(any("tensor_parallel must be 1" in str(i.message) for i in issues_tp))
        with self.assertRaisesRegex(ValueError, "tensor_parallel must be 1"):
            self.rt.generate_command(tp2, overrides={}, is_cluster=False)

        solo = RecipeStub(model="/data/model")
        with self.assertRaisesRegex(ValueError, "single-node"):
            self.rt.generate_command(solo, overrides={}, is_cluster=True, num_nodes=2)
        with self.assertRaisesRegex(ValueError, "single-node"):
            self.rt.generate_command(solo, overrides={}, is_cluster=False, num_nodes=2)
        with self.assertRaises(NotImplementedError):
            self.rt.generate_node_command(solo, {}, "10.0.0.1", 2, 0)
        with self.assertRaises(NotImplementedError):
            self.rt._run_cluster(["h1", "h2"], DEFAULT_SPARKLES_IMAGE)
        with self.assertRaises(NotImplementedError):
            self.rt._stop_cluster(["h1", "h2"], "sparkrun0")

        self.assertEqual(self.rt.world_size(SimpleNamespace(tensor_parallel=1), recipe=solo, cluster=None), 1)
        with self.assertRaisesRegex(ValueError, "tensor_parallel must be 1"):
            self.rt.world_size(SimpleNamespace(tensor_parallel=2), recipe=solo, cluster=None)

    def test_invalid_structured_values_rejected(self) -> None:
        bad_port = RecipeStub(model="/data/model", defaults={"port": 70000})
        self.assertTrue(any("port" in str(i.message) for i in self.rt.validate_recipe(bad_port)))

        bad_batch = RecipeStub(model="/data/model", defaults={"max_batch": 64})
        self.assertTrue(any("max_num_seqs" in str(i.message) for i in self.rt.validate_recipe(bad_batch)))

        conflicting_ctx = RecipeStub(model="/data/model", defaults={"max_ctx": 4096, "max_model_len": 8192})
        self.assertTrue(any("conflict" in str(i.message) for i in self.rt.validate_recipe(conflicting_ctx)))

        bad_extra = RecipeStub(model="/data/model", defaults={"extra_args": 123})
        self.assertTrue(any("extra_args" in str(i.message) for i in self.rt.validate_recipe(bad_extra)))


if __name__ == "__main__":
    unittest.main()

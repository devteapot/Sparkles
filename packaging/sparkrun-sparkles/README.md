# sparkrun-sparkles

`sparkrun-sparkles` is an external Sparkrun runtime plugin that registers `runtime: sparkles` for running `sparkles_server` on a single NVIDIA DGX Spark (`GB10`, `sm_121a`) node.

## Requirements

- Python 3.12 or newer
- `sparkrun>=0.4.2,<0.5`
- Docker with NVIDIA Container Toolkit on the target DGX Spark host

## Install the plugin

Install from a local checkout with `pip` or `uv`:

```bash
pip install ./packaging/sparkrun-sparkles
sparkrun plugins enable sparkles
sparkrun plugins list --check
```

Install from Git with `pip`:

```bash
pip install "git+https://github.com/devteapot/Sparkles.git#subdirectory=packaging/sparkrun-sparkles"
sparkrun plugins enable sparkles
```

When published in a standalone repository with `plugin.toml` at the repository root, install it directly through Sparkrun's managed plugin loader:

```bash
sparkrun plugins add https://github.com/devteapot/sparkrun-sparkles --enable
sparkrun plugins list --check
```

The package declares the `sparkrun.plugins` entry point `sparkles = "sparkrun_sparkles"` and exports `SPARKRUN_PLUGIN_API_VERSION = 1` with `SparklesRuntime`.

## Runtime defaults

`SparklesRuntime` applies these defaults unless a recipe or CLI override changes them:

| Setting | Default |
| --- | --- |
| Container image | `ghcr.io/devteapot/sparkles:sm121a-cu135` |
| Topology | Single node only (`min_nodes: 1`, `max_nodes: 1`, `tensor_parallel: 1`) |
| Docker executor | `--gpus all`, `--ipc=host`, `--network host`, cleared entrypoint, `nofile=65535:65535`, `memlock=-1:-1` |
| Cache environment | `HF_HOME=/cache/huggingface`, `HF_HUB_CACHE=/cache/huggingface/hub`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` |
| Readiness | `GET /health` with `openai-chat-stream-v1`, `openai-responses-stream-v1`, and `anthropic-messages-stream-v1` |
| Shutdown | Sends `SIGTERM` to `sparkles_server` and waits up to 15 seconds before removing the container |

## Recipe usage

`SparklesRuntime` accepts recipes with an explicit `command:` template and recipes with structured `defaults:` keys.

### Explicit command recipes

The four community recipes in [`packaging/sparkrun/recipes/`](../sparkrun/recipes/) use explicit `command:` templates with `runtime: sparkles`:

```bash
sparkrun recipe validate packaging/sparkrun/recipes/nemochonk-nano-95b-a7b/devteapot/nemochonk-nano-95b-a7b-mxfp4-nvfp4-mtp-sparkles-devteapot.yaml
sparkrun run packaging/sparkrun/recipes/nemochonk-nano-95b-a7b/devteapot/nemochonk-nano-95b-a7b-mxfp4-nvfp4-mtp-sparkles-devteapot.yaml --hosts localhost
```

### Structured recipes

Omit `command:` to let `SparklesRuntime` assemble the `sparkles_server` command from `defaults:`:

```yaml
recipe_version: "2"
model: mistralai/NemoChonk-Nano-95B-A7B-Preview
runtime: sparkles
min_nodes: 1
max_nodes: 1

defaults:
  arch: m5
  host: 0.0.0.0
  port: 8000
  served_model_name: NemoChonk-Nano-95B-A7B-Preview
  max_ctx: 1048576
  max_batch: 32
  dense_mode: nvfp4
```

Override the container image in a recipe with `container:`, or with `image:` in standalone usage. Override individual flags at launch with `-o key=value`, such as `-o port=8080` or `-o dense_mode=nvfp4`.

## Spark Arena leaderboard notes

Spark Arena groups benchmark submissions by the recipe's `runtime:` field. Submit Sparkles benchmark runs with `runtime: sparkles` and this plugin installed rather than overriding `-o runtime=tokenary`.

## Run unit tests

Run the CPU-only test suite without touching any GPU:

```bash
CUDA_VISIBLE_DEVICES="" python3 -m unittest discover -s packaging/sparkrun-sparkles/tests -v
```

## License

MIT. See [LICENSE](LICENSE).

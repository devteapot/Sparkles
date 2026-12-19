# Spark Arena and sparkrun packaging

This directory holds ready-to-submit `sparkrun` community recipes for Sparkles on NVIDIA DGX Spark (`GB10`, `sm_121a`). The root [`Dockerfile`](../../Dockerfile) builds the matching CUDA 13.5 container image without an `ENTRYPOINT` so `sparkrun` can launch workloads directly.

## Local benchmarking with llama-benchy

`sparkles_server` parses `"cache_prompt": false` on `/v1/chat/completions` and `/v1/completions`. When a client passes `"cache_prompt": false`, the scheduler skips warm-slot, RAM prefix-cache, and `--kv-disk-dir` lookups so prefill runs cold (`cached_tokens == 0`), and it does not store checkpoints from that probe.

Start `build/sparkles_server` with the target model, then run `uvx llama-benchy` against the local endpoint.

### Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview)

```bash
# Canonical FP8 default (add --dense-mode nvfp4 for R5 NVFP4 dense mode)
./build/sparkles_server --arch m5 --model models/Mistral-5-Nano \
  --model-name NemoChonk-Nano-95B-A7B-Preview --host 127.0.0.1 --port 8000

uvx llama-benchy \
  --base-url http://127.0.0.1:8000/v1 \
  --model NemoChonk-Nano-95B-A7B-Preview \
  --tokenizer mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --pp 2048 --tg 128 --depth 0 4096 8192 16384 32768 65535 100000 \
  --concurrency 1 2 5 10 --enable-prefix-caching --runs 3
```

### Qwen4-35B-A3B (NVFP4 and DFlash2)

```bash
./build/sparkles_server --arch qwen4 --model models/qwen4_recipe_b_plus_h2.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --tokenizer-dir models/Qwen4-35B-A3B \
  --dflash2 models/Qwen4-35B-A3B-Dflash2 \
  --model-name Qwen4-35B-A3B --host 127.0.0.1 --port 8000

uvx llama-benchy \
  --base-url http://127.0.0.1:8000/v1 \
  --model Qwen4-35B-A3B \
  --tokenizer Qwen/Qwen4-35B-A3B \
  --pp 2048 --tg 128 --depth 0 4096 8192 16384 32768 65535 100000 \
  --concurrency 1 2 5 10 --enable-prefix-caching --runs 3
```

### Inkling-2-Mini (NVFP4 and DSpark)

```bash
./build/sparkles_server --arch inkling2 --model models/Inkling-2-Mini \
  --dense-int8 --kv-fp8 --dspark-nvfp4 \
  --model-name Inkling-2-Mini --host 127.0.0.1 --port 8000

uvx llama-benchy \
  --base-url http://127.0.0.1:8000/v1 \
  --model Inkling-2-Mini \
  --tokenizer thinkingmachines/Inkling-2-Mini \
  --pp 2048 --tg 128 --depth 0 4096 8192 16384 32768 65535 100000 \
  --concurrency 1 2 5 10 --enable-prefix-caching --runs 3
```

## Build and publish the container image

The root [`Dockerfile`](../../Dockerfile) uses `nvidia/cuda:13.5.0-devel-ubuntu24.04` for compilation and `nvidia/cuda:13.5.0-runtime-ubuntu24.04` for the final image. Both tags publish native `linux/arm64` manifests. The builder verifies with `readelf -d` that `sparkles_server` has zero `DT_NEEDED` entries on `libcuda.so`.

```bash
docker build \
  --platform linux/arm64 \
  --build-arg BUILD_JOBS=4 \
  --build-arg CUDA_ARCH=sm_121a \
  -t ghcr.io/devteapot/sparkles:sm121a-cu135 \
  .

docker push ghcr.io/devteapot/sparkles:sm121a-cu135
```

Test the image directly against a mounted weights directory:

```bash
docker run --rm --gpus all --network host --ipc=host \
  -v "$PWD/models:/data:ro" \
  ghcr.io/devteapot/sparkles:sm121a-cu135 \
  sparkles_server --arch m5 --model /data/Mistral-5-Nano --host 0.0.0.0 --port 8000
```

## Submit recipes to Spark Arena

Recipes in `packaging/sparkrun/recipes/` follow the `spark-arena/community-recipe-registry` layout `recipes/{model}/{user}/{model}-{quant}-{mtp}-{runtime}-{user}.yaml`:

- [nemochonk-nano-95b-a7b-mxfp4-nvfp4-mtp-sparkles-devteapot.yaml](recipes/nemochonk-nano-95b-a7b/devteapot/nemochonk-nano-95b-a7b-mxfp4-nvfp4-mtp-sparkles-devteapot.yaml)
- [nemochonk-nano-95b-a7b-mxfp4-fp8-mtp-sparkles-devteapot.yaml](recipes/nemochonk-nano-95b-a7b/devteapot/nemochonk-nano-95b-a7b-mxfp4-fp8-mtp-sparkles-devteapot.yaml)
- [qwen4-35b-a3b-nvfp4-dflash2-sparkles-devteapot.yaml](recipes/qwen4-35b-a3b/devteapot/qwen4-35b-a3b-nvfp4-dflash2-sparkles-devteapot.yaml)
- [inkling-2-mini-nvfp4-dspark-sparkles-devteapot.yaml](recipes/inkling-2-mini/devteapot/inkling-2-mini-nvfp4-dspark-sparkles-devteapot.yaml)

### Upstream sparkrun runtime plugin requirement

Stock `sparkrun` resolves every `runtime:` value against registered `sparkrun.runtime` plugins and does not ship a generic Docker runtime. Install the external [`sparkrun-sparkles`](../sparkrun-sparkles/README.md) plugin from `packaging/sparkrun-sparkles/` so `sparkrun` registers `runtime: sparkles` directly:

```bash
pip install ./packaging/sparkrun-sparkles
sparkrun plugins enable sparkles
```

For local solo smoke testing without installing `sparkrun-sparkles`, `sparkrun` allows overriding `-o runtime=tokenary` because `TokenaryRuntime.generate_command` returns an explicit `command:` block verbatim while handling HuggingFace downloads and `{launch.model_path}` interpolation. Do not submit leaderboard runs under `runtime: tokenary` because Spark Arena groups results by the recipe runtime field.

### Pull request and leaderboard submission workflow

1. Publish `ghcr.io/devteapot/sparkles:sm121a-cu135` and confirm it pulls cleanly on DGX Spark.
2. Register the `sparkles` runtime plugin upstream or publish an installable external plugin.
3. Fork `spark-arena/community-recipe-registry`, copy `packaging/sparkrun/recipes/*` into `recipes/`, validate each file with `sparkrun recipe validate`, and open a pull request stating the target runtime and VRAM budget.
4. Request Spark Arena submitter approval for your GitHub or Google account, then authenticate and submit:

```bash
# Via sparkrun Spark Arena integration (runs @official/spark-arena-v2)
sparkrun arena login
sparkrun benchmark perf @community/nemochonk-nano-95b-a7b-mxfp4-nvfp4-mtp-sparkles-devteapot --arena

# Or via spark-arena-cli
spark-arena-cli
```

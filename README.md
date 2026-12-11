# `GGML_CUDA_FORCE_MMQ` has no effect when llama.cpp is built for an RTX 3060 (arch 86)

I tried one flag from [Caveman Tech's llama.cpp recipe for the GTX 1660 SUPER](https://gist.github.com/Cavemanmining/b1ccb2d1d0e3b414eaab595346566731) ([post on X](https://x.com/Cavemtech/status/2127824645915050297)) on an RTX 3060 Laptop (6 GB).

**Result:** at llama.cpp commit `ece963f`, building with `CMAKE_CUDA_ARCHITECTURES=86`, turning the flag on changes nothing. The GPU machine code of both builds is identical, and measured throughput matches within 0.5 %.

**This does not evaluate the author's GTX 1660 SUPER results.** That recipe builds for arch `72`, which takes a different code path. I did not test it: CUDA 13.0 rejects that architecture ([error](evidence/arch72-error.txt)), and I don't have that card.

![Throughput with and without the flag](charts/1-resultado.png)

## Results

Mean tokens per second, with the range of per-run means in parentheses. 4 standard runs and 3 runs with the flag, 5 repetitions each, with a cooldown between runs.

| Test | Standard | `FORCE_MMQ=ON` |
| --- | ---: | ---: |
| Prompt, 512 tokens | 1815 (1808–1828) | 1807 (1803–1812) |
| Prompt, 2048 tokens | 1758 (1744–1784) | 1757 (1751–1760) |
| Generation, 32 tokens | 48.5 (47.8–50.2) | 48.3 (47.9–48.5) |
| Generation, 128 tokens | 47.6 (46.9–49.4) | 47.4 (47.0–47.8) |

## Why

From `ggml/src/ggml-cuda/mmq.cu`, function `ggml_cuda_should_use_mmq` (comments added):

```c
if (turing_mma_available(cc)) {      // NVIDIA, built for arch >= 75
    return true;                     // arch 86 always exits here
}
if (ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_DP4A) {
    return false;
}
#ifdef GGML_CUDA_FORCE_MMQ
    return true;                     // never reached on arch 86
#endif
```

So both builds already use MMQ for the same operations. This is not a comparison of "MMQ vs. no MMQ".

To check the binaries (both hashes are in [evidence/sass-sha256.txt](evidence/sass-sha256.txt)):

```bash
for b in build-standard build-mmq; do
  cuobjdump -sass $b/bin/libggml-cuda.so | grep -v '^identifier\|compile_size\|^host\|options\|producer' | sha256sum
done
```

This compares GPU code. The host libraries are not byte-identical.

## My first session was misleading

The first six runs were launched back to back, without cooldown. Their averages made the flag look up to 10 % slower. Since both builds run the same GPU code, that gap came from variation between runs, mostly in the last one.

![Generation speed run by run](charts/2-variacion.png)

| Test (first session, 3 runs per build) | Standard | `FORCE_MMQ=ON` |
| --- | ---: | ---: |
| Prompt, 512 tokens | 1656 (1434–1817) | 1617 (1291–1798) |
| Prompt, 2048 tokens | 1538 (1333–1783) | 1514 (1106–1738) |
| Generation, 32 tokens | 46.8 (44.6–50.2) | 41.9 (31.8–47.9) |
| Generation, 128 tokens | 44.8 (40.6–49.3) | 41.0 (30.2–47.2) |

No telemetry was saved in that session, so the cause of the drop is unknown.

## Setup

- NVIDIA GeForce RTX 3060 Laptop GPU, 6 GB, compute capability 8.6, driver 580.196.11
- AMD Ryzen 7 5800H, 27 GiB RAM visible, Linux
- CUDA Toolkit 13.0.88, GCC 12.4.0, CMake 3.31, Release build
- llama.cpp [`ece963f41b0b02d7a0d61436ae365762c073a4c8`](https://github.com/ggml-org/llama.cpp/commit/ece963f41b0b02d7a0d61436ae365762c073a4c8)
- Model: `mistral-7b-instruct-v0.2.Q4_0.gguf` from [TheBloke](https://huggingface.co/TheBloke/Mistral-7B-Instruct-v0.2-GGUF) ([SHA-256](resultados/model-sha256.txt))
- `llama-bench -p 512,2048 -n 32,128 -r 5 -ngl 99 -fa on`

Cooldown session: before each run the script waited for the GPU to reach 58 °C or lower, for at most 3 minutes (runs started between 53 and 59 °C). Eight runs were planned; seven completed before a time limit stopped the script. In the 1 Hz telemetry the GPU peaked at 82 °C, was at its power limit (about 80 W) in nearly all samples under load, and never reported thermal slowdown.

## Limitations

- One laptop, one model, one quantization, one llama.cpp commit.
- Few runs, and the cooldown session was not perfectly balanced (4 vs. 3).
- No output quality evaluation.

## Files

| Path | Contents |
| --- | --- |
| `results-cooldown/` | JSON and logs of the cooldown session, run order, telemetry (two files because the session was run in two parts) |
| `resultados/` | First session: JSON, logs, GPU info, model hash, and a short text output from each build |
| `evidence/` | GPU code hashes and the arch 72 error |
| `scripts/benchmark-cooldown.sh` | Cooldown session |
| `scripts/benchmark.sh` | First session |
| `scripts/charts.py` | Regenerates `charts/` (needs matplotlib) |

## Reproduce

From a directory containing a llama.cpp checkout at the commit above:

```bash
for mode in standard mmq; do
  flag=OFF
  if [ "$mode" = mmq ]; then flag=ON; fi
  cmake -S llama.cpp -B "build-$mode" \
    -DCMAKE_C_COMPILER=gcc-12 -DCMAKE_CXX_COMPILER=g++-12 \
    -DCMAKE_CUDA_HOST_COMPILER=g++-12 -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES=86 -DGGML_CUDA_FORCE_MMQ="$flag" \
    -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF
  cmake --build "build-$mode" --target llama-bench -j 8
done
/path/to/this-repo/scripts/benchmark-cooldown.sh /path/to/model.gguf build-standard build-mmq new-results
```

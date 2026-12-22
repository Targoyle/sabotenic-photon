# Sabotenic-PHOTON

[日本語](README.ja.md)

A patch for llama.cpp (Unsloth fork) that keeps token generation fast after a very long prompt while limiting accuracy loss, without converting the GGUF model.

With a 520,192-token prompt, Inkling-2-Mini generates at 73.01 tok/s instead of 23.40 tok/s (3.12×), and still returns the right answers on the retrieval test used here. Upstream llama.cpp runs at 23.97 tok/s. All three use the same model, the same KV cache quantization and the same context length. The speedup compares whole configurations: the patch together with its launch settings (Table 3).

![Generation speed against input tokens](figures/speed.svg)

**Figure 1.** Generation speed against input tokens. Inkling-2-Mini (UD-IQ4_XS) on one RTX 3090, first 64 tokens after the prompt is read, temperature 0.

## About this project

This project has four aims.

- **Demonstrate** the idea of Fujitsu Kozuchi PHOTON, starting from its public materials.
- **Build it into llama.cpp**, so that it runs on standard GGUF models.
- **Verify** speed and accuracy, and keep the records.
- **Haute couture for inference engines**: tailor llama.cpp, and later other engines, to one model and one GPU.

The patch, measurement steps and records are published together. I hope they save some verification work for others who want to try the same thing.

This is an independent implementation, not Fujitsu's. It is not affiliated with Fujitsu, Unsloth or the llama.cpp project.

## Results

Figure 1 and Table 1 show the results: the generation speed of the first 64 tokens right after the prompt is read, at temperature 0. Each point is a single run measured on 2026-12-19.

**Table 1.** Generation speed (tok/s) by input length, for the first 64 tokens after the prompt is read. Speedup is Sabotenic-PHOTON over the Unsloth fork.

| Input (tok) | llama.cpp (upstream) | llama.cpp (Unsloth fork) | Sabotenic-PHOTON | Speedup (×) |
|---:|---:|---:|---:|---:|
| 1,024 | 80.88 | 78.11 | 111.21 | 1.42 |
| 16,384 | 75.22 | 74.11 | 105.33 | 1.42 |
| 65,536 | 63.78 | 61.98 | 96.27 | 1.55 |
| 131,072 | 52.43 | 50.98 | 85.65 | 1.68 |
| 262,144 | 38.19 | 37.03 | 87.14 | 2.35 |
| 393,216 | 29.34 | 28.41 | 78.78 | 2.77 |
| 520,192 | 23.97 | 23.40 | 73.01 | 3.12 |

The Unsloth fork is the same tree without the patch. Over upstream llama.cpp, the speedup is 1.38× at 1,024 tokens and 3.05× at 520,192 tokens.

- **Upstream and the Unsloth fork generate at almost the same speed**: upstream was 1.5% to 3.6% faster at every length. Each point is a single run, and all lengths except 393,216 tokens were measured at different times of day.
- **Retrieval**: three six-digit numbers are placed at 10%, 50% and 90% of the prompt, and the model is asked to report them in a given order. It is a single fixed problem (seed 83). The score counts how many of the numbers appear in the first 80 characters of the answer. All three engines scored 3/3 at every length. All 84 answers, including the cache-reuse runs, begin with the three numbers in the requested order. Generation continues to a fixed token count, so extra text follows the numbers. Whether the model ends its answer as instructed was not checked.
- **Reading the prompt is not faster**: at 520,192 tokens it took 13 min 24 s on the Unsloth fork and 13 min 25 s with the patch. The search runs only while tokens are generated one at a time.
- **Upstream read the prompt more slowly on this machine**: 31 min 29 s at 520,192 tokens. With the same launch options as the Unsloth fork, the upstream build reserves compute buffers of 3,746 MiB on the GPU and 1,550 MiB on the host (214 MiB and 13 MiB in the Unsloth fork). GPU memory use reached 24,183 of 24,576 MiB. The cause of the slower prompt reading was not investigated.
- **With the prompt cache reused**: at 520,192 tokens the speeds are 24.09 (upstream), 23.56 (Unsloth fork) and 85.41 tok/s (Sabotenic-PHOTON), for 256 generated tokens (median of 3 runs). With the patch, the first answer after a long prompt is slower than on reuse because the representative points are built once during that first response.

Table 2 lists the hardware and measurement settings.

**Table 2.** Hardware and measurement settings.

| Item | Value |
|---|---|
| GPU | RTX 3090 24 GB, power limit 280 W |
| CPU, OS | Core i9-10900F, Windows 11 |
| Model | Inkling-2-Mini `UD-IQ4_XS` from [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) |
| Settings (all three) | context 524,288, K and V caches in Q4_0, all layers offloaded to the GPU (`-ngl 99`) |
| Baseline (Unsloth fork) | the same base tree (Unsloth `b13171-mix-fb9792b`) built without the patch |
| Baseline (upstream) | the official Windows binary of llama.cpp `b13171` (commit `88405c1af`, CUDA 13.5), started with the same options as the Unsloth fork |

Some launch settings apply to Sabotenic-PHOTON only (Table 3). The speedup in Table 1 is the combined effect of the patch and these settings. No run with matched settings was performed, and the individual contribution of each feature was not measured.

**Table 3.** Launch settings that differ between the configurations.

| Item | Upstream and Unsloth fork | Sabotenic-PHOTON |
|---|---|---|
| Tensor placement option | none | `-ot .*=CUDA0` |
| Model buffers | GPU 14,524.20 MiB, host 469.31 MiB | GPU 14,993.51 MiB |
| CPU affinity | not pinned | pinned to 10 logical CPUs, one per physical core |
| OpenMP threads | not set | `OMP_NUM_THREADS=1` |
| Patch features | none | enabled via environment variables |

The Unsloth fork and Sabotenic-PHOTON were measured in the early hours of 2026-12-19, and upstream later the same morning. Only the 393,216-token points were added afterwards for all three, between 11:00 and 12:00 on the same day.

The raw records are in [results/2026-12-19](results/2026-12-19). Each line also holds the cache-reuse runs (`warm`) and two long answers at temperature 1 (`essay`).

## How it works

Inkling-2-Mini has 40 layers that look at a recent window and 8 layers that attend to the whole history. In those 8 layers, the KV data read for every new token grows with the prompt length. That is why generation slows down.

Sabotenic-PHOTON adds representative points to those 8 layers.

- **Summarizing**: each block of 64 tokens is summarized into 4 points with a Modern Hopfield update (3 iterations). Each section of 512 tokens is summarized again into 4 points. The points are stored in Q4_0.
- **Generating**: the points are scored, the best blocks are opened, and the original KV is read only for those blocks. The three query heads that share one KV head open the same blocks, chosen by the highest of their three scores. Attention itself is computed per query head. The rest of the history contributes through its points.
- **Nothing is discarded**: the original KV cache stays on the GPU, so the next token can open other blocks. The model is not retrained and the GGUF file is not changed.

The search path depends on the history length n (Table 4). Here n is the KV cache length rounded up to a multiple of 256. The first 512 and at least the last 4,096 positions are always read in full. Because of the rounding, the trailing range covers at least the last 3,841 real tokens.

**Table 4.** Search path by history length n. Share read is the part of the remaining history that is read as original KV or as points.

| History length (tok) | Search | Share read (%) |
|---|---|---:|
| under 8,192 | none, everything is read | 100 |
| 8,192 to 262,143 | one level: 2 of 8 blocks in every 512 tokens | about 30 |
| 262,144 and above | two levels: 3 of 8 sections in every 4,096 tokens, then 2 of 8 blocks in each | about 12 |

The cost per token is still proportional to n. Only the factor is smaller. The switch to two levels is why the 262,144-token run is faster than 131,072.

Besides the search, the patch merges several single-token CUDA launches for Inkling-2-Mini into fewer kernels and changes the sampling path. The search does not run at 1,024 tokens. Table 1 was measured at temperature 0, where no token is sampled on the GPU. The 1.42× speedup at 1,024 tokens is the combined effect of the non-search changes and the launch settings in Table 3. Their individual contributions were not measured.

### In formulas

For one head of a full-history layer, the attention output $`o(q)`$ for a query $`q`$ is given by:

```math
o(q) = \frac{\sum_{i=1}^{n} e^{s_i}\, v_i}{\sum_{i=1}^{n} e^{s_i}}, \qquad s_i = \beta\, q^{\top} k_i + b_i
```

Here $`k_i`$ and $`v_i`$ are the $`i`$-th key and value in the KV cache, $`\beta`$ is the scale, and $`b_i`$ is the position bias, which is 0 beyond the last 1,024 tokens. The sums have $`n`$ terms, so every new token reads the whole KV cache. The attention-sink term in the denominator is the same in all formulas below and is omitted.

This has the same form as the update of a Modern Hopfield network (Ramsauer et al.).

```math
\xi^{\mathrm{new}} = X\, \mathrm{softmax}\left(\beta\, X^{\top} \xi\right)
```

If we treat the stored patterns $`X`$ as the keys and the state $`\xi`$ as the query, the KV cache directly forms the memory of a Hopfield network. Sabotenic-PHOTON uses the same update to summarize blocks. For a block $`B`$ of 64 tokens, four evenly spaced keys are taken as the initial $`z_a`$, and the following update is applied three times ($`d = 128`$).

```math
z_a \leftarrow \sum_{j \in B} p_{aj}\, k_j, \qquad p_{aj} = \frac{\exp\left(\beta_H\, z_a^{\top} k_j\right)}{\sum_{l \in B} \exp\left(\beta_H\, z_a^{\top} k_l\right)}, \qquad \beta_H = \frac{1}{2\sqrt{d}}
```

Then every token is distributed among the four points, which gives each point its weight $`w_a`$, key $`\bar{k}_a`$ and value $`\bar{v}_a`$.

```math
r_{aj} = \frac{\exp\left(\beta_H\, z_a^{\top} k_j\right)}{\sum_{c=1}^{4} \exp\left(\beta_H\, z_c^{\top} k_j\right)}, \qquad w_a = \sum_{j \in B} r_{aj}, \qquad \bar{k}_a = \frac{1}{w_a} \sum_{j \in B} r_{aj}\, k_j, \qquad \bar{v}_a = \frac{1}{w_a} \sum_{j \in B} r_{aj}\, v_j
```

The weights add up to 64, the number of tokens in the block. The points for each 512-token section are built in the same way from its 32 block points, carrying their weights over.

During generation, the terms for unopened blocks are replaced by their points.

```math
o(q) \approx \frac{\sum_{i \in R} e^{s_i}\, v_i + \sum_{a \in P} w_a\, e^{\bar{s}_a}\, \bar{v}_a}{\sum_{i \in R} e^{s_i} + \sum_{a \in P} w_a\, e^{\bar{s}_a}}, \qquad \bar{s}_a = \beta\, q^{\top} \bar{k}_a
```

$`R`$ is the set of tokens read as original KV (the first and last ranges and the opened blocks), and $`P`$ is the set of points for unopened blocks. Points are used only where the position bias is 0. The blocks with the highest scores are opened, where a block's score is the maximum of $`\bar{s}_a + \log w_a`$ over its points and over the three query heads that share the KV head.

Because the exponential function is convex, the following inequality holds for each block, aside from the quantization error of the points.

```math
\sum_{a=1}^{4} w_a\, e^{\bar{s}_a} \le \sum_{j \in B} e^{s_j}
```

So the points underestimate the contribution of an unopened block, and the gap shrinks as the keys in a block get closer to each other. There is no bound on the output error, so accuracy has to be measured (see Limits).

## Build

No binaries are provided. You build llama.cpp yourself with the scripts in `base` and the patch in `patches`. Table 5 lists the folders.

**Table 5.** Layout of this repository.

| Folder | Contents |
|---|---|
| [base](base) | scripts that rebuild the tree the patch applies to |
| [patches](patches) | `sabotenic-photon.patch`, 31 files, sha256 `66d81817…3cf4e01e` |
| [bench](bench), [figures](figures) | the measurement script and the plot script |
| [results](results) | the measurement records (the values per point, and the build and settings) |

The Unsloth release `b13171-mix-fb9792b` is built from upstream llama.cpp `b13171` with 146 pull requests merged in order. That tree is not a commit in the repository, so `base/mixtree.py` rebuilds it. It needs only git and Python 3.10 or later.

Clone this repository as `sabotenic-photon`, then run the following commands from its parent folder.

```bat
git clone -c core.autocrlf=false https://github.com/unslothai/llama.cpp llama.cpp
python sabotenic-photon/base/mixtree.py --repo llama.cpp --worktree llama.cpp-mix --work mixtree-work
```

It creates the folder `llama.cpp-mix` and the branch `local/b13171-mix-fb9792b`. If either already exists, it stops without changing anything. Working files and the record (`mixtree.json`) go into a new folder per run inside `mixtree-work`.

The result is compared with the bundled record (`base/mixtree-b13171-mix-fb9792b.json`). When it matches, the last line starts with `head 4328ece2b1492ef65ab9fad919eeced3c2aabbd3 tree 2289e7eb12225b8af070a2703c24812a4fc549e0` and the exit status is 0. When a check or the comparison fails, the record is still written and the exit status is not 0.

Build the baseline from this tree before applying the patch: run the two `cmake` commands below with `build-photon` replaced by `build-stock` in both. Then apply the patch and run the commands as written.

```bat
git -C llama.cpp-mix apply ../sabotenic-photon/patches/sabotenic-photon.patch
```

```bat
cmake -S llama.cpp-mix -B build-photon -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON -DGGML_RPC=ON ^
  -DGGML_CUDA=ON -DGGML_CUDA_CUB_3DOT2=ON -DGGML_CUDA_CCCL_VERSION= -DCMAKE_CUDA_ARCHITECTURES=86 ^
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON ^
  -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_CONNECT=OFF -DLLAMA_LLGUIDANCE=OFF ^
  -DLLAMA_BUILD_BORINGSSL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_NUMBER=13171 -DLLAMA_BUILD_COMMIT=4328ece2b
cmake --build build-photon -j 6 --target llama-server
```

These are the options used for the measured build. It was built in an x64 Native Tools Command Prompt with MSVC 19.51, CMake 4.3.1, Ninja 1.13.2 and CUDA Toolkit 13.5.1.

Everything the patch adds is enabled via environment variables. Without them, the server behaves like the baseline. Adding `--dry-run` to a command in the Measure section prints the exact set of environment variables used in the measurement.

## Measure

`bench/sweep.py` needs only the standard library of Python 3.10 or later. It starts `llama-server` on 127.0.0.1 with the settings of the recorded run, sends the requests, and stops the server it started.

```bat
python sabotenic-photon/bench/sweep.py --engine stock --server build-stock/bin --model Inkling-2-Mini-UD-IQ4_XS.gguf --out out/llama-cpp-unsloth.jsonl
python sabotenic-photon/bench/sweep.py --engine photon --server build-photon/bin --model Inkling-2-Mini-UD-IQ4_XS.gguf --out out/sabotenic-photon.jsonl
python sabotenic-photon/figures/plot.py --results out --out out/speed.svg
```

With `--dry-run` at the end, each command prints the launch options and environment variables without starting the server.

- **Upstream llama.cpp**: it is measured with the same `--engine stock` option. Point `--server` at the unpacked release [b13171](https://github.com/ggml-org/llama.cpp/releases/tag/b13171) and write to `out/llama-cpp-upstream.jsonl`. The run used `llama-b13171-bin-win-cuda-13.5-x64.zip` (sha256 `a3dda258640781774c571ad944708a854f8058970c5a64494c8e9af7d13b106a`) with the CUDA runtime zip of the same release. `plot.py` draws the series it finds in the folder.
- **Time and memory**: on this machine the seven lengths take about 35 minutes each for the Unsloth fork and Sabotenic-PHOTON, and about 70 minutes for upstream. GPU memory use peaked at 22,660 MiB, 21,539 MiB and 24,183 MiB, respectively. `--sizes 1,16` runs only 1,024 and 16,384 tokens. Before the server starts, the script computes the sha256 of the model file (about 40 seconds on this machine).
- **Model file**: `Inkling-2-Mini-UD-IQ4_XS.gguf`, 15,733,756,512 bytes, revision `8078d149286eec7193795413b9e0643da6d11fa1`, sha256 `374970bf6f151fc50da49419751c3e77b82e373a3b9445ded617bd386cd12163`.
- **Chat template**: the run used the template stored in the GGUF file with two small changes, so that `--reasoning off` starts the answer without a thinking block. The script applies the same changes and checks the result by its sha256.
- **Launch settings**: `--engine photon` starts the server with the settings in Table 3 (`-ot .*=CUDA0`, CPU pinning, `OMP_NUM_THREADS=1`). `--engine stock` sets none of them. This matches the recorded run.
- **Environment**: inherited variables whose names start with `LLAMA_`, `GGML_`, `PHOTON_`, `OMP_` or `KMP_` are not passed on to the server. `LLAMA_PHOTON_BPE_CACHE=0` is set only to match the record. The patch does not read it.
- **Resuming**: running again with the same `--out` continues with the remaining lengths. Before that, the model, the server files, the chat template, the launch options, the environment and the measurement settings are compared with `.identity.json`, and the script stops if anything differs. With `--url`, which measures a server that is already running, the build and the model reported by the server are compared.
- **Search check**: with `--engine photon` the server log is checked before a result is written. The line that reports the memory reserved for the representative points is required at every length, the `hopfield_cuda` and `photon_l1` lines from 8,192 tokens, and the `photon_l2` line from 262,144 tokens. If one is missing, the script stops without writing the result for that length. The server prints these lines once per server start, so the check shows that the search has run since the server started. With `--engine stock` the script checks that the search lines are absent.
- **Record fields**: in each line, `hits` is how many of the three expected numbers appear in the first 80 characters of the answer, and `ordered` indicates whether all three appear in the requested order. The published records were made before `ordered` and the extra identity fields were added, so they do not have them.

## Limits

- Measured on one machine, one model and one quantization, with one run per point. Other GPUs, models and operating systems were not tested.
- Upstream llama.cpp was measured at a different time of day than the other two (except at 393,216 tokens), and with these settings it uses almost all 24 GB of GPU memory. Its numbers may vary when other applications use GPU memory.
- The CUDA kernels target compute capability 8.6 (RTX 30 series) and the tensor shapes of Inkling-2-Mini. The CPU sampling speedups are compiled only with MSVC on 64-bit Windows.
- Sabotenic-PHOTON and the baselines were started with different launch settings (Table 3). No run with matched settings was performed, and the individual contribution of each feature was not measured.
- Accuracy was checked only with the single synthetic English retrieval problem in this repository. The search reads only part of the history, so other tasks may lose accuracy.
- Reading the prompt is as slow as before.
- Generation speed still falls as the prompt grows, only more slowly.
- Checked for this repository: `mixtree.py` rebuilt commit `4328ece2b` both from a repository cloned from GitHub and from a local clone, and applying the patch reproduces the measured source across all 31 files. The current `bench/sweep.py` was run on the measured binaries at 1,024 and 16,384 tokens. In Table 1, the entire upstream series and the 393,216-token points of all three were measured with `bench/sweep.py` before the identity and search checks were added. The other points were measured with an earlier, unpublished script that uses the same settings. Not re-run: building from a fresh clone.

## References

- Ichikawa et al., PHOTON, [arXiv:2512.20687](https://arxiv.org/abs/2512.20687)
- Fujitsu, [Fujitsu Kozuchi PHOTON announcement](https://global.fujitsu/ja-JP/pr/news/2026/12/04-02) (in Japanese), 2026-12-04
- Ramsauer et al., Hopfield Networks is All You Need, [arXiv:2008.02217](https://arxiv.org/abs/2008.02217)
- [llama.cpp](https://github.com/ggml-org/llama.cpp) and the [Unsloth fork](https://github.com/unslothai/llama.cpp)

## License

MIT. See [LICENSE](LICENSE). The patch changes only MIT-licensed files of llama.cpp, whose copyright notice is in [NOTICE](NOTICE).

The Unsloth fork contains AGPL-3.0-only files, four of them in the CUDA backend (`copy-regions.cu`, `copy-regions.cuh`, `moe-cache.cu`, `moe-cache.cuh` under `ggml/src/ggml-cuda/`). A binary built from that tree therefore falls under the AGPL. This repository contains no binaries.

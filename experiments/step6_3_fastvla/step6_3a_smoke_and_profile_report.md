# Step 6.3-A · OpenVLA-OFT smoke and M1 profile

**December 8, 2026 · RTX 4080 SUPER · 8-bit.** Both smoke episodes completed, with **8.801746944 GB** peak CUDA reservation against the 14.5 GB limit and zero CUDA OOMs. All five pruning ratios gave a median control delay of **17 steps at 20 Hz**. Execution stopped after the profile.

## Environment and checkpoint

- The isolated prefix is `/home/xh/miniforge3/envs/fastvla` on WSL Ubuntu 22.04.5 LTS. Python 3.10.22 came from Tsinghua conda-forge. Pip used Tsinghua for runtime dependencies and Aliyun for the CUDA 12.1 wheels. The PyTorch wheel matched the SHA-256 published in the PyTorch wheel index. PyTorch 2.2.0+cu121, torchvision 0.17.0+cu121, torchaudio 2.2.0+cu121, and cuDNN 8.9.2 passed the BF16 CUDA check on driver 621.01 and compute capability 8.9. The GPU reported 16,376 MiB total.
- The OpenVLA-OFT Transformers fork is version 4.40.1 at `bc339d9ad707454c0c115970db43c260067c61ab`. The runtime used bitsandbytes 0.43.1, Accelerate 0.34.2, PEFT 0.11.1, timm 0.9.10, draccus 0.8.0, huggingface_hub 0.25.2, and CPU-only TensorFlow 2.15.0. FastVLA was linked editable at `31644f9c8fd2b51e8dfde89f8baf04fe8dc44e6d`. LIBERO ran in-process through the local source link with MuJoCo 2.3.7, robosuite 1.4.1, gym 0.25.2, bddl 1.0.1, imageio 2.38.0, and SciPy 1.11.4. The isolated setup included `future` and `easydict` for LIBERO imports. `pip check` and an EGL reset and step passed.
- `snapshot_download` completed for `moojink/openvla-7b-oft-finetuned-libero-spatial` at revision `6d0231af0e48c5985f1ff86908f4674b84bc049b`. The first attempt used `HF_ENDPOINT=https://hf-mirror.com` and `HF_HUB_ENABLE_HF_TRANSFER=0`. The mirror redirected to Hugging Face and the client rejected the redirected metadata. The direct Hugging Face retry recovered one interrupted shard with range requests and linked it through a clean snapshot retry. All 25 files matched their published byte counts and SHA-256 or Git blob hashes, totaling **15,939,159,216 bytes**. The files include `config.json`, all four indexed model shards, the LoRA safetensors file, the action head, and the proprio projector. The offline runs used an env-local directory symlinked to the verified weights, with a separate config copy because the upstream loader rewrites local configs.

## 8-bit smoke

| Run | Peak CUDA allocated (GB) | Peak CUDA reserved (GB) | CUDA OOMs |
| --- | ---: | ---: | ---: |
| Smoke, including model load and both episodes | 8.665088512 | 8.801746944 | 0 |
| Profile, including model load | 8.758498304 | 8.927576064 | 0 |

GB uses 10⁹ bytes. These are PyTorch CUDA allocator peaks. Both episodes used LIBERO-Spatial task 0, state 0, seed 1701 and 0.6× friction, with identical initial-state SHA-256. The smoke was synchronous with the physical guard disabled. Every executed action matched its corresponding action in `actions[:s]`.

| s | ρ | Steps | VLA calls | Mean infer (ms) | Peak force (N) | Max EEF jerk (m/s³) | Success | Aborted | Prefix steps verified |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| 8 | 0.80 | 83 | 11 | 995.759528 | 16.306494 | 32.178076 | true | false | 83/83 |
| 4 | 0.50 | 160 | 40 | 820.892540 | 19.348704 | 57.084556 | false | false | 160/160 |

The second episode reached the 160-step cap. The 8-bit path completed with the bitsandbytes warning that BF16 inputs are cast to FP16 during quantization. The 4-bit check was limited to a standalone CUDA kernel forward pass because the full 8-bit smoke passed.

## M1 latency profile

The 8-bit profile used the same fixed task 0/state 0 observation and instruction, with 3 warmups and 15 measured calls per ratio in ascending order. The adapter synchronizes CUDA before and after `get_action`. This interval includes policy cropping and processing, model inference, and the return of the predicted chunk. The preceding observation preparation and following gripper normalization are outside the timed interval. The base delay for each sample is `ceil(infer_ms / 50)` with no injected burst. The reported delay is the quantized median latency.

| ρ | Visual tokens kept | Median (ms) | Mean (ms) | P95 (ms) | d(ρ), steps | Delay steps (count) |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0.15 | 435 | 815.566604 | 809.313649 | 837.738725 | 17 | 16 (4), 17 (11) |
| 0.35 | 333 | 821.660784 | 821.845449 | 869.750125 | 17 | 16 (4), 17 (7), 18 (4) |
| 0.55 | 230 | 811.179496 | 824.993142 | 891.254339 | 17 | 16 (2), 17 (10), 18 (3) |
| 0.75 | 128 | 815.140258 | 825.418248 | 878.753299 | 17 | 16 (3), 17 (9), 18 (2), 19 (1) |
| 0.85 | 77 | 823.107273 | 820.590219 | 856.593693 | 17 | 16 (4), 17 (8), 18 (3) |

The medians spanned **11.927777 ms**. Raising ρ from 0.15 to 0.85 reduced the retained token count from 435 to 77 and increased the median latency by **7.540669 ms**. This fixed-input run showed no meaningful pruning-driven shift at the 50 ms control resolution. Base delays ranged from 16 to 19 steps. Every sampled delay would expire an 8-action chunk under the current real-clock adapter rule. Grid collection was not run.

## Artifacts

- [Smoke JSON](smoke_8bit_report.json) records both episode traces and exact CUDA allocator counters.
- [Latency JSON](rho_latency_profiles.json) records all 75 timed samples, retained tokens, delay histograms, and M1 underflow estimates.
- [Checkpoint manifest](step6_3a_checkpoint_manifest.json) records the verified cache path and file hashes.

# DeepSeek V4.1 Flash with vision on Ryzen AI Max+ 395/495 (192 GB) + Radeon AI PRO R9700

Text and image input, one request at a time, 64K context. Measured on the machine below with the commands in this
file (branch `ds41-gorgon-exact` at github.com/akshayv/lucebox).

| Workload | Prefill | Time to first token | Decode |
|---|---|---|---|
| 4,100-token text prompt | 1,240–1,270 tok/s | 3.2–3.3 s | 65–69 tok/s |
| 17,000-token text prompt | 1,130–1,230 tok/s | 13.9–15.0 s | 64–65 tok/s |
| Agent conversation, 9K tokens of code, then a screenshot turn | | 2.6 s | |
| Text follow-ups after the screenshot (image stays in the history) | | 0.7–1.1 s | |
| Two 4,100-token requests sent at the same time | 1,240 tok/s each | 3.3 s and 8.0 s (the second waits) | 44–46 tok/s |

Model math is unchanged from stock Lucebox: weights, activations, routing and router bias are the same. Only expert
placement and scheduling differ.

What changed since the first recipe:

- **Image conversations reuse the prefix cache.** Before, once an image was in the history, every request rebuilt
  the whole context on the slow image path (about 23 s per turn at 9K tokens, about 400 tok/s; this matches the
  ~340 tok/s effective prefill seen on a 70K-token agent session). Now a turn prefills only its new tokens. The cache key includes a hash of each image's
  bytes, so a conversation with a different image never reuses the other's cache past that image.
- **Prompts up to 4,224 tokens prefill in one pass.** Before, a 4,100-token prompt ran as a full 3,840-row band plus
  a short one, and each band costs about the same fixed time, so it took about 5.2 s (about 790 tok/s; about 750 with
  vision on).

## Hardware and software

- Ryzen AI Max+ PRO 495 (gfx1151, 192 GB) + Radeon AI PRO R9700 (gfx1201, 32 GB) on PCIe Gen3 x4
- GTT raised to 170 GiB: `options ttm pages_limit=44564480` in `/etc/modprobe.d/ttm.conf` (needs a reboot)
- ROCm 10.2 container (`rocm/dev-ubuntu-26.04:10.2.0-full`), Docker
- About 390 GB free disk for the model

## 1. Download the model, drafter and vision projector

```bash
REV=ba58445f0818edfc69e680390bc9b4873af8a621
mkdir -p models/luce_ds41
for f in DeepSeek-V4.1-Flash-1017-ROCMFP2S-IM1017.gguf DeepSeek-V4.1-Flash-1017-DSpark-draft-Q2K-Q4K.gguf; do
  aria2c -c -x 16 -s 16 -k 64M -d models/luce_ds41 -o "$f" \
    "https://huggingface.co/Lucebox/DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF/resolve/$REV/$f"
done
aria2c -c -x 16 -s 16 -d models/luce_ds41 -o DeepSeek-V4.1-Flash-1017-mmproj-BF16.gguf \
  "https://huggingface.co/Lucebox/DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF/resolve/main/DeepSeek-V4.1-Flash-1017-mmproj-BF16.gguf"
cd models/luce_ds41 && sha256sum -c - <<'EOF'
c03003320f143ec88a4bec0b98afd097921281410e7b0964396a024e392ffb92  DeepSeek-V4.1-Flash-1017-ROCMFP2S-IM1017.gguf
fa71f5455ec1405dac5fb6938b5af5102c9724ac50fcacf8ad5dd1aed367edaa  DeepSeek-V4.1-Flash-1017-DSpark-draft-Q2K-Q4K.gguf
c920e675b4024bfe3ddeb1c3a6f6549010cc6d6a388fdb635c5ca91e6b74e53b  DeepSeek-V4.1-Flash-1017-mmproj-BF16.gguf
EOF
cd ../..
```

The projector must be the 1017 one: the server refuses a projector from another checkpoint.

## 2. Build the image

```bash
git clone -b ds41-gorgon-exact https://github.com/akshayv/lucebox.git
sudo docker build -f lucebox/Dockerfile.rocm10.2 -t lucebox-ds41 lucebox
```

If you built the image for the first recipe, `git -C lucebox pull` and rebuild: the fixes are in the server.

## 3. Start the server

Run from the folder that holds `models/` and `lucebox/`.

```bash
sync; echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null
sudo docker run -d --name luce --network host --ipc host \
  --device /dev/kfd --device /dev/dri \
  --group-add "$(getent group video | cut -d: -f3)" --group-add "$(getent group render | cut -d: -f3)" \
  --security-opt seccomp=unconfined --ulimit memlock=-1:-1 \
  -e LUCE_EXPERT_BUDGET_MB=12000 -e LUCE_MIX_WMMA_BN=64 -e LUCE_MOE_ASYNC_COLD=1 \
  -e LUCE_DS4_ASYNC_BAND_COPY=1 -e LUCE_DS4_ASYNC_HC=1 -e LUCE_DS4_ENGRAM_DEVICE=1 \
  -e LUCE_DS4_ENGRAM_MAX_TOKENS=1920 -e LUCE_DS4_EMBED_ONCE=1 -e LUCE_H2D_KERNEL_MAX=8388608 \
  -v $PWD/models:/models:ro -v $PWD/lucebox/server/share/deepseek41:/ds41:ro \
  lucebox-ds41 \
  /src/server/build/luce_server /models/luce_ds41/DeepSeek-V4.1-Flash-1017-ROCMFP2S-IM1017.gguf \
    --host 127.0.0.1 --port 8216 --profile ds41-r9700-gorgon --max-ctx 65536 --chunk 4096 \
    --ds4-expert-placement /ds41/placement_r9700_gorgon192_calib.json \
    --ds4-router-bias /ds41/router_bias_lucebox_40x384_f32.bin \
    --draft /models/luce_ds41/DeepSeek-V4.1-Flash-1017-DSpark-draft-Q2K-Q4K.gguf \
    --mmproj /models/luce_ds41/DeepSeek-V4.1-Flash-1017-mmproj-BF16.gguf
until curl -sf http://127.0.0.1:8216/v1/models >/dev/null; do sleep 5; done
```

The load log should show `vision weights=0.904 GiB scratch reservation=2.000 GiB`, `a prompt of up to 4224 tokens
prefills as one band` and `batched prefill chunk 4096 -> 3264 tokens`. Loading takes about 80 seconds.

Do not add these; each one was measured slower or unsafe here:

- A larger `--max-ctx` than the sessions reach. The KV cache and prefill buffers are sized for it on the R9700:
  without vision, `--max-ctx 262144` cut the prefill band cap from 3,840 rows to 1,344 (4,100-token prompts still
  ran at 1,140–1,200 tok/s; longer prompts were not measured). Sessions that grow past 64K tokens need a larger
  value; pick the smallest that covers them. Speed at contexts above 64K with vision is not measured yet.
- `LUCE_DS4_LONG_CONTEXT_CHUNK=2048`: halves the chunk for prompts past 4,096 tokens. The profile default is 4,096.
- `LUCE_DS4_PREFILL_PIPELINE`: leave it unset; the profile already sets 2.
- `--paged-attention --max-concurrency N`: concurrent serving runs without the DSpark drafter, without this recipe's
  prefill path and without the image cache. Two sessions on the server above are served one after the other.
- `LUCE_DS4_SHORT_PROMPT_ROWS` (from the text-only README): measured without vision only. With vision loaded it is
  untested and may run out of R9700 memory.

## 4. Check it

```bash
git init -q llama.cpp && git -C llama.cpp fetch -q --depth 1 https://github.com/ggml-org/llama.cpp.git \
  82dd9704742e8514088914b61d61fbcd35d599ee && git -C llama.cpp checkout -q FETCH_HEAD
python3 lucebox/bench/ds41/ds41_bench.py --src llama.cpp/src --chars 14950   # about 4,100 tokens
python3 lucebox/bench/ds41/ds41_bench.py --src llama.cpp/src                 # about 17,000 tokens
python3 lucebox/bench/ds41/ds41_image_cache_test.py --src llama.cpp/src      # image agent conversation
```

`ds41_image_cache_test.py` sends a 9K-token code prompt, then a turn with a chart screenshot, two text follow-ups,
and the same follow-up with a different screenshot. Expect about 9 s, 2.6 s, 1.1 s, 0.7 s and 3.2 s to first token;
the server log's `chat CACHE ... prefix_len=` lines show how much each turn reused.

## What still varies

- **Prompt length.** With vision loaded, prompts of more than 4,224 tokens prefill in 1,024-token chunks (larger
  chunks ran out of R9700 memory next to the vision buffers), so a 5,200-token prompt runs at about 790 tok/s and
  17K at about 1,130–1,230. Without `--mmproj`, 17K runs at about 1,470–1,550.
- **Context length.** Measured up to 17K tokens. Prefill slows past 32K tokens, where chunks shrink to 1,024 for
  memory, and at 70K tokens a prompt that has to be prefilled from scratch will be well below the numbers above.
- **The first image turn of a new conversation** still prefills its whole prompt on the image path (about 400 tok/s);
  only later turns reuse the cache.
- **Parallel sessions** wait for each other: with two at once, the second's time to first token includes the
  first's whole request.

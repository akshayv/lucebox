# DeepSeek V4.1 Flash on Ryzen AI Max+ 395/495 (192 GB) + Radeon AI PRO R9700

One server, text and image input, served one request at a time. Measured on the machine below with the commands in
this file:

| Workload | Recipe below: vision, `--max-ctx 131072` | Text only, `--max-ctx 65536` |
|---|---|---|
| 4,100-token prompt, prefill | 1,140–1,160 tok/s (3.6 s) | 1,190–1,290 tok/s (3.2–3.4 s) |
| 17,000-token prompt, prefill | 1,135–1,145 tok/s (15 s) | 1,470–1,550 tok/s (about one run in four lands near 1,380) |
| 38,900-token prompt, prefill | 1,125 tok/s (35 s) | |
| 86,100-token prompt, prefill | 1,104 tok/s (78 s) | |
| Decode | 60–66 tok/s | 61–71 tok/s |
| Agent conversation: 9K tokens of code, then a screenshot turn | 2.8 s to first token | |
| Text follow-ups after the screenshot (image stays in the history) | 0.7–1.1 s to first token | |
| New conversation: screenshot first, then 9K tokens of code | 16.9 s to first token (was 22.7 s) | |

Stock Lucebox on the same machine gives 1,250–1,285 tok/s prefill on the 17K prompt and 61–68 tok/s decode; the
previous version of this recipe gave about 790 tok/s on the 4,100-token prompt. All model math is unchanged: weights, activations, routing and router
bias are the same as stock Lucebox. Only placement and scheduling differ:

- **Which experts sit on the R9700.** The 1,120 experts that fit in the R9700 budget are now the most-routed ones
  (`server/share/deepseek41/placement_r9700_gorgon192_calib.json`). The stock placement sends about 20% of routes
  to the R9700; this one sends about 58%.
- **Asynchronous cold-expert join** (`LUCE_MOE_ASYNC_COLD=1`). The APU's share of each MoE layer is queued without
  a host sync, and the R9700 pulls the result over PCIe as F32 (a byte-exact copy, no F16 cast).
- **Fewer host round trips in the layer-major prefill** (all byte-exact copies or the same kernels on the same data):
  - `LUCE_DS4_ASYNC_BAND_COPY=1`, `LUCE_DS4_ASYNC_HC=1`: the residual copies and hyper-connection graphs are queued
    on the R9700 stream instead of each ending in a blocking sync, and the staggered pre-mix coefficients stay on
    the device instead of a download and re-upload per sub-block.
  - `LUCE_DS4_ENGRAM_DEVICE=1`: the Engram update runs in place on the device residual (no host copy of it).
  - `LUCE_DS4_ENGRAM_MAX_TOKENS=1920`: one Engram projection per 1,920-row part instead of eight 256-row ones, so
    the F16 weight is widened to F32 once per part. Each token's products and F32 sums are unchanged.
  - `LUCE_DS4_EMBED_ONCE=1`: a band's embeddings are uploaded once and copied into the hyper-connection streams on
    the device, instead of uploading four identical copies over PCIe.
  - `LUCE_H2D_KERNEL_MAX=8388608`: small host-to-device uploads go through pinned staging and a copy kernel.
- **Prompts up to 4,224 tokens prefill as one band** (server change on this branch). Before, a 4,100-token prompt
  ran as a full band plus a short one, and each band costs about the same fixed time, so it took about 5.2 s.
- **Image conversations reuse the prefix cache** (server change on this branch). Before, once an image was in the
  history, every request rebuilt the whole context on the slow image path (about 23 s per turn at 9K tokens). Now a
  turn prefills only its new tokens. The cache key includes a hash of each image's bytes, so a conversation with a
  different image never reuses the other's cache past that image.
- **Only the image itself runs on the image path** (server change on this branch). Before, any prefill containing
  an image ran entirely on the image path, in chunks of at most 1,024 tokens that each go through all 40 layers
  before the next starts (about 400 tok/s). Now the text before and after each image runs on the layer-major path
  and only the image's own tokens run on the image path. Image prompts still send every row through all 40 layers
  (bounded replay stays off, as in stock Lucebox), so this text runs at about 550 tok/s, not the 1,100 of a text
  prompt. `LUCE_DS4_IMAGE_SPLIT_PREFILL=0` restores the old behaviour.

None of these changes alters what is computed. The only effect is that sums are taken in a different order (FP32),
the same as any change to the hot/cold split or to where prefill bands start. The 128-token greedy reply on a fresh
server (step 6) is identical to the baseline.

## Hardware and software

- Ryzen AI Max+ PRO 495 (gfx1151, 192 GB) + Radeon AI PRO R9700 (gfx1201, 32 GB) on PCIe Gen3 x4
- GTT raised to 170 GiB: `options ttm pages_limit=44564480` in `/etc/modprobe.d/ttm.conf` (needs a reboot).
  All 15,360 experts are resident (R9700 + APU); nothing streams from the SSD.
- ROCm 10.2 container (`rocm/dev-ubuntu-26.04:10.2.0-full`), Docker
- Lucebox at `01d9030f` plus the commits on this branch (`ds41-gorgon-exact` at github.com/akshayv/lucebox)
- About 390 GB free disk for the model

## 1. Download the model (~389 GB)

Hugging Face repo `Lucebox/DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF`. The model and drafter at revision
`ba58445f0818edfc69e680390bc9b4873af8a621`; the vision projector (970 MB, only needed for image input) from `main`:

```bash
REV=ba58445f0818edfc69e680390bc9b4873af8a621
HF=https://huggingface.co/Lucebox/DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF/resolve
mkdir -p models/luce_ds41
for f in DeepSeek-V4.1-Flash-1017-ROCMFP2S-IM1017.gguf DeepSeek-V4.1-Flash-1017-DSpark-draft-Q2K-Q4K.gguf; do
  aria2c -c -x 16 -s 16 -k 64M -d models/luce_ds41 -o "$f" "$HF/$REV/$f"
done
aria2c -c -x 16 -s 16 -d models/luce_ds41 -o DeepSeek-V4.1-Flash-1017-mmproj-BF16.gguf \
  "$HF/main/DeepSeek-V4.1-Flash-1017-mmproj-BF16.gguf"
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

If you built the image from an earlier version of this recipe, `git -C lucebox pull` and rebuild: the 4K and image
cache fixes are in the server.

## 3. Get the benchmark text

The prompts are the first characters of llama.cpp's `src/` folder at a fixed commit:

```bash
git init -q llama.cpp && git -C llama.cpp fetch -q --depth 1 https://github.com/ggml-org/llama.cpp.git \
  82dd9704742e8514088914b61d61fbcd35d599ee && git -C llama.cpp checkout -q FETCH_HEAD
```

## 4. Start the server

Run from the folder that holds `models/`, `lucebox/` and `llama.cpp/`.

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
    --host 127.0.0.1 --port 8216 --profile ds41-r9700-gorgon --max-ctx 131072 --chunk 4096 \
    --ds4-expert-placement /ds41/placement_r9700_gorgon192_calib.json \
    --ds4-router-bias /ds41/router_bias_lucebox_40x384_f32.bin \
    --draft /models/luce_ds41/DeepSeek-V4.1-Flash-1017-DSpark-draft-Q2K-Q4K.gguf \
    --mmproj /models/luce_ds41/DeepSeek-V4.1-Flash-1017-mmproj-BF16.gguf
until curl -sf http://127.0.0.1:8216/v1/models >/dev/null; do sleep 5; done
```

> **Image input: `--mmproj`.** The last flag loads the vision projector, which is what lets the server accept
> images (OpenAI-style `image_url` parts in a message). It is the only difference between the text-only and the
> vision setup. Leave it out for text only: without it the server rejects image requests, and long text prompts
> prefill faster (17K at `--max-ctx 65536`: about 1,500 tok/s instead of about 1,180), because the projector takes
> about 3 GB of R9700 memory (0.9 GB of weights plus 2 GB reserved for encoding images) and with it loaded, prompts
> longer than one band prefill in 1,024-token chunks. At the same `--max-ctx`, prompts up to 4,224 tokens and decode
> run at the same speed either way.

- `drop_caches` first: the model loads through the page cache, and without the drop the APU can run out of GTT.
- `LUCE_EXPERT_BUDGET_MB=12000` caps the R9700 expert pool at 1,120 experts (28 per layer), leaving room for the
  prefill buffers. It is the largest single setting: a lower budget frees R9700 memory but slows long prompts.
- `--ds4-router-bias` is part of the model, not a tuning setting: leaving it out changes routing.
- `--draft` loads the DSpark drafter, which gives the 61–71 tok/s decode (speculative decoding).
- `LUCE_MIX_WMMA_BN=64` sets the cold-expert kernel's tile width on the APU. It changes no math.
- `--max-ctx 131072` sizes the KV cache and prefill buffers on the R9700 up front, and covers agent sessions of up
  to 128K tokens. A smaller value leaves more room for prefill: with vision, `--max-ctx 65536` measured 4,100-token
  prompts at 1,240–1,270 tok/s (about 8% faster) and 17K the same. `--max-ctx 204800` does not fit with vision and
  the drafter: the R9700 runs out of memory, only 360 experts are placed on it and the drafter fails to load.
  Without vision, `--max-ctx 262144` cut the prefill band cap from 3,840 rows to 1,344.
- The router-bias file and placement are mounted from the checkout because `.dockerignore` leaves `.bin` files out.
- The load log shows `a prompt of up to 4224 tokens prefills as one band` and `batched prefill chunk 4096 -> 2176`
  (vision at 128K) or `-> 3840` (text only at 64K). Loading takes about 80 seconds.

Do not add these; each was measured slower or unsafe here:

- `LUCE_DS4_LONG_CONTEXT_CHUNK=2048`: halves the chunk for prompts past 4,096 tokens. The profile default is 4,096.
- `LUCE_DS4_PREFILL_PIPELINE`: leave it unset; the profile already sets 2.
- `--paged-attention --max-concurrency N`: concurrent serving runs without the drafter, without this recipe's
  prefill path and without the image cache. Without it, requests sent at the same time are served one after the
  other, with or without vision: with two 4,100-token requests, both prefill at about 1,240 tok/s, and the second
  waits for the first (3.3 s and 8.0 s to first token).
- `LUCE_DS4_SHORT_PROMPT_ROWS=5120` is for text only: it extends the one-band prompt to 5,248 tokens (5,200 tokens at
  1,160–1,310 tok/s instead of about 850). 5,376 ran out of R9700 memory, and with `--mmproj` it is untested.

## 5. Benchmark

```bash
python3 lucebox/bench/ds41/ds41_bench.py --src llama.cpp/src --chars 14950   # about 4,100 tokens
python3 lucebox/bench/ds41/ds41_bench.py --src llama.cpp/src                 # about 17,000 tokens
python3 lucebox/bench/ds41/ds41_image_cache_test.py --src llama.cpp/src      # image conversation (needs --mmproj)
```

Each `ds41_bench.py` run sends a warm-up request (about 3,300 tokens), then one request with a unique first line,
so nothing comes from the prefix cache. It prints e.g. `in=17009 ttft=12.21s prefill=1392 tok/s decode=67.7 tok/s`.
Prefill is prompt tokens divided by time to first token, measured on the client. Decode is the rate over the next
31 tokens, with speculative decoding from the drafter.

`ds41_image_cache_test.py` sends a 9K-token code prompt, then a turn with a chart screenshot, two text follow-ups,
and the same follow-up with a different screenshot, then a new conversation that opens with the screenshot followed
by the code. Expect about 9.7 s, 2.8 s, 1.1 s, 0.7 s, 3.5 s and 17 s to first token; the server log's
`chat CACHE ... prefix_len=` lines show how much each turn reused.

What still varies:

- A new conversation with an image prefills its text at about 550 tok/s (every row through all 40 layers, as image
  prompts always have); only later turns reuse the cache.
- Long prompts prefilled from scratch hold about 1,100 tok/s up to 86K tokens (measured); beyond that is not
  measured.

## 6. Check the output is unchanged

Start the server from step 4 without the `--mmproj` line, and send this as the **first request**:

```bash
python3 lucebox/bench/ds41/ds41_bench.py --src llama.cpp/src --greedy > exact.txt
```

Then restart the server as stock Lucebox (step 4 without any of the `LUCE_MOE_*`/`LUCE_DS4_*`/`LUCE_H2D_*`
variables, and with
`--ds4-expert-placement /ds41/placement_r9700_gorgon192_baseline.json`, which is the upstream
`placement_lucebox.json` with its SSD-streamed experts made APU-resident). Run the same command first again, into
`baseline.txt`. The two files are identical. Running step 5 on that server gives the baseline numbers.

Why first: after earlier requests the prefix cache restores the shared opening tokens ("Session"), so prefill
starts at position 2 and every chunk boundary moves; a repeated prompt decodes from a restored snapshot instead.
Both change FP summation order the same way the placement does. In our runs, the calibrated placement flipped one near-tie token (around output token 60) under some request
histories. Started from the same state, the two configs agree.

## Regenerating the placement

The placement comes from routing counts on public text that is not the benchmark prompt: stable-diffusion.cpp at
`e637c7b` and Lucebox at `01d9030f`. Start the server with `-e LUCE_DS4_ROUTE_COUNTS=/routes/calib.csv` and a
writable `-v $PWD/routes:/routes`, then:

```bash
git clone https://github.com/leejet/stable-diffusion.cpp.git && git -C stable-diffusion.cpp checkout e637c7b
git clone https://github.com/Luce-Org/lucebox.git lucebox-01d9030f && git -C lucebox-01d9030f checkout 01d9030f
python3 lucebox/bench/ds41/ds41_calib.py --sd stable-diffusion.cpp --lucebox lucebox-01d9030f
python3 lucebox/bench/ds41/ds41_placement.py routes/calib.csv placement.json --min 8
```

The placement takes the 1,120 most-routed (layer, expert) pairs, with at least 8 per layer. Route counts can differ
slightly from run to run, so a regenerated file may differ from the committed one by a few experts.

# DeepSeek V4.1 Flash: 17K-token prefill on Ryzen AI Max+ 395/495 (192 GB) + Radeon AI PRO R9700

This recipe reproduces about **1,480–1,570 tok/s prefill** on a 17,000-token prompt (about one run in four lands
near 1,380) and **61–71 tok/s decode** for DeepSeek V4.1 Flash. Stock Lucebox on the same machine gives 1,250–1,285 tok/s prefill and 61–68 tok/s decode.
All model math is unchanged: weights, activations, routing and router bias are the same as stock Lucebox.
Only placement and scheduling differ:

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

None of these changes alters what is computed. The only effect is that the hot and cold expert outputs are summed in a
different order (FP32), the same as any change to the hot/cold split. The 128-token greedy reply on a fresh
server (step 6) is identical to the baseline.

## Hardware and software

- Ryzen AI Max+ PRO 495 (gfx1151, 192 GB) + Radeon AI PRO R9700 (gfx1201, 32 GB) on PCIe Gen3 x4
- GTT raised to 170 GiB: `options ttm pages_limit=44564480` in `/etc/modprobe.d/ttm.conf` (needs a reboot).
  All 15,360 experts are resident (R9700 + APU); nothing streams from the SSD.
- ROCm 10.2 container (`rocm/dev-ubuntu-26.04:10.2.0-full`), Docker
- Lucebox at `01d9030f` plus the commit on this branch (`ds41-gorgon-exact` at github.com/akshayv/lucebox)
- About 390 GB free disk for the model

## 1. Download the model (~388 GB)

Hugging Face repo `Lucebox/DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF`, revision `ba58445f0818edfc69e680390bc9b4873af8a621`:

```bash
REV=ba58445f0818edfc69e680390bc9b4873af8a621
mkdir -p models/luce_ds41
for f in DeepSeek-V4.1-Flash-1017-ROCMFP2S-IM1017.gguf DeepSeek-V4.1-Flash-1017-DSpark-draft-Q2K-Q4K.gguf; do
  aria2c -c -x 16 -s 16 -k 64M -d models/luce_ds41 -o "$f" \
    "https://huggingface.co/Lucebox/DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF/resolve/$REV/$f"
done
cd models/luce_ds41 && sha256sum -c - <<'EOF'
c03003320f143ec88a4bec0b98afd097921281410e7b0964396a024e392ffb92  DeepSeek-V4.1-Flash-1017-ROCMFP2S-IM1017.gguf
fa71f5455ec1405dac5fb6938b5af5102c9724ac50fcacf8ad5dd1aed367edaa  DeepSeek-V4.1-Flash-1017-DSpark-draft-Q2K-Q4K.gguf
EOF
cd ../..
```

## 2. Build the image

```bash
git clone -b ds41-gorgon-exact https://github.com/akshayv/lucebox.git
sudo docker build -f lucebox/Dockerfile.rocm10.2 -t lucebox-ds41 lucebox
```

## 3. Get the benchmark text

The prompt is the first 56,000 characters of llama.cpp's `src/` folder at a fixed commit:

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
  -e LUCE_DS4_SHORT_PROMPT_ROWS=5120 \
  -v $PWD/models:/models:ro -v $PWD/lucebox/server/share/deepseek41:/ds41:ro \
  lucebox-ds41 \
  /src/server/build/luce_server /models/luce_ds41/DeepSeek-V4.1-Flash-1017-ROCMFP2S-IM1017.gguf \
    --host 127.0.0.1 --port 8216 --profile ds41-r9700-gorgon --max-ctx 65536 --chunk 4096 \
    --ds4-expert-placement /ds41/placement_r9700_gorgon192_calib.json \
    --ds4-router-bias /ds41/router_bias_lucebox_40x384_f32.bin \
    --draft /models/luce_ds41/DeepSeek-V4.1-Flash-1017-DSpark-draft-Q2K-Q4K.gguf
until curl -sf http://127.0.0.1:8216/v1/models >/dev/null; do sleep 5; done
```

- `drop_caches` first: the model loads through the page cache, and without the drop the APU can run out of GTT.
- `LUCE_EXPERT_BUDGET_MB=12000` caps the R9700 expert pool at 1,120 experts (28 per layer), leaving room for the
  64K prefill buffers.
- `LUCE_MIX_WMMA_BN=64` sets the cold-expert kernel's tile width on the APU. It changes no math.
- `LUCE_DS4_SHORT_PROMPT_ROWS=5120` lets a prompt of up to 5,248 tokens prefill as one band instead of a 3,840-row
  band plus a short one. Each band costs about the same fixed time whatever its size, so a 4,100-token prompt goes
  from about 790 to about 1,250 tok/s and a 5,200-token one from about 850 to 1,160–1,310. Without it the server
  allows one band of up to `--chunk` rows (4,096). 5,120 is measured for this command (64K context, 12,000 MiB
  budget): 5,376 ran out of R9700 memory on the second request. Re-measure it before using it with a larger
  `--max-ctx`, vision or a bigger expert budget. Long prompts are unaffected.
- The router-bias file and placement are mounted from the checkout because `.dockerignore` leaves `.bin` files out.
- Loading takes about 80 seconds.

## 5. Benchmark

```bash
python3 lucebox/bench/ds41/ds41_bench.py --src llama.cpp/src
python3 lucebox/bench/ds41/ds41_bench.py --src llama.cpp/src
```

Each run sends a warm-up request (about 3,300 tokens), then one 17,000-token request with a unique first line, so
nothing comes from the prefix cache. It prints e.g. `in=17009 ttft=12.21s prefill=1392 tok/s decode=67.7 tok/s`.
Prefill is prompt tokens divided by time to first token, measured on the client. Decode is the rate over the next
31 tokens, with speculative decoding from the drafter.

## 6. Check the output is unchanged

Send this as the **first request** after the server starts:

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

# Basalt on Ampere (RTX 30 series, sm_86)

This branch builds Basalt for RTX 30-series cards (compute capability 8.6) and runs Qwen4-35B-A3B on a single
RTX 3060 12 GB with 16 GB of system RAM. It is based on Basalt v0.7.1. Only the `qwen4exp` model family is tested.

## Changes

* **sm_86 build.** `CMAKE_CUDA_ARCHITECTURES=86` is accepted and defines `BASALT_AMPERE`. The Blackwell-only libraries
  (FP4/FP8/MXFP8/INT8/Q8 prefill, TMA GEMMs, window GEMM) are built as `compute_120a` PTX only and report
  "not available" on sm_86, so the engine picks its portable kernels. Cluster kernels (GDN recurrence, hyper-connection
  down projection) get two-kernel versions with the same sums in the same order. TMA and bulk-prefetch instructions are
  guarded below sm_90, FP8 MMA below sm_89.
* **Shared n-gram table.** `convert.py --ple-external` leaves `per_layer_token_embd.weight` (11.5 GB) out of the pack;
  the engine reads it from any GGUF that holds it with `--ple-gguf FILE`. Several packs can share one table.
* **MTP drafter for Qwen4-35B-A3B.** `mtp_fetch.py --repo Qwen/Qwen4-35B-A3B` fetches only the `mtp.*` tensors, and the
  converter reads the drafter's widths from them.
* **EXL3 packs of Qwen4-35B-A3B.** The EXL3 converter uses the checkpoint's GDN widths and accepts a GGUF-made base pack.
* **Prompt cache.** `basalt serve` remembers recent prompts. When a new prompt shares a prefix with one of them that ends
  before its system prompt does, the cache root is placed there, so a new chat with a changing system-prompt tail
  re-reads only what changed.

## Build

CUDA 13.0, CMake and Ninja:

```
cmake -S . -B build86 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 -DBASALT_MODELS=qwen4exp
ninja -C build86 basalt
```

## Making a pack

1. MTP tensors from the BF16 checkpoint (HTTP range reads, no full download):

   ```
   python tools/convert/mtp_fetch.py fetch --repo Qwen/Qwen4-35B-A3B --out qwen4-mtp
   ```

2. A base pack from a GGUF, with the drafter:

   ```
   python tools/convert/convert.py --gguf Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --no-vision \
       --mtp-source qwen4-mtp --draft-vocab data/draft-vocab/qwen4-mtp.txt --out qwen4-iq4xs-mtp.basalt
   ```

3. An EXL3 pack on top of it (experts and dense weights from the EXL3 quant, the rest from the base pack):

   ```
   python tools/convert/convert.py --sections-from qwen4-iq4xs-mtp.basalt --exl3 <exl3-model-dir> \
       --out qwen4-exl3-mtp.basalt
   ```

## Serving

```
{ "version": 2,
  "models": [{ "model": "qwen4-exl3-mtp.basalt", "alias": "qwen4" }],
  "engine": { "ple-gguf": "Qwen4-35B-A3B-PLE.gguf", "kv": "q4_0", "max-context": 262144,
              "drafter": "mtp", "spec": 3, "resident-experts": true, "max-running": 2 },
  "server": { "port": 8002 } }
```

`q4_0` KV is the fastest choice on a 12 GB card: the smaller cache leaves more VRAM for experts.

## Results (RTX 3060 12 GB, PCIe x4, 16 GB RAM, q4_0 KV, 256K context)

| EXL3 pack | Short chat | 119K prompt: read / decode | 250K prompt: read / decode |
|---|---|---|---|
| 3.17 bpw | 80-90 tok/s | 1,820 / 58 tok/s | 979 / 37 tok/s |
| 3.25 bpw | 75 tok/s | 1,640 / 47 tok/s | 802 / 28 tok/s |

In agent use (3.25 bpw), decode runs at 67-88 tok/s with 30-60K tokens of context, 70-75 tok/s at about 110K and
44-58 tok/s at 150-196K. About 6.5-7.8 GB of experts stay in VRAM and 5 GB in pinned RAM; the rest is read from the pack.
GGUF packs also run, but their prompt kernels are several times slower on sm_86 than the EXL3 ones.

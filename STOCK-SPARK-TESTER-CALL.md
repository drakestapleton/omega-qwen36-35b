# Stock DGX Spark Tester Call — Zero-CUDA Qwen 3.6 35B-A3B (`q36-serve`)

## What This Unlocks for You

If you own an **NVIDIA DGX Spark (GB10)**, you normally have to pull a multi-gigabyte PyTorch + CUDA container and wait 5–6 minutes per launch just to serve Qwen 3.6 35B-A3B.

With this pinned release, you download **one ~936 KB static Linux AArch64 binary** (`q36-serve`, `ldd: not a dynamic executable`) with **zero CUDA toolkit, zero PyTorch, zero Python, and zero `libc`**, point it at your local `Qwen3.6-35B-A3B-FP8` directory, and get an OpenAI-compatible API (`/health`, `/v1/models`, `/v1/chat/completions`, `128K` context) in roughly **one minute from cold page cache** (~22 s warm).

> **Honest driver disclosure:** "Zero CUDA" means zero CUDA userspace (`libcuda.so.1`, cuBLAS, cuDNN, toolkit). On stock Ubuntu/NVIDIA DGX OS, the binary opens `/dev/nvidiactl`, `/dev/nvidia0`, and `/dev/nvidia-uvm` using your existing stock NVIDIA open kernel modules (e.g., `580.173.02`) and NVIDIA's signed GSP firmware. You do **not** need any custom kernel module or bootloader change.

## Why We Need One Outside Stock-Spark Receipt

All benchmarks in [`README.md`](README.md) were measured on one development DGX Spark, and the Sovereign Intelligence project leaves the **second-Spark / stock-Spark** column marked **`NOT_RUN`** until an independent Spark owner runs the pinned binary and reports back. **We will publish your receipt verbatim in [`evidence/external-stock-spark/`](evidence/external-stock-spark/README.md) whatever it says (`PASS`, `FAIL`, or `PARTIAL`).**

---

## 3-Step Verification Runbook (~3 minutes)

### 1. Download and verify the pinned release bundle

```sh
curl -fLO https://github.com/drakestapleton/omega-qwen36-35b/releases/download/v0.1.0-stock-spark-pinned/omega-qwen36-35b-aarch64-linux-c30af19e9856.tar.gz
curl -fLO https://github.com/drakestapleton/omega-qwen36-35b/releases/download/v0.1.0-stock-spark-pinned/SHA256SUMS-q36.txt

grep 'omega-qwen36-35b-aarch64-linux-c30af19e9856.tar.gz' SHA256SUMS-q36.txt | sha256sum -c -
tar -xzf omega-qwen36-35b-aarch64-linux-c30af19e9856.tar.gz
(cd omega-qwen36-35b-aarch64-linux-c30af19e9856 && sha256sum -c SHA256SUMS.txt)
```

Expected pinned `q36-serve` SHA-256 (`omega-mv@c30af19e98561037e8cb1445035fef948951699a`):
`e9664f06097af1f445f7fb0d4fb66a69add33d9174a14f26de43cb953b1d579c` (`958,364` bytes).

### 2. Clone the verifier script and run it against your local 35B FP8 weights

```sh
git clone https://interplane.io/drakestapleton/omega-qwen36-35b.git
cd omega-qwen36-35b

sh scripts/stock-spark-verify.sh \
  --model-dir /path/to/qwen3.6-35b-a3b-fp8 \
  --bin-dir ../omega-qwen36-35b-aarch64-linux-c30af19e9856 \
  --port 18192 \
  --out-dir ./my-stock-spark-receipt
```

This checks `ldd` static linkage, checks `q36-serve` SHA-256, times cold/warm startup to `/health` HTTP 200, runs factual + 256-token prose OpenAI completions, captures NVRM Xid delta (when `dmesg` is readable), stops the server cleanly on exit, and strips `$HOME` / `$USER` / hostnames from `./my-stock-spark-receipt/`.

### 3. Send back your receipt

Send `my-stock-spark-receipt/receipt.md`, `receipt.json`, `raw.log`, and `SHA256SUMS.txt` (via PR/issue or email to `drake@aienos.com`). Every valid receipt is committed verbatim to `evidence/external-stock-spark/`, pass or fail.

---

## Ready-to-Send Recruitment Post (Copy & Paste)

> Looking for **1 DGX Spark owner** to test a **936 KB static zero-CUDA OpenAI API server** for **Qwen 3.6 35B-A3B** (`q36-serve`, built from pinned `omega-mv@c30af19e9856`).
>
> - **No CUDA toolkit, no PyTorch, no Python, no `libc`** (`ldd: not a dynamic executable`), runs over your stock NVIDIA open kernel modules (`580.x`).
> - **~1 minute cold load** (~22 s warm), 128K context, OpenAI `/v1/chat/completions`.
> - Takes ~3 minutes to run our one-command verifier (`scripts/stock-spark-verify.sh`) and generates a sanitized receipt.
> - **Deal:** We will publish your receipt verbatim in the repo — `PASS`, `FAIL`, or `PARTIAL` — to close our open `NOT_RUN` second-Spark row.
>
> Release & 3-step instructions: `https://github.com/drakestapleton/omega-qwen36-35b/releases/tag/v0.1.0-stock-spark-pinned`

# Salmon C++20 UCI Engine (`salmon-uci`)

A lightweight, high-throughput C++20 UCI + batched PUCT engine for **Salmon v1.0** (`67.5M` Chessformer), engineered for single-GPU consumer cards such as the **NVIDIA RTX 3070 (8 GB)**.

### Key Features
- **Zero Retraining Required**: Uses the exact trained `checkpoints/v1.0-salmon` weights exported via `scripts/export_onnx.py` (`max|win_prob diff| = 0.000000`, `max|policy_logits diff| = 0.000011` vs. PyTorch).
- **Bitboard Move Generation**: Uses vendored MIT-licensed [`Disservin/chess-library`](https://github.com/Disservin/chess-library) (`third_party/chess.hpp`) with 100% bit-exact encoding parity verified against Python `salmon/encoding.py`.
- **Two GPU Backends**:
  1. **ONNX Runtime (`--onnx`)** with CUDA Execution Provider (`--cuda`) or TensorRT Execution Provider (`--trt-ep`) — fastest setup on Linux & Windows.
  2. **Native TensorRT (`--trt`)** loading a pre-compiled FP16/INT8 `.engine` file via `trtexec` — maximum throughput (~3,500–5,500+ nodes/sec on an RTX 3070, < 0.6 GB VRAM).
- **Search Upgrades over Python Engine**:
  - **Subtree reuse** across consecutive moves (`ReuseTree`),
  - **64-bit Zobrist transposition cache** (zero FEN string allocation),
  - **Corrected First-Play Urgency (FPU)** + AlphaZero/Lc0 logarithmic `c_puct` + wave batching (`BatchSize=16..32` on GPU),
  - **WDL contempt** (`Contempt` UCI spin option using Salmon's 3-way WDL head),
  - **Single-batch 1-Ply Top-K Rerank** (`Nodes=1`, `RerankTopK=6` → ~3 ms/move at 2750 SF19 Elo),
  - Full UCI time management (`go wtime btime winc binc`, `go movetime`, `go nodes`, `stop`).

---

## Step 1: Export `v1.0-salmon` to ONNX (Zero Retraining)

From the repo root (`Salmon/`):
```bash
pip install onnx onnxruntime
python scripts/export_onnx.py --ckpt checkpoints/v1.0-salmon --out salmon_v1.onnx
```
This exports a TensorRT-safe opset-17 ONNX model (`squares[B,64]`, `meta_bits[B,5]`, `ep_plane[B,64,1]` → `policy_logits[B,1880]`, `win_prob[B]`, `wdl_probs[B,3]`) with zero `BitwiseAnd`/`OneHot`/custom SDPA ops, and verifies parity against PyTorch.

---

## Step 2A: Build with ONNX Runtime CUDA / TensorRT EP (Recommended Quickstart)

Download the official signed **Microsoft ONNX Runtime GPU** NuGet package (a standard ZIP containing `build/native/include/` and `runtimes/*/native/`) and extract it to `$ORT_ROOT`:

### Linux (Makefile or CMake, RTX 3070 CUDA/TensorRT)
```bash
# 1. Fetch official Microsoft ONNX Runtime GPU C++ SDK (CUDA 12 / TensorRT)
mkdir -p ort_gpu/include ort_gpu/lib
curl -fL "https://www.nuget.org/api/v2/package/Microsoft.ML.OnnxRuntime.Gpu.Linux/1.22.0" -o ort_gpu.zip
python -c "
import zipfile, pathlib
with zipfile.ZipFile('ort_gpu.zip') as z:
    for n in z.namelist():
        if n.startswith('build/native/include/') and n.endswith('.h'):
            pathlib.Path('ort_gpu/include', pathlib.Path(n).name).write_bytes(z.read(n))
        elif n.startswith('runtimes/linux-x64/native/') and not n.endswith('/'):
            pathlib.Path('ort_gpu/lib', pathlib.Path(n).name).write_bytes(z.read(n))
"
ln -sf libonnxruntime.so ort_gpu/lib/libonnxruntime.so.1

# 2. Build salmon-uci (Makefile or CMake)
cd cpp
make ORT_ROOT="$(pwd)/../ort_gpu"
# Or with CMake:
cmake -B build -DCMAKE_BUILD_TYPE=Release -DSALMON_ENABLE_ORT=ON -DORT_ROOT="$(pwd)/../ort_gpu"
cmake --build build -j
```

### Windows (Visual Studio / PowerShell on RTX 3070)
```powershell
# 1. Fetch official Microsoft ONNX Runtime GPU C++ SDK
Invoke-WebRequest "https://www.nuget.org/api/v2/package/Microsoft.ML.OnnxRuntime.Gpu.Windows/1.22.0" -OutFile ort_gpu.zip
Expand-Archive ort_gpu.zip -DestinationPath ort_gpu_pkg -Force
New-Item -ItemType Directory -Force ort_gpu\include, ort_gpu\lib | Out-Null
Copy-Item ort_gpu_pkg\build\native\include\*.h ort_gpu\include\
Copy-Item ort_gpu_pkg\runtimes\win-x64\native\* ort_gpu\lib\

# 2. Build salmon-uci
cd cpp
cmake -B build -DSALMON_ENABLE_ORT=ON -DORT_ROOT="$PWD\..\ort_gpu"
cmake --build build --config Release
Copy-Item ..\ort_gpu\lib\*.dll build\Release\
```

### Run on RTX 3070
```bash
# CUDA Execution Provider (fast start, ~2,000-3,500 nps on RTX 3070):
./salmon-uci --onnx ../salmon_v1.onnx --cuda --nodes 800 --batch-size 24

# TensorRT FP16 Execution Provider (first start caches ./trt_cache engine, ~3,500-5,500 nps):
./salmon-uci --onnx ../salmon_v1.onnx --trt-ep --nodes 1600 --batch-size 32

# Ultrafast 1-Ply Top-6 Rerank (~3 ms/move, 2750 SF19 Elo):
./salmon-uci --onnx ../salmon_v1.onnx --cuda --nodes 1 --rerank 6
```

---

## Step 2B: Native TensorRT FP16 `.engine` (Maximum RTX 3070 Speed)

Compile the FP16 TensorRT plan once on your RTX 3070 (takes ~60 seconds):
```bash
trtexec \
  --onnx=salmon_v1.onnx \
  --saveEngine=salmon_v1_fp16.engine \
  --fp16 \
  --minShapes=squares:1x64,meta_bits:1x5,ep_plane:1x64x1 \
  --optShapes=squares:32x64,meta_bits:32x5,ep_plane:32x64x1 \
  --maxShapes=squares:64x64,meta_bits:64x5,ep_plane:64x64x1
```
Build `salmon-uci` with native TensorRT:
```bash
cd cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release -DSALMON_ENABLE_ORT=OFF -DSALMON_ENABLE_TRT=ON -DTENSORRT_ROOT=/path/to/TensorRT
cmake --build build -j
./build/salmon-uci --trt ../salmon_v1_fp16.engine --nodes 1600 --batch-size 32
```

---

## Step 3: Benchmark vs. Stockfish 19 with `cutechess-cli`

Example 100-game 3+2 blitz or fixed-node match on your RTX 3070:
```bash
cutechess-cli \
  -engine name="Salmon-v1.0-1600" cmd=./cpp/salmon-uci arg="--onnx" arg="salmon_v1.onnx" arg="--trt-ep" arg="--nodes" arg="1600" arg="--batch-size" arg="32" \
  -engine name="SF19-3000" cmd=stockfish option.UCI_LimitStrength=true option.UCI_Elo=3000 option.Threads=4 \
  -each proto=uci tc=inf \
  -openings file=openings.pgn format=pgn order=random plies=8 \
  -repeat -games 100 -pgnout salmon_vs_sf3000.pgn
```

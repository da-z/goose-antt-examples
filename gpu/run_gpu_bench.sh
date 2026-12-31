#!/usr/bin/env bash
# Reproducible AnTT-Verified Goose GPU (Vulkan 1.4 SPIR-V) vs CUDA 13.5 benchmark suite.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GOOSE="${GOOSE_BIN:-$([ -x "$ROOT/bin/goose" ] && echo "$ROOT/bin/goose" || echo goose)}"
BIN="${TMPDIR:-/tmp}/goose-gpu-bin"
mkdir -p "$BIN"
trap 'rm -rf "$BIN"' EXIT

echo "=== 1. Compiling idiomatic Goose GPU kernels + AnTT-verified cores ==="
(cd "$ROOT" && \
    ./upstream/goose-antt/bin/goose-antt compile-gpu gpu/epi_seir_kernels.goose gpu/epi_seir_shaders.goose examples/epi_seir && \
    ./upstream/goose-antt/bin/goose-antt compile-gpu gpu/hh_kernels.goose gpu/hh_shaders.goose examples/hodgkin_huxley && \
    ./upstream/goose-antt/bin/goose-antt compile-gpu gpu/qchem_kernels.goose gpu/qchem_shaders.goose examples/quantum_chem && \
    ./upstream/goose-antt/bin/goose-antt compile-gpu gpu/mri_cs_kernels.goose gpu/mri_cs_shaders.goose examples/mri_cs && \
    ./upstream/goose-antt/bin/goose-antt compile-gpu gpu/cryo_em_kernels.goose gpu/cryo_em_shaders.goose examples/cryo_em && \
    ./upstream/goose-antt/bin/goose-antt compile-gpu gpu/protein_evo_kernels.goose gpu/protein_evo_shaders.goose examples/protein_evo && \
    ./upstream/goose-antt/bin/goose-antt compile-gpu gpu/protein_evo_tc_kernels.goose gpu/protein_evo_tc_shaders.goose examples/protein_evo && \
    ./upstream/goose-antt/bin/goose-antt compile-gpu gpu/flash_attn_kernels.goose gpu/flash_attn_shaders.goose examples/flash_attn && \
    ./upstream/goose-antt/bin/goose-antt compile-gpu gpu/flash_attn_tc_kernels.goose gpu/flash_attn_tc_shaders.goose examples/flash_attn && \
    ./upstream/goose-antt/bin/goose-antt compile-gpu gpu/rkl2_sts_kernels.goose gpu/rkl2_sts_shaders.goose examples/rkl2_sts && \
    ./upstream/goose-antt/bin/goose-antt compile-gpu gpu/cryo_bnb_kernels.goose gpu/cryo_bnb_shaders.goose examples/cryo_bnb && \
    ./upstream/goose-antt/bin/goose-antt compile-gpu gpu/sparse_flash_kernels.goose gpu/sparse_flash_shaders.goose examples/sparse_flash && \
    ./upstream/goose-antt/bin/goose-antt compile-gpu gpu/fmm_nbody_kernels.goose gpu/fmm_nbody_shaders.goose examples/fmm_nbody && \
    ./upstream/goose-antt/bin/goose-antt compile-gpu gpu/multigrid_3d_kernels.goose gpu/multigrid_3d_shaders.goose examples/multigrid_3d && \
    ./upstream/goose-antt/bin/goose-antt compile-gpu gpu/lowrank_evo_kernels.goose gpu/lowrank_evo_shaders.goose examples/lowrank_evo && \
    ./upstream/goose-antt/bin/goose-antt compile-gpu gpu/climate_gcm_kernels.goose gpu/climate_gcm_shaders.goose examples/climate_gcm && \
    ./upstream/goose-antt/bin/goose-antt compile-gpu gpu/sinkhorn_ot_kernels.goose gpu/sinkhorn_ot_shaders.goose examples/sinkhorn_ot && \
    ./upstream/goose-antt/bin/goose-antt compile-gpu gpu/ssm_hyena_kernels.goose gpu/ssm_hyena_shaders.goose examples/ssm_hyena && \
    ./upstream/goose-antt/bin/goose-antt compile-gpu gpu/cheb_quantum_kernels.goose gpu/cheb_quantum_shaders.goose examples/cheb_quantum && \
    ./upstream/goose-antt/bin/goose-antt compile-gpu gpu/pq_ann_kernels.goose gpu/pq_ann_shaders.goose examples/pq_ann && \
    ./upstream/goose-antt/bin/goose-antt compile-gpu gpu/var_poisson_cg_kernels.goose gpu/var_poisson_cg_shaders.goose examples/var_poisson_cg && \
    ./upstream/goose-antt/bin/goose-antt compile-gpu gpu/nystrom_gp_kernels.goose gpu/nystrom_gp_shaders.goose examples/nystrom_gp && \
    ./upstream/goose-antt/bin/goose-antt compile-gpu gpu/edt_3d_kernels.goose gpu/edt_3d_shaders.goose examples/edt_3d && \
    ./upstream/goose-antt/bin/goose-antt compile-gpu gpu/ppr_push_kernels.goose gpu/ppr_push_shaders.goose examples/ppr_push && \
    ./upstream/goose-antt/bin/goose-antt compile-gpu gpu/mla_attn_kernels.goose gpu/mla_attn_shaders.goose examples/mla_attn && \
    ./upstream/goose-antt/bin/goose-antt compile-gpu gpu/moe_fused_kernels.goose gpu/moe_fused_shaders.goose examples/moe_fused && \
    ./upstream/goose-antt/bin/goose-antt compile-gpu gpu/moe_fused_tc_kernels.goose gpu/moe_fused_tc_shaders.goose examples/moe_fused && \
    ./upstream/goose-antt/bin/goose-antt compile-gpu gpu/int4_gemv_kernels.goose gpu/int4_gemv_shaders.goose examples/int4_gemv)

echo "=== 2. Building Goose GPU binaries (embed_shader -> Vulkan 1.4 SPIR-V) ==="
GOOSE_CC=clang "$GOOSE" build "$ROOT/gpu/epi_seir_gpu.goose" -o "$BIN/goose_epi_gpu"
GOOSE_CC=clang "$GOOSE" build "$ROOT/gpu/hh_gpu.goose" -o "$BIN/goose_hh_gpu"
GOOSE_CC=clang "$GOOSE" build "$ROOT/gpu/qchem_gpu.goose" -o "$BIN/goose_qchem_gpu"
GOOSE_CC=clang "$GOOSE" build "$ROOT/gpu/mri_cs_gpu.goose" -o "$BIN/goose_mri_cs_gpu"
GOOSE_CC=clang "$GOOSE" build "$ROOT/gpu/cryo_em_gpu.goose" -o "$BIN/goose_cryo_em_gpu"
GOOSE_CC=clang "$GOOSE" build "$ROOT/gpu/protein_evo_gpu.goose" -o "$BIN/goose_protein_evo_gpu"
GOOSE_CC=clang "$GOOSE" build "$ROOT/gpu/flash_attn_gpu.goose" -o "$BIN/goose_flash_attn_gpu"
GOOSE_CC=clang "$GOOSE" build "$ROOT/gpu/rkl2_sts_gpu.goose" -o "$BIN/goose_rkl2_sts_gpu"
GOOSE_CC=clang "$GOOSE" build "$ROOT/gpu/cryo_bnb_gpu.goose" -o "$BIN/goose_cryo_bnb_gpu"
GOOSE_CC=clang "$GOOSE" build "$ROOT/gpu/sparse_flash_gpu.goose" -o "$BIN/goose_sparse_flash_gpu"
GOOSE_CC=clang "$GOOSE" build "$ROOT/gpu/fmm_nbody_gpu.goose" -o "$BIN/goose_fmm_nbody_gpu"
GOOSE_CC=clang "$GOOSE" build "$ROOT/gpu/multigrid_3d_gpu.goose" -o "$BIN/goose_multigrid_3d_gpu"
GOOSE_CC=clang "$GOOSE" build "$ROOT/gpu/lowrank_evo_gpu.goose" -o "$BIN/goose_lowrank_evo_gpu"
GOOSE_CC=clang "$GOOSE" build "$ROOT/gpu/climate_gcm_gpu.goose" -o "$BIN/goose_climate_gcm_gpu"
GOOSE_CC=clang "$GOOSE" build "$ROOT/gpu/sinkhorn_ot_gpu.goose" -o "$BIN/goose_sinkhorn_ot_gpu"
GOOSE_CC=clang "$GOOSE" build "$ROOT/gpu/ssm_hyena_gpu.goose" -o "$BIN/goose_ssm_hyena_gpu"
GOOSE_CC=clang "$GOOSE" build "$ROOT/gpu/cheb_quantum_gpu.goose" -o "$BIN/goose_cheb_quantum_gpu"
GOOSE_CC=clang "$GOOSE" build "$ROOT/gpu/pq_ann_gpu.goose" -o "$BIN/goose_pq_ann_gpu"
GOOSE_CC=clang "$GOOSE" build "$ROOT/gpu/var_poisson_cg_gpu.goose" -o "$BIN/goose_var_poisson_cg_gpu"
GOOSE_CC=clang "$GOOSE" build "$ROOT/gpu/nystrom_gp_gpu.goose" -o "$BIN/goose_nystrom_gp_gpu"
GOOSE_CC=clang "$GOOSE" build "$ROOT/gpu/edt_3d_gpu.goose" -o "$BIN/goose_edt_3d_gpu"
GOOSE_CC=clang "$GOOSE" build "$ROOT/gpu/ppr_push_gpu.goose" -o "$BIN/goose_ppr_push_gpu"
GOOSE_CC=clang "$GOOSE" build "$ROOT/gpu/mla_attn_gpu.goose" -o "$BIN/goose_mla_attn_gpu"
GOOSE_CC=clang "$GOOSE" build "$ROOT/gpu/moe_fused_gpu.goose" -o "$BIN/goose_moe_fused_gpu"
GOOSE_CC=clang "$GOOSE" build "$ROOT/gpu/int4_gemv_gpu.goose" -o "$BIN/goose_int4_gemv_gpu"

echo "=== 3. Building CUDA 13.5 baselines (-O3 and -O3 --use_fast_math) ==="
NVCC="${NVCC:-/opt/cuda/bin/nvcc}"
"$NVCC" -O3 -arch=native "$ROOT/gpu/epi_seir_cuda.cu" -o "$BIN/cuda_epi"
"$NVCC" -O3 -arch=native --use_fast_math "$ROOT/gpu/epi_seir_cuda.cu" -o "$BIN/cuda_epi_fm"
"$NVCC" -O3 -arch=native "$ROOT/gpu/hh_cuda.cu" -o "$BIN/cuda_hh"
"$NVCC" -O3 -arch=native --use_fast_math "$ROOT/gpu/hh_cuda.cu" -o "$BIN/cuda_hh_fm"
"$NVCC" -O3 -arch=native "$ROOT/gpu/qchem_cuda.cu" -o "$BIN/cuda_qchem"
"$NVCC" -O3 -arch=native --use_fast_math "$ROOT/gpu/qchem_cuda.cu" -o "$BIN/cuda_qchem_fm"
"$NVCC" -O3 -arch=native "$ROOT/gpu/mri_cs_cuda.cu" -lcufft -o "$BIN/cuda_mri_cs"
"$NVCC" -O3 -arch=native "$ROOT/gpu/cryo_em_cuda.cu" -lcublas -o "$BIN/cuda_cryo_em"
"$NVCC" -O3 -arch=native "$ROOT/gpu/protein_evo_cuda.cu" -lcublas -o "$BIN/cuda_protein_evo"
"$NVCC" -O3 -arch=native "$ROOT/gpu/rkl2_sts_cuda.cu" -o "$BIN/cuda_rkl2_sts"
"$NVCC" -O3 -arch=native "$ROOT/gpu/cryo_bnb_cuda.cu" -lcublas -o "$BIN/cuda_cryo_bnb"
"$NVCC" -O3 -arch=native "$ROOT/gpu/sparse_flash_cuda.cu" -lcublas -o "$BIN/cuda_sparse_flash"
"$NVCC" -O3 -arch=native "$ROOT/gpu/fmm_nbody_cuda.cu" -o "$BIN/cuda_fmm_nbody"
"$NVCC" -O3 -arch=native "$ROOT/gpu/multigrid_3d_cuda.cu" -o "$BIN/cuda_multigrid_3d"
"$NVCC" -O3 -arch=native "$ROOT/gpu/lowrank_evo_cuda.cu" -lcublas -o "$BIN/cuda_lowrank_evo"
"$NVCC" -O3 -arch=native "$ROOT/gpu/climate_gcm_cuda.cu" -o "$BIN/cuda_climate_gcm"
"$NVCC" -O3 -arch=native "$ROOT/gpu/sinkhorn_ot_cuda.cu" -o "$BIN/cuda_sinkhorn_ot"
"$NVCC" -O3 -arch=native "$ROOT/gpu/ssm_hyena_cuda.cu" -o "$BIN/cuda_ssm_hyena"
"$NVCC" -O3 -arch=native "$ROOT/gpu/cheb_quantum_cuda.cu" -o "$BIN/cuda_cheb_quantum"
"$NVCC" -O3 -arch=native "$ROOT/gpu/pq_ann_cuda.cu" -lcublas -o "$BIN/cuda_pq_ann"
"$NVCC" -O3 -arch=native "$ROOT/gpu/var_poisson_cg_cuda.cu" -lcusparse -lcublas -o "$BIN/cuda_var_poisson_cg"
"$NVCC" -O3 -arch=native "$ROOT/gpu/nystrom_gp_cuda.cu" -lcusolver -lcublas -o "$BIN/cuda_nystrom_gp"
"$NVCC" -O3 -arch=native "$ROOT/gpu/edt_3d_cuda.cu" -o "$BIN/cuda_edt_3d"
"$NVCC" -O3 -arch=native "$ROOT/gpu/ppr_push_cuda.cu" -lcusparse -o "$BIN/cuda_ppr_push"
"$NVCC" -O3 -arch=native "$ROOT/gpu/mla_attn_cuda.cu" -lcublas -o "$BIN/cuda_mla_attn"
"$NVCC" -O3 -arch=native "$ROOT/gpu/moe_fused_cuda.cu" -lcublas -o "$BIN/cuda_moe_fused"
"$NVCC" -O3 -arch=native "$ROOT/gpu/int4_gemv_cuda.cu" -lcublas -o "$BIN/cuda_int4_gemv"

echo "=== 4. Running RTX 5080 Head-to-Head Benchmarks ==="
echo "--- [1/25] Epidemic SEIR (1.05M scenarios x 365 days x 20 iters = 7.65B region-days) ---"
"$BIN/goose_epi_gpu"
"$BIN/cuda_epi"
echo "(with --use_fast_math):"
"$BIN/cuda_epi_fm"

echo "--- [2/25] Hodgkin-Huxley (262K neurons x 2,000 steps x 4 iters = 2.10B neuron-steps) ---"
"$BIN/goose_hh_gpu"
"$BIN/cuda_hh"
echo "(with --use_fast_math):"
"$BIN/cuda_hh_fm"

echo "--- [3/25] Quantum Chemistry Boys F_0..F_4 (67.1M quartets x 20 iters = 1.34B quartets) ---"
"$BIN/goose_qchem_gpu"
"$BIN/cuda_qchem"
echo "(with --use_fast_math):"
"$BIN/cuda_qchem_fm"

echo "--- [4/25] Compressed Sensing MRI FISTA (512x512, 4x accel, 32 iters, vs NVIDIA cuFFT) ---"
"$BIN/goose_mri_cs_gpu"
"$BIN/cuda_mri_cs"

echo "--- [5/25] Cryo-EM 3D Orientation Matching (16K particles x 1K refs x 256 shells, vs cuBLAS) ---"
"$BIN/goose_cryo_em_gpu"
"$BIN/cuda_cryo_em"

echo "--- [6/25] AlphaFold2/3 Evoformer Triangle Update (N=256, C=128 = 2.15B MACs, vs cuBLAS) ---"
"$BIN/goose_protein_evo_gpu"
"$BIN/cuda_protein_evo"

echo "--- [7/25] Online-Softmax FlashAttention-2 (B=8, H=8, D=64, T=512..2048, vs PyTorch SDPA) ---"
"$BIN/goose_flash_attn_gpu"
if python3 -c "import torch" 2>/dev/null; then
    python3 "$ROOT/gpu/bench_flash_attn_pt.py"
fi

echo "--- [8/25] RKL2 Super-Time-Stepping 3D Diffusion (128x128x64, T=144.0, vs CUDA Explicit Euler) ---"
"$BIN/goose_rkl2_sts_gpu"
"$BIN/cuda_rkl2_sts"

echo "--- [9/25] Branch-and-Bound Cryo-EM Orientation Matching (16K x 2K x 128, vs cuBLAS SGEMM) ---"
"$BIN/goose_cryo_bnb_gpu"
"$BIN/cuda_cryo_bnb"

echo "--- [10/25] Certified Cauchy-Schwarz Sparse FlashAttention (H=16, T=2048, D=64, vs cuBLAS) ---"
"$BIN/goose_sparse_flash_gpu"
"$BIN/cuda_sparse_flash"

echo "--- [11/25] FMM O(N log N) Morton-Tree Multipole N-Body (N=32768, theta=0.5, vs CUDA Direct) ---"
"$BIN/goose_fmm_nbody_gpu"
"$BIN/cuda_fmm_nbody"

echo "--- [12/25] Geometric Multigrid V-Cycle 3D Poisson (128^3, 5 V(1,1) vs CUDA Optimal RB-SOR) ---"
"$BIN/goose_multigrid_3d_gpu"
"$BIN/cuda_multigrid_3d"

echo "--- [13/25] Randomized CountSketch Evoformer (N=512, C=64, r=24, vs cuBLAS StridedBatched) ---"
"$BIN/goose_lowrank_evo_gpu"
"$BIN/cuda_lowrank_evo"

echo "--- [14/25] Semi-Implicit Spectral Atmospheric GCM (256x256, 128 SI steps vs CUDA Explicit RK2) ---"
"$BIN/goose_climate_gcm_gpu"
"$BIN/cuda_climate_gcm"

echo "--- [15/25] Nystrom-Sinkhorn O(N r) Optimal Transport (B=16, N=1024, r=32 vs CUDA Dense Sinkhorn) ---"
"$BIN/goose_sinkhorn_ot_gpu"
"$BIN/cuda_sinkhorn_ot"

echo "--- [16/25] S4/Hyena O(L log L) 2-for-1 FFT SSM (B=512, L=4096 vs CUDA SMEM-Tiled Direct) ---"
"$BIN/goose_ssm_hyena_gpu"
"$BIN/cuda_ssm_hyena"

echo "--- [17/25] Chebyshev Quantum Propagator (512x512, T=32, K=84 vs CUDA Explicit RK4 Graph) ---"
"$BIN/goose_cheb_quantum_gpu"
"$BIN/cuda_cheb_quantum"

echo "--- [18/25] ADC-PQ 16x4 + Certified Exact 1-NN Rerank (Q=2048, N=65536, D=128 vs cuBLAS) ---"
"$BIN/goose_pq_ann_gpu"
"$BIN/cuda_pq_ann"

echo "--- [19/25] Matrix-Free Variable-Coeff 3D Elliptic PCG (128x128x64 vs cuSPARSE + cuBLAS) ---"
"$BIN/goose_var_poisson_cg_gpu"
"$BIN/cuda_var_poisson_cg"

echo "--- [20/25] Nystrom-Woodbury Gaussian Process Regression (N=4096, M=1024, r=256 vs cuSOLVER + cuBLAS) ---"
"$BIN/goose_nystrom_gp_gpu"
"$BIN/cuda_nystrom_gp"

echo "--- [21/25] Exact Division-Free 3D Euclidean Distance Transform (128^3 vs CUDA 13.5) ---"
"$BIN/goose_edt_3d_gpu"
"$BIN/cuda_edt_3d"

echo "--- [22/25] Active-Cluster Local-Push PPR (V=262K, E=4.19M, Q=16 vs cuSPARSE SpMM) ---"
"$BIN/goose_ppr_push_gpu"
"$BIN/cuda_ppr_push"

echo "--- [23/25] DeepSeek Absorbed MLA Decode (B=16, H=16, L=4096, dc=64 vs cuBLAS MHA & PyTorch SDPA) ---"
"$BIN/goose_mla_attn_gpu"
"$BIN/cuda_mla_attn"
if python3 -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
    python3 "$ROOT/bench/sota/pytorch_mla_bench.py"
fi

echo "--- [24/25] Fused Top-2 MoE + SwiGLU FFN (N=1024, D=256, H=512, E=8 vs cuBLAS & PyTorch 2.11) ---"
"$BIN/goose_moe_fused_gpu"
"$BIN/cuda_moe_fused"
if python3 -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
    python3 "$ROOT/bench/sota/pytorch_moe_bench.py"
fi

echo "--- [25/25] Register-Fused INT4 Quantized LLM Decode GEMV (M=8192, K=4096, G=32 vs cuBLAS & PyTorch 2.11) ---"
"$BIN/goose_int4_gemv_gpu"
"$BIN/cuda_int4_gemv"
if python3 -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
    python3 "$ROOT/bench/sota/pytorch_int4_bench.py"
fi

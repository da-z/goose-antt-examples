// SOTA GPU baseline: NVIDIA cuSPARSE (cusparseSpMV CSR) + NVIDIA cuBLAS (cublasSdot, cublasSaxpy)
// Jacobi-PCG on the exact same 128x128x64 = 1,048,576-voxel heterogeneous 3D elliptic PDE (7.34M nnz).

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusparse.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define NX 128
#define NY 128
#define NZ 64
#define PLANE (NX * NY)
#define TOTAL (PLANE * NZ)
#define N_ITERS 64

__global__ void jacobi_scale_kernel(float *__restrict__ z, const float *__restrict__ r, const float *__restrict__ invd) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < TOTAL) z[i] = r[i] * invd[i];
}

__global__ void update_p_dev_kernel(float *__restrict__ p, const float *__restrict__ z, const float *__restrict__ d_beta) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < TOTAL) p[i] = z[i] + (*d_beta) * p[i];
}

__global__ void compute_alpha_dev_kernel(float *d_alpha, float *d_malpha, const float *d_rz_old, const float *d_pap) {
    float a = (*d_pap > 1e-12f) ? (*d_rz_old / *d_pap) : 0.0f;
    *d_alpha = a;
    *d_malpha = -a;
}

__global__ void compute_beta_dev_kernel(float *d_beta, float *d_rz_old, const float *d_rz_new) {
    float b = (*d_rz_old > 1e-12f) ? (*d_rz_new / *d_rz_old) : 0.0f;
    *d_beta = b;
    *d_rz_old = *d_rz_new;
}

int main(void) {
    float *a_coeff  = (float *)malloc((size_t)TOTAL * sizeof(float));
    float *u_ex     = (float *)malloc((size_t)TOTAL * sizeof(float));
    float *rhs      = (float *)malloc((size_t)TOTAL * sizeof(float));
    float *inv_diag = (float *)malloc((size_t)TOTAL * sizeof(float));
    int *row_ptr    = (int *)malloc(((size_t)TOTAL + 1) * sizeof(int));
    int *col_idx    = (int *)malloc((size_t)TOTAL * 7 * sizeof(int));
    float *vals     = (float *)malloc((size_t)TOTAL * 7 * sizeof(float));

    const double pi = 3.14159265358979323846;
    for (int z = 0; z < NZ; z++) {
        double sz = sin(pi * (double)(z + 1) / (double)(NZ + 1));
        double cz = cos(2.0 * pi * (double)z / (double)NZ);
        for (int y = 0; y < NY; y++) {
            double sy = sin(pi * (double)(y + 1) / (double)(NY + 1));
            double cy = cos(2.0 * pi * (double)y / (double)NY);
            for (int x = 0; x < NX; x++) {
                int idx = z * PLANE + y * NX + x;
                float raw_a = (float)(1.5 + 1.2 * sin(2.0 * pi * (double)x / (double)NX) * cy + 0.8 * cz);
                a_coeff[idx] = raw_a < 0.5f ? 0.5f : (raw_a > 4.0f ? 4.0f : raw_a);
                double sx = sin(pi * (double)(x + 1) / (double)(NX + 1));
                u_ex[idx] = (float)(sx * sy * sz);
            }
        }
    }

    int nnz = 0;
    for (int z = 0; z < NZ; z++) {
        for (int y = 0; y < NY; y++) {
            for (int x = 0; x < NX; x++) {
                int idx = z * PLANE + y * NX + x;
                row_ptr[idx] = nnz;
                float a0 = a_coeff[idx];
                float al = x > 0 ? 0.5f * (a0 + a_coeff[idx - 1]) : a0;
                float ar = x + 1 < NX ? 0.5f * (a0 + a_coeff[idx + 1]) : a0;
                float aym = y > 0 ? 0.5f * (a0 + a_coeff[idx - NX]) : a0;
                float ayp = y + 1 < NY ? 0.5f * (a0 + a_coeff[idx + NX]) : a0;
                float azm = z > 0 ? 0.5f * (a0 + a_coeff[idx - PLANE]) : a0;
                float azp = z + 1 < NZ ? 0.5f * (a0 + a_coeff[idx + PLANE]) : a0;
                float diag = (al + ar) + (aym + ayp) + (azm + azp);
                inv_diag[idx] = 1.0f / diag;

                if (z > 0)      { col_idx[nnz] = idx - PLANE; vals[nnz++] = -azm; }
                if (y > 0)      { col_idx[nnz] = idx - NX;    vals[nnz++] = -aym; }
                if (x > 0)      { col_idx[nnz] = idx - 1;     vals[nnz++] = -al;  }
                col_idx[nnz] = idx; vals[nnz++] = diag;
                if (x + 1 < NX) { col_idx[nnz] = idx + 1;     vals[nnz++] = -ar;  }
                if (y + 1 < NY) { col_idx[nnz] = idx + NX;    vals[nnz++] = -ayp; }
                if (z + 1 < NZ) { col_idx[nnz] = idx + PLANE; vals[nnz++] = -azp; }
            }
        }
    }
    row_ptr[TOTAL] = nnz;

    double rhs_sq = 0.0;
    for (int i = 0; i < TOTAL; i++) {
        float acc = 0.0f;
        for (int k = row_ptr[i]; k < row_ptr[i + 1]; k++) acc += vals[k] * u_ex[col_idx[k]];
        rhs[i] = acc;
        rhs_sq += (double)acc * (double)acc;
    }
    double rhs_norm = sqrt(rhs_sq);

    int *d_rp, *d_ci;
    float *d_vals, *d_rhs, *d_invd, *d_u, *d_r, *d_z, *d_p, *d_ap;
    cudaMalloc(&d_rp,   ((size_t)TOTAL + 1) * sizeof(int));
    cudaMalloc(&d_ci,   (size_t)nnz * sizeof(int));
    cudaMalloc(&d_vals, (size_t)nnz * sizeof(float));
    cudaMalloc(&d_rhs,  (size_t)TOTAL * sizeof(float));
    cudaMalloc(&d_invd, (size_t)TOTAL * sizeof(float));
    cudaMalloc(&d_u,    (size_t)TOTAL * sizeof(float));
    cudaMalloc(&d_r,    (size_t)TOTAL * sizeof(float));
    cudaMalloc(&d_z,    (size_t)TOTAL * sizeof(float));
    cudaMalloc(&d_p,    (size_t)TOTAL * sizeof(float));
    cudaMalloc(&d_ap,   (size_t)TOTAL * sizeof(float));

    cudaMemcpy(d_rp,   row_ptr,  ((size_t)TOTAL + 1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ci,   col_idx,  (size_t)nnz * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_vals, vals,     (size_t)nnz * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_rhs,  rhs,      (size_t)TOTAL * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_invd, inv_diag, (size_t)TOTAL * sizeof(float), cudaMemcpyHostToDevice);

    cusparseHandle_t sp_handle;
    cublasHandle_t blas_handle;
    cusparseCreate(&sp_handle);
    cublasCreate(&blas_handle);

    cusparseSpMatDescr_t matA;
    cusparseDnVecDescr_t vecP, vecAp;
    cusparseCreateCsr(&matA, TOTAL, TOTAL, nnz, d_rp, d_ci, d_vals,
                      CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F);
    cusparseCreateDnVec(&vecP, TOTAL, d_p, CUDA_R_32F);
    cusparseCreateDnVec(&vecAp, TOTAL, d_ap, CUDA_R_32F);

    float one = 1.0f, zero = 0.0f;
    size_t buf_sz = 0;
    cusparseSpMV_bufferSize(sp_handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matA, vecP, &zero, vecAp,
                            CUDA_R_32F, CUSPARSE_SPMV_ALG_DEFAULT, &buf_sz);
    void *d_buf = NULL;
    cudaMalloc(&d_buf, buf_sz > 0 ? buf_sz : 16);

    cublasSetPointerMode(blas_handle, CUBLAS_POINTER_MODE_DEVICE);
    float *d_scal;
    cudaMalloc(&d_scal, 8 * sizeof(float)); // [0]=rz_old, [1]=pap, [2]=rz_new, [3]=alpha, [4]=-alpha, [5]=beta
    float *d_rz_old = d_scal + 0, *d_pap = d_scal + 1, *d_rz_new = d_scal + 2;
    float *d_alpha = d_scal + 3, *d_malpha = d_scal + 4, *d_beta = d_scal + 5;

    const int gx = TOTAL / 256;
    auto run_solve = [&]() {
        cudaMemset(d_u, 0, (size_t)TOTAL * sizeof(float));
        cudaMemcpy(d_r, d_rhs, (size_t)TOTAL * sizeof(float), cudaMemcpyDeviceToDevice);
        jacobi_scale_kernel<<<gx, 256>>>(d_z, d_r, d_invd);
        cudaMemcpy(d_p, d_z, (size_t)TOTAL * sizeof(float), cudaMemcpyDeviceToDevice);
        cublasSdot(blas_handle, TOTAL, d_r, 1, d_z, 1, d_rz_old);
        for (int it = 0; it < N_ITERS; it++) {
            cusparseSpMV(sp_handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matA, vecP, &zero, vecAp,
                         CUDA_R_32F, CUSPARSE_SPMV_ALG_DEFAULT, d_buf);
            cublasSdot(blas_handle, TOTAL, d_p, 1, d_ap, 1, d_pap);
            compute_alpha_dev_kernel<<<1, 1>>>(d_alpha, d_malpha, d_rz_old, d_pap);
            cublasSaxpy(blas_handle, TOTAL, d_alpha, d_p, 1, d_u, 1);
            cublasSaxpy(blas_handle, TOTAL, d_malpha, d_ap, 1, d_r, 1);
            jacobi_scale_kernel<<<gx, 256>>>(d_z, d_r, d_invd);
            cublasSdot(blas_handle, TOTAL, d_r, 1, d_z, 1, d_rz_new);
            compute_beta_dev_kernel<<<1, 1>>>(d_beta, d_rz_old, d_rz_new);
            update_p_dev_kernel<<<gx, 256>>>(d_p, d_z, d_beta);
        }
    };

    // Verify + Warmup
    run_solve();
    cudaDeviceSynchronize();

    float *u_h = (float *)malloc((size_t)TOTAL * sizeof(float));
    float *r_h = (float *)malloc((size_t)TOTAL * sizeof(float));
    cudaMemcpy(u_h, d_u, (size_t)TOTAL * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(r_h, d_r, (size_t)TOTAL * sizeof(float), cudaMemcpyDeviceToHost);
    double u_sum = 0.0, res_sq = 0.0;
    for (int i = 0; i < TOTAL; i++) { u_sum += (double)u_h[i]; res_sq += (double)r_h[i] * (double)r_h[i]; }

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    double best_ms = 1e9;
    for (int run = 0; run < 8; run++) {
        cudaEventRecord(ev0);
        run_solve();
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        if ((double)ms < best_ms) best_ms = (double)ms;
    }

    double g_nnz = ((double)N_ITERS * 7.0 * (double)TOTAL / (best_ms * 1e-3)) * 1e-9;
    printf("NVIDIA cuSPARSE CSR + cuBLAS PCG (128x128x64, 64 iters): %.4f ms/solve | %.2f G eff-nnz/s | u_sum=%.2f | rel_res=%.4f\n",
           best_ms, g_nnz, u_sum, sqrt(res_sq) / rhs_norm);

    cusparseDestroySpMat(matA); cusparseDestroyDnVec(vecP); cusparseDestroyDnVec(vecAp);
    cusparseDestroy(sp_handle); cublasDestroy(blas_handle);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_scal); cudaFree(d_buf); cudaFree(d_rp); cudaFree(d_ci); cudaFree(d_vals);
    cudaFree(d_rhs); cudaFree(d_invd); cudaFree(d_u); cudaFree(d_r);
    cudaFree(d_z); cudaFree(d_p); cudaFree(d_ap);
    free(a_coeff); free(u_ex); free(rhs); free(inv_diag);
    free(row_ptr); free(col_idx); free(vals); free(u_h); free(r_h);
    return 0;
}

#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <iostream>

__global__ void standard_attention_kernel(
    const float* Q,
    const float* K,
    const float* V,
    float*       O,
    int B,
    int NH,
    int N,
    int D
) {
    int x = threadIdx.x;
    int i = blockIdx.x;
    int h = blockIdx.y;
    int b = blockIdx.z;

    int base  = (b * NH + h) * N * D;
    float scale = sqrtf((float)D);

    __shared__ float sS[32];
    __shared__ float s_max;
    __shared__ float s_denom;

    if (x < N) {
        float dot = 0.0f;
        for (int d = 0; d < D; d++) {
            dot += Q[base + i*D + d] * K[base + x*D + d];
        }
        sS[x] = dot / scale;
    }
    __syncthreads();

    if (x == 0) {
        float row_max = -1e30f;
        for (int j = 0; j < N; j++)
            if (sS[j] > row_max) row_max = sS[j];
        s_max = row_max;

        float sum = 0.0f;
        for (int j = 0; j < N; j++) {
            sS[j] = expf(sS[j] - s_max);
            sum += sS[j];
        }
        s_denom = sum;

        for (int j = 0; j < N; j++)
            sS[j] /= s_denom;
    }
    __syncthreads();

    if (x < D) {
        float out = 0.0f;
        for (int j = 0; j < N; j++)
            out += sS[j] * V[base + j*D + x];
        O[base + i*D + x] = out;
    }
}

void gpu_standard_attention(
    const float* h_Q,
    const float* h_K,
    const float* h_V,
    float*       h_O,
    int B, int NH, int N, int D
) {
    size_t bytes = (size_t)B * NH * N * D * sizeof(float);

    float *d_Q, *d_K, *d_V, *d_O;
    cudaMalloc(&d_Q, bytes);
    cudaMalloc(&d_K, bytes);
    cudaMalloc(&d_V, bytes);
    cudaMalloc(&d_O, bytes);

    cudaMemcpy(d_Q, h_Q, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_K, h_K, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_V, h_V, bytes, cudaMemcpyHostToDevice);
    cudaMemset(d_O, 0, bytes);

    dim3 grid(N, NH, B);
    standard_attention_kernel<<<grid, 32>>>(d_Q, d_K, d_V, d_O, B, NH, N, D);

    cudaDeviceSynchronize();

    cudaMemcpy(h_O, d_O, bytes, cudaMemcpyDeviceToHost);

    cudaFree(d_Q);
    cudaFree(d_K);
    cudaFree(d_V);
    cudaFree(d_O);
}

void cpu_standard_attention(
    const float* Q,
    const float* K,
    const float* V,
    float*       O,
    int B, int NH, int N, int D
) {
    float scale = 1.0f / sqrtf((float)D);
    float* scores = (float*)malloc(N * N * sizeof(float));
    float* weights = (float*)malloc(N * N * sizeof(float));

    for (int b = 0; b < B; ++b) {
        for (int h = 0; h < NH; ++h) {
            int base = (b * NH + h) * N * D;

            for (int i = 0; i < N; ++i)
                for (int j = 0; j < N; ++j) {
                    float s = 0.f;
                    for (int x = 0; x < D; ++x)
                        s += Q[base + i*D + x] * K[base + j*D + x];
                    scores[i*N + j] = s * scale;
                }

            for (int i = 0; i < N; ++i) {
                float row_max = -1e30f;
                for (int j = 0; j < N; ++j)
                    if (scores[i*N + j] > row_max)
                        row_max = scores[i*N + j];

                float row_sum = 0.f;
                for (int j = 0; j < N; ++j) {
                    weights[i*N + j] = expf(scores[i*N + j] - row_max);
                    row_sum += weights[i*N + j];
                }

                for (int j = 0; j < N; ++j)
                    weights[i*N + j] /= row_sum;
            }

            for (int i = 0; i < N; ++i)
                for (int x = 0; x < D; ++x) {
                    float out = 0.f;
                    for (int j = 0; j < N; ++j)
                        out += weights[i*N + j] * V[base + j*D + x];
                    O[base + i*D + x] = out;
                }
        }
    }

    free(scores);
    free(weights);
}

static void fill_random(float* data, size_t n)
{
    for (size_t i = 0; i < n; ++i)
        data[i] = ((float)(rand() % 2001) - 1000.0f) / 1000.0f;
}

static int compare_tensors(const float* ref, const float* gpu,
                            size_t n, float tol)
{
    int ok = 1;
    for (size_t i = 0; i < n; ++i) {
        float diff = fabsf(ref[i] - gpu[i]);
        if (diff > tol) {
            printf("  MISMATCH at index %zu: cpu=%.6f  gpu=%.6f  diff=%.2e\n",
                   i, ref[i], gpu[i], diff);
            ok = 0;
            break;
        }
    }
    return ok;
}

static void run_test(int B, int NH, int N, int D)
{
    printf("=== Test: B=%d  NH=%d  N=%d  D=%d ===\n", B, NH, N, D);

    if (D > 32 || N > 32) {
        printf("  SKIPPED: kernel requires D <= 32 and N <= 32\n\n");
        return;
    }

    size_t n     = (size_t)B * NH * N * D;
    size_t bytes = n * sizeof(float);

    float* h_Q     = (float*)malloc(bytes);
    float* h_K     = (float*)malloc(bytes);
    float* h_V     = (float*)malloc(bytes);
    float* h_O_cpu = (float*)malloc(bytes);
    float* h_O_gpu = (float*)malloc(bytes);

    fill_random(h_Q, n);
    fill_random(h_K, n);
    fill_random(h_V, n);

    cpu_standard_attention(h_Q, h_K, h_V, h_O_cpu, B, NH, N, D);

    gpu_standard_attention(h_Q, h_K, h_V, h_O_gpu, B, NH, N, D);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("  CUDA error: %s\n", cudaGetErrorString(err));
        printf("  Result: FAIL\n\n");
    } else {
        int pass = compare_tensors(h_O_cpu, h_O_gpu, n, 1e-4f);
        printf("  Result: %s\n\n", pass ? "PASS" : "FAIL");
    }

    free(h_Q);
    free(h_K);
    free(h_V);
    free(h_O_cpu);
    free(h_O_gpu);
}

int main(void)
{
    srand(42);

    run_test(1, 1, 4, 4);

    run_test(2, 4, 16, 15);

    run_test(2, 2, 31, 32);

    return 0;
}
// Native C++/CUDA benchmark for Izhikevich E/I circuit (T = 1000.0 ms, dt = 0.1 ms).
// Compiled on host with g++ -O3 and device kernels JIT-compiled to sm_86 CUBIN via libnvrtc.

#ifdef __CUDACC_RTC__

__device__ __forceinline__ void grid_barrier(
    volatile int* bar_count,
    volatile int* bar_sense,
    int total_blocks,
    int& local_sense
) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        local_sense = 1 - local_sense;
        int old = atomicAdd((int*)bar_count, 1);
        if (old == total_blocks - 1) {
            *bar_count = 0;
            __threadfence();
            *bar_sense = local_sense;
        } else {
            while (*bar_sense != local_sense) {}
        }
    }
    __syncthreads();
}

template <typename T>
__device__ void step_body_b1(
    int i,
    int n,
    int t,
    int output_mode, // 0 = binned_spikes, 1 = full_v
    const T* __restrict__ w_t,
    const T* __restrict__ a,
    const T* __restrict__ b,
    const T* __restrict__ c,
    const T* __restrict__ d,
    const T* __restrict__ i_ext,
    T* __restrict__ v,
    T* __restrict__ u,
    const T* __restrict__ spk_in,
    T* __restrict__ spk_out,
    T* __restrict__ out_buf
) {
    T syn = T(0);
    for (int j = 0; j < n; ++j) {
        syn += spk_in[j] * w_t[(size_t)j * n + i];
    }
    T vi = v[i];
    T ui = u[i];
    T itot = i_ext[i] + syn;
    T dv = T(0.04) * vi * vi + T(5.0) * vi + T(140.0) - ui + itot;
    T du = a[i] * (b[i] * vi - ui);
    T v_next = vi + T(0.1) * dv;
    T u_next = ui + T(0.1) * du;
    bool fired = (v_next >= T(30.0));
    T v_new = fired ? c[i] : v_next;
    T u_new = fired ? (u_next + d[i]) : u_next;
    T spk = fired ? T(1) : T(0);
    v[i] = v_new;
    u[i] = u_new;
    spk_out[i] = spk;
    if (output_mode == 0) {
        if (fired) {
            out_buf[(size_t)(t / 10) * n + i] += T(1);
        }
    } else {
        out_buf[(size_t)t * n + i] = v_new;
    }
}

template <typename T, int B_TILE>
__device__ void step_body_batched(
    int i,
    int n,
    int b_size,
    int b0,
    int t,
    int output_mode,
    const T* __restrict__ w_t,
    const T* __restrict__ a,
    const T* __restrict__ b,
    const T* __restrict__ c,
    const T* __restrict__ d,
    const T* __restrict__ i_ext,
    T* __restrict__ v,
    T* __restrict__ u,
    const T* __restrict__ spk_in,
    T* __restrict__ spk_out,
    T* __restrict__ out_buf
) {
    T syn[B_TILE];
    #pragma unroll
    for (int k = 0; k < B_TILE; ++k) syn[k] = T(0);

    for (int j = 0; j < n; ++j) {
        T w = w_t[(size_t)j * n + i];
        #pragma unroll
        for (int k = 0; k < B_TILE; ++k) {
            int bi = b0 + k;
            if (bi < b_size) {
                syn[k] += spk_in[(size_t)bi * n + j] * w;
            }
        }
    }

    T ai = a[i];
    T bi_p = b[i];
    T ci = c[i];
    T di = d[i];
    T ie = i_ext[i];

    #pragma unroll
    for (int k = 0; k < B_TILE; ++k) {
        int bi = b0 + k;
        if (bi < b_size) {
            size_t idx = (size_t)bi * n + i;
            T vi = v[idx];
            T ui = u[idx];
            T itot = ie + syn[k];
            T dv = T(0.04) * vi * vi + T(5.0) * vi + T(140.0) - ui + itot;
            T du = ai * (bi_p * vi - ui);
            T v_next = vi + T(0.1) * dv;
            T u_next = ui + T(0.1) * du;
            bool fired = (v_next >= T(30.0));
            T v_new = fired ? ci : v_next;
            T u_new = fired ? (u_next + di) : u_next;
            T spk = fired ? T(1) : T(0);
            v[idx] = v_new;
            u[idx] = u_new;
            spk_out[idx] = spk;
            if (output_mode == 0) {
                if (fired) {
                    out_buf[((size_t)(t / 10) * b_size + bi) * n + i] += T(1);
                }
            } else {
                out_buf[((size_t)t * b_size + bi) * n + i] = v_new;
            }
        }
    }
}

template <typename T>
__device__ void persistent_b1_smem_impl(
    int n,
    int n_steps,
    int output_mode,
    int skip_zero,
    const T* __restrict__ w_t,
    const T* __restrict__ a,
    const T* __restrict__ b,
    const T* __restrict__ c,
    const T* __restrict__ d,
    const T* __restrict__ i_ext,
    const T* __restrict__ v0,
    const T* __restrict__ u0,
    T* __restrict__ out_buf
) {
    // Max N=1024 in shared memory (2 * 1024 * 8 = 16 KiB)
    __shared__ T s_spk[2][1024];
    int tid = threadIdx.x;

    // Up to 8 neurons per thread (128 * 8 = 1024)
    T r_v[8], r_u[8], r_a[8], r_b[8], r_c[8], r_d[8], r_ie[8], r_acc[8];
    int count = 0;
    for (int i = tid; i < n; i += blockDim.x) {
        r_v[count] = v0[i];
        r_u[count] = u0[i];
        r_a[count] = a[i];
        r_b[count] = b[i];
        r_c[count] = c[i];
        r_d[count] = d[i];
        r_ie[count] = i_ext[i];
        r_acc[count] = T(0);
        s_spk[0][i] = T(0);
        s_spk[1][i] = T(0);
        ++count;
    }
    __syncthreads();

    for (int t = 0; t < n_steps; ++t) {
        int cur = t & 1;
        int nxt = 1 - cur;
        for (int m = 0; m < count; ++m) {
            int i = tid + m * blockDim.x;
            T syn = T(0);
            if (skip_zero) {
                for (int j = 0; j < n; ++j) {
                    T s = s_spk[cur][j];
                    if (s != T(0)) {
                        syn += s * w_t[(size_t)j * n + i];
                    }
                }
            } else {
                for (int j = 0; j < n; ++j) {
                    syn += s_spk[cur][j] * w_t[(size_t)j * n + i];
                }
            }
            T vi = r_v[m];
            T ui = r_u[m];
            T itot = r_ie[m] + syn;
            T dv = T(0.04) * vi * vi + T(5.0) * vi + T(140.0) - ui + itot;
            T du = r_a[m] * (r_b[m] * vi - ui);
            T v_next = vi + T(0.1) * dv;
            T u_next = ui + T(0.1) * du;
            bool fired = (v_next >= T(30.0));
            T v_new = fired ? r_c[m] : v_next;
            T u_new = fired ? (u_next + r_d[m]) : u_next;
            T spk = fired ? T(1) : T(0);
            r_v[m] = v_new;
            r_u[m] = u_new;
            s_spk[nxt][i] = spk;

            if (output_mode == 0) {
                r_acc[m] += spk;
                if ((t % 10) == 9) {
                    out_buf[(size_t)(t / 10) * n + i] = r_acc[m];
                    r_acc[m] = T(0);
                }
            } else {
                out_buf[(size_t)t * n + i] = v_new;
            }
        }
        __syncthreads();
    }
}

template <typename T>
__device__ void persistent_coop_b1_impl(
    int n,
    int n_steps,
    int output_mode,
    int skip_zero,
    const T* __restrict__ w_t,
    const T* __restrict__ a,
    const T* __restrict__ b,
    const T* __restrict__ c,
    const T* __restrict__ d,
    const T* __restrict__ i_ext,
    const T* __restrict__ v0,
    const T* __restrict__ u0,
    T* __restrict__ spk_buf0,
    T* __restrict__ spk_buf1,
    T* __restrict__ out_buf,
    volatile int* bar_count,
    volatile int* bar_sense
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    int total_blocks = gridDim.x * gridDim.y;
    int local_sense = 0;

    T r_v[8], r_u[8], r_a[8], r_b[8], r_c[8], r_d[8], r_ie[8], r_acc[8];
    int count = 0;
    for (int i = tid; i < n; i += stride) {
        r_v[count] = v0[i];
        r_u[count] = u0[i];
        r_a[count] = a[i];
        r_b[count] = b[i];
        r_c[count] = c[i];
        r_d[count] = d[i];
        r_ie[count] = i_ext[i];
        r_acc[count] = T(0);
        spk_buf0[i] = T(0);
        spk_buf1[i] = T(0);
        ++count;
    }
    grid_barrier(bar_count, bar_sense, total_blocks, local_sense);

    for (int t = 0; t < n_steps; ++t) {
        const T* spk_in = (t & 1) ? spk_buf1 : spk_buf0;
        T* spk_out = (t & 1) ? spk_buf0 : spk_buf1;
        for (int m = 0; m < count; ++m) {
            int i = tid + m * stride;
            T syn = T(0);
            if (skip_zero) {
                for (int j = 0; j < n; ++j) {
                    T s = spk_in[j];
                    if (s != T(0)) {
                        syn += s * w_t[(size_t)j * n + i];
                    }
                }
            } else {
                for (int j = 0; j < n; ++j) {
                    syn += spk_in[j] * w_t[(size_t)j * n + i];
                }
            }
            T vi = r_v[m];
            T ui = r_u[m];
            T itot = r_ie[m] + syn;
            T dv = T(0.04) * vi * vi + T(5.0) * vi + T(140.0) - ui + itot;
            T du = r_a[m] * (r_b[m] * vi - ui);
            T v_next = vi + T(0.1) * dv;
            T u_next = ui + T(0.1) * du;
            bool fired = (v_next >= T(30.0));
            T v_new = fired ? r_c[m] : v_next;
            T u_new = fired ? (u_next + r_d[m]) : u_next;
            T spk = fired ? T(1) : T(0);
            r_v[m] = v_new;
            r_u[m] = u_new;
            spk_out[i] = spk;

            if (output_mode == 0) {
                r_acc[m] += spk;
                if ((t % 10) == 9) {
                    out_buf[(size_t)(t / 10) * n + i] = r_acc[m];
                    r_acc[m] = T(0);
                }
            } else {
                out_buf[(size_t)t * n + i] = v_new;
            }
        }
        grid_barrier(bar_count, bar_sense, total_blocks, local_sense);
    }
}

extern "C" {

__global__ void step_b1_f32(
    int n, int t, int output_mode,
    const float* w_t, const float* a, const float* b, const float* c, const float* d, const float* i_ext,
    float* v, float* u, const float* spk_in, float* spk_out, float* out_buf
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) step_body_b1<float>(i, n, t, output_mode, w_t, a, b, c, d, i_ext, v, u, spk_in, spk_out, out_buf);
}

__global__ void step_b1_f64(
    int n, int t, int output_mode,
    const double* w_t, const double* a, const double* b, const double* c, const double* d, const double* i_ext,
    double* v, double* u, const double* spk_in, double* spk_out, double* out_buf
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) step_body_b1<double>(i, n, t, output_mode, w_t, a, b, c, d, i_ext, v, u, spk_in, spk_out, out_buf);
}

__global__ void step_batched_f32(
    int n, int b_size, int t, int output_mode,
    const float* w_t, const float* a, const float* b, const float* c, const float* d, const float* i_ext,
    float* v, float* u, const float* spk_in, float* spk_out, float* out_buf
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int b0 = blockIdx.y * 16;
    if (i < n && b0 < b_size) step_body_batched<float, 16>(i, n, b_size, b0, t, output_mode, w_t, a, b, c, d, i_ext, v, u, spk_in, spk_out, out_buf);
}

__global__ void step_batched_f64(
    int n, int b_size, int t, int output_mode,
    const double* w_t, const double* a, const double* b, const double* c, const double* d, const double* i_ext,
    double* v, double* u, const double* spk_in, double* spk_out, double* out_buf
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int b0 = blockIdx.y * 16;
    if (i < n && b0 < b_size) step_body_batched<double, 16>(i, n, b_size, b0, t, output_mode, w_t, a, b, c, d, i_ext, v, u, spk_in, spk_out, out_buf);
}

__global__ void persistent_smem_b1_f32(
    int n, int n_steps, int output_mode, int skip_zero,
    const float* w_t, const float* a, const float* b, const float* c, const float* d, const float* i_ext,
    const float* v0, const float* u0, float* out_buf
) {
    persistent_b1_smem_impl<float>(n, n_steps, output_mode, skip_zero, w_t, a, b, c, d, i_ext, v0, u0, out_buf);
}

__global__ void persistent_smem_b1_f64(
    int n, int n_steps, int output_mode, int skip_zero,
    const double* w_t, const double* a, const double* b, const double* c, const double* d, const double* i_ext,
    const double* v0, const double* u0, double* out_buf
) {
    persistent_b1_smem_impl<double>(n, n_steps, output_mode, skip_zero, w_t, a, b, c, d, i_ext, v0, u0, out_buf);
}

__global__ void persistent_coop_b1_f32(
    int n, int n_steps, int output_mode, int skip_zero,
    const float* w_t, const float* a, const float* b, const float* c, const float* d, const float* i_ext,
    const float* v0, const float* u0, float* spk_buf0, float* spk_buf1, float* out_buf,
    volatile int* bar_count, volatile int* bar_sense
) {
    persistent_coop_b1_impl<float>(n, n_steps, output_mode, skip_zero, w_t, a, b, c, d, i_ext, v0, u0, spk_buf0, spk_buf1, out_buf, bar_count, bar_sense);
}

__global__ void persistent_coop_b1_f64(
    int n, int n_steps, int output_mode, int skip_zero,
    const double* w_t, const double* a, const double* b, const double* c, const double* d, const double* i_ext,
    const double* v0, const double* u0, double* spk_buf0, double* spk_buf1, double* out_buf,
    volatile int* bar_count, volatile int* bar_sense
) {
    persistent_coop_b1_impl<double>(n, n_steps, output_mode, skip_zero, w_t, a, b, c, d, i_ext, v0, u0, spk_buf0, spk_buf1, out_buf, bar_count, bar_sense);
}

__global__ void reset_state_f32(int n, int b_size, const float* v0, const float* u0, float* v, float* u) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int bi = blockIdx.y;
    if (i < n && bi < b_size) {
        size_t idx = (size_t)bi * n + i;
        v[idx] = v0[i];
        u[idx] = u0[i];
    }
}

__global__ void reset_state_f64(int n, int b_size, const double* v0, const double* u0, double* v, double* u) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int bi = blockIdx.y;
    if (i < n && bi < b_size) {
        size_t idx = (size_t)bi * n + i;
        v[idx] = v0[i];
        u[idx] = u0[i];
    }
}

} // extern "C"

#else // Host C++ driver

#include <cuda.h>
#include <nvrtc.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#define CHECK_CU(call) do { \
    CUresult _err = (call); \
    if (_err != CUDA_SUCCESS) { \
        const char* _msg = nullptr; \
        cuGetErrorString(_err, &_msg); \
        std::fprintf(stderr, "CUDA Driver error %d (%s) at %s:%d\n", (int)_err, _msg ? _msg : "?", __FILE__, __LINE__); \
        std::exit(2); \
    } \
} while (0)

#define CHECK_NVRTC(call) do { \
    nvrtcResult _err = (call); \
    if (_err != NVRTC_SUCCESS) { \
        std::fprintf(stderr, "NVRTC error %d (%s) at %s:%d\n", (int)_err, nvrtcGetErrorString(_err), __FILE__, __LINE__); \
        std::exit(2); \
    } \
} while (0)

static std::string read_file_str(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        std::fprintf(stderr, "Failed to open %s\n", path.c_str());
        std::exit(2);
    }
    return std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
}

template <typename T>
static void read_bin(const std::string& path, std::vector<T>& out, size_t expected_count) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        std::fprintf(stderr, "Failed to open binary %s\n", path.c_str());
        std::exit(2);
    }
    out.resize(expected_count);
    ifs.read(reinterpret_cast<char*>(out.data()), expected_count * sizeof(T));
    if (!ifs) {
        std::fprintf(stderr, "Short read on %s\n", path.c_str());
        std::exit(2);
    }
}

static void compute_stats(std::vector<double> times_ms, double& med, double& iqr, double& rtf) {
    std::sort(times_ms.begin(), times_ms.end());
    size_t m = times_ms.size();
    if (m == 0) { med = 0; iqr = 0; rtf = 0; return; }
    auto pct = [&](double p) -> double {
        double idx = p * (m - 1);
        size_t lo = (size_t)std::floor(idx);
        size_t hi = (size_t)std::ceil(idx);
        double frac = idx - lo;
        return times_ms[lo] * (1.0 - frac) + times_ms[hi] * frac;
    };
    med = pct(0.50);
    iqr = pct(0.75) - pct(0.25);
    rtf = (med > 0.0) ? (1000.0 / med) : 0.0;
}

int main(int argc, char** argv) {
    std::string inputs_dir = "/tmp/_temp_cudabench/scratch/inputs";
    std::string source_path = __FILE__;
    std::string dtype_str = "float32";
    std::string variant = "cuda_host_loop";
    std::string output_mode_str = "binned_spikes";
    std::string dump_gate_dir;
    int n = 100;
    int b_size = 1;
    int n_warm = 10;
    int n_steps = 10000;
    double gpp_build_ms = 0.0;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--inputs-dir" && i + 1 < argc) inputs_dir = argv[++i];
        else if (arg == "--source" && i + 1 < argc) source_path = argv[++i];
        else if (arg == "--dtype" && i + 1 < argc) dtype_str = argv[++i];
        else if (arg == "--variant" && i + 1 < argc) variant = argv[++i];
        else if (arg == "--output-mode" && i + 1 < argc) output_mode_str = argv[++i];
        else if (arg == "--dump-gate" && i + 1 < argc) dump_gate_dir = argv[++i];
        else if (arg == "--n" && i + 1 < argc) n = std::atoi(argv[++i]);
        else if (arg == "--b" && i + 1 < argc) b_size = std::atoi(argv[++i]);
        else if (arg == "--n-warm" && i + 1 < argc) n_warm = std::atoi(argv[++i]);
        else if (arg == "--n-steps" && i + 1 < argc) n_steps = std::atoi(argv[++i]);
        else if (arg == "--gpp-build-ms" && i + 1 < argc) gpp_build_ms = std::atof(argv[++i]);
    }

    int output_mode = (output_mode_str == "full_v") ? 1 : 0;
    bool is_f64 = (dtype_str == "float64");
    size_t elem_bytes = is_f64 ? sizeof(double) : sizeof(float);

    CHECK_CU(cuInit(0));
    CUdevice dev;
    CHECK_CU(cuDeviceGet(&dev, 0));
    int major = 0, minor = 0, num_sms = 0, l2_bytes = 0;
    CHECK_CU(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev));
    CHECK_CU(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev));
    CHECK_CU(cuDeviceGetAttribute(&num_sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev));
    CHECK_CU(cuDeviceGetAttribute(&l2_bytes, CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, dev));

    CUcontext ctx;
    CHECK_CU(cuCtxCreate(&ctx, 0, dev));

    // Compile CUDA kernels via NVRTC to CUBIN for device compute capability
    auto t_comp0 = std::chrono::steady_clock::now();
    std::string src = read_file_str(source_path);
    nvrtcProgram prog;
    CHECK_NVRTC(nvrtcCreateProgram(&prog, src.c_str(), "bench_cuda.cu", 0, nullptr, nullptr));
    std::string arch_opt = "--gpu-architecture=sm_" + std::to_string(major) + std::to_string(minor);
    std::vector<const char*> opts = {arch_opt.c_str(), "--std=c++17"};
    if (is_f64) {
        opts.push_back("--fmad=false");
    }
    nvrtcResult comp_res = nvrtcCompileProgram(prog, (int)opts.size(), opts.data());
    if (comp_res != NVRTC_SUCCESS) {
        size_t log_sz = 0;
        nvrtcGetProgramLogSize(prog, &log_sz);
        std::string log(log_sz, '\0');
        nvrtcGetProgramLog(prog, &log[0]);
        std::fprintf(stderr, "NVRTC compile failed:\n%s\n", log.c_str());
        std::exit(2);
    }
    size_t cubin_sz = 0;
    CHECK_NVRTC(nvrtcGetCUBINSize(prog, &cubin_sz));
    std::vector<char> cubin(cubin_sz);
    CHECK_NVRTC(nvrtcGetCUBIN(prog, cubin.data()));
    CHECK_NVRTC(nvrtcDestroyProgram(&prog));

    CUmodule mod;
    CHECK_CU(cuModuleLoadDataEx(&mod, cubin.data(), 0, nullptr, nullptr));
    auto t_comp1 = std::chrono::steady_clock::now();
    double nvrtc_ms = std::chrono::duration<double, std::milli>(t_comp1 - t_comp0).count();
    double compile_ms = gpp_build_ms + nvrtc_ms;

    // Early on-chip fit check for persistent variants
    int skip_zero = (variant == "cuda_persistent_skipzero") ? 1 : 0;
    bool is_persistent = (variant == "cuda_persistent" || variant == "cuda_persistent_skipzero");
    if (is_persistent) {
        if (b_size > 1) {
            // Batched persistent exceeds register/L2 on-chip budget
            std::printf("{\"compile_ms\": %.3f, \"skipped_reason\": \"does not fit on-chip\"}\n", compile_ms);
            CHECK_CU(cuCtxDestroy(ctx));
            return 0;
        }
        if ((size_t)2 * b_size * n * elem_bytes > (size_t)l2_bytes) {
            std::printf("{\"compile_ms\": %.3f, \"skipped_reason\": \"does not fit on-chip\"}\n", compile_ms);
            CHECK_CU(cuCtxDestroy(ctx));
            return 0;
        }
    }

    // Load binary inputs
    std::string bin_dir = inputs_dir + "/N" + std::to_string(n);
    std::string suf = is_f64 ? "f64" : "f32";

    CUdeviceptr d_wt = 0, d_params = 0, d_v = 0, d_u = 0, d_spk0 = 0, d_spk1 = 0, d_out = 0;
    CUdeviceptr d_bar_count = 0, d_bar_sense = 0;

    size_t wt_bytes = (size_t)n * n * elem_bytes;
    size_t vec_bytes = (size_t)n * elem_bytes;
    size_t state_bytes = (size_t)b_size * n * elem_bytes;
    size_t out_elems = (output_mode == 0) ? ((size_t)(n_steps / 10) * b_size * n) : ((size_t)n_steps * b_size * n);
    size_t out_bytes = out_elems * elem_bytes;

    CHECK_CU(cuMemAlloc(&d_wt, wt_bytes));
    CHECK_CU(cuMemAlloc(&d_params, 7 * vec_bytes));
    CHECK_CU(cuMemAlloc(&d_v, state_bytes));
    CHECK_CU(cuMemAlloc(&d_u, state_bytes));
    CHECK_CU(cuMemAlloc(&d_spk0, state_bytes));
    CHECK_CU(cuMemAlloc(&d_spk1, state_bytes));
    CHECK_CU(cuMemAlloc(&d_out, out_bytes));
    CHECK_CU(cuMemAlloc(&d_bar_count, sizeof(int)));
    CHECK_CU(cuMemAlloc(&d_bar_sense, sizeof(int)));

    if (is_f64) {
        std::vector<double> wt, params;
        read_bin(bin_dir + "/W_T_f64.bin", wt, (size_t)n * n);
        read_bin(bin_dir + "/params_f64.bin", params, (size_t)7 * n);
        CHECK_CU(cuMemcpyHtoD(d_wt, wt.data(), wt_bytes));
        CHECK_CU(cuMemcpyHtoD(d_params, params.data(), 7 * vec_bytes));
    } else {
        std::vector<float> wt, params;
        read_bin(bin_dir + "/W_T_f32.bin", wt, (size_t)n * n);
        read_bin(bin_dir + "/params_f32.bin", params, (size_t)7 * n);
        CHECK_CU(cuMemcpyHtoD(d_wt, wt.data(), wt_bytes));
        CHECK_CU(cuMemcpyHtoD(d_params, params.data(), 7 * vec_bytes));
    }

    CUdeviceptr d_a = d_params + 0 * vec_bytes;
    CUdeviceptr d_b = d_params + 1 * vec_bytes;
    CUdeviceptr d_c = d_params + 2 * vec_bytes;
    CUdeviceptr d_d = d_params + 3 * vec_bytes;
    CUdeviceptr d_ie = d_params + 4 * vec_bytes;
    CUdeviceptr d_v0 = d_params + 5 * vec_bytes;
    CUdeviceptr d_u0 = d_params + 6 * vec_bytes;

    CUfunction fn_reset = nullptr, fn_step = nullptr, fn_pers = nullptr;
    CHECK_CU(cuModuleGetFunction(&fn_reset, mod, is_f64 ? "reset_state_f64" : "reset_state_f32"));
    if (b_size == 1) {
        CHECK_CU(cuModuleGetFunction(&fn_step, mod, is_f64 ? "step_b1_f64" : "step_b1_f32"));
    } else {
        CHECK_CU(cuModuleGetFunction(&fn_step, mod, is_f64 ? "step_batched_f64" : "step_batched_f32"));
    }

    bool use_smem_pers = (is_persistent && n <= 100);
    if (is_persistent) {
        if (use_smem_pers) {
            CHECK_CU(cuModuleGetFunction(&fn_pers, mod, is_f64 ? "persistent_smem_b1_f64" : "persistent_smem_b1_f32"));
        } else {
            CHECK_CU(cuModuleGetFunction(&fn_pers, mod, is_f64 ? "persistent_coop_b1_f64" : "persistent_coop_b1_f32"));
            int block_sz = 128;
            int max_blocks_per_sm = 0;
            CHECK_CU(cuOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm, fn_pers, block_sz, 0));
            int max_coop_blocks = max_blocks_per_sm * num_sms;
            int needed_threads_min = (n + 7) / 8;
            int needed_blocks_min = (needed_threads_min + block_sz - 1) / block_sz;
            if (max_coop_blocks <= 0 || needed_blocks_min > max_coop_blocks) {
                std::printf("{\"compile_ms\": %.3f, \"skipped_reason\": \"does not fit on-chip\"}\n", compile_ms);
                CHECK_CU(cuCtxDestroy(ctx));
                return 0;
            }
        }
    }

    CUstream stream;
    CHECK_CU(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));

    auto reset_buffers = [&]() {
        int gx = (n + 255) / 256;
        void* r_args[] = {&n, &b_size, &d_v0, &d_u0, &d_v, &d_u};
        CHECK_CU(cuLaunchKernel(fn_reset, gx, b_size, 1, 256, 1, 1, 0, stream, r_args, nullptr));
        CHECK_CU(cuMemsetD8Async(d_spk0, 0, state_bytes, stream));
        CHECK_CU(cuMemsetD8Async(d_spk1, 0, state_bytes, stream));
        CHECK_CU(cuMemsetD8Async(d_out, 0, out_bytes, stream));
        CHECK_CU(cuMemsetD8Async(d_bar_count, 0, sizeof(int), stream));
        CHECK_CU(cuMemsetD8Async(d_bar_sense, 0, sizeof(int), stream));
    };

    auto launch_host_loop = [&](int steps) {
        if (b_size == 1) {
            int gx = (n + 255) / 256;
            for (int t = 0; t < steps; ++t) {
                CUdeviceptr spk_in = (t & 1) ? d_spk1 : d_spk0;
                CUdeviceptr spk_out = (t & 1) ? d_spk0 : d_spk1;
                void* args[] = {&n, &t, &output_mode, &d_wt, &d_a, &d_b, &d_c, &d_d, &d_ie, &d_v, &d_u, &spk_in, &spk_out, &d_out};
                CHECK_CU(cuLaunchKernel(fn_step, gx, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
            }
        } else {
            int gx = (n + 127) / 128;
            int gy = (b_size + 15) / 16;
            for (int t = 0; t < steps; ++t) {
                CUdeviceptr spk_in = (t & 1) ? d_spk1 : d_spk0;
                CUdeviceptr spk_out = (t & 1) ? d_spk0 : d_spk1;
                void* args[] = {&n, &b_size, &t, &output_mode, &d_wt, &d_a, &d_b, &d_c, &d_d, &d_ie, &d_v, &d_u, &spk_in, &spk_out, &d_out};
                CHECK_CU(cuLaunchKernel(fn_step, gx, gy, 1, 128, 1, 1, 0, stream, args, nullptr));
            }
        }
    };

    if (!dump_gate_dir.empty()) {
        reset_buffers();
        std::vector<char> host_s((size_t)n_steps * n * elem_bytes);
        if (b_size == 1) {
            int gx = (n + 255) / 256;
            for (int t = 0; t < n_steps; ++t) {
                CUdeviceptr spk_in = (t & 1) ? d_spk1 : d_spk0;
                CUdeviceptr spk_out = (t & 1) ? d_spk0 : d_spk1;
                void* args[] = {&n, &t, &output_mode, &d_wt, &d_a, &d_b, &d_c, &d_d, &d_ie, &d_v, &d_u, &spk_in, &spk_out, &d_out};
                CHECK_CU(cuLaunchKernel(fn_step, gx, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
                CHECK_CU(cuMemcpyDtoHAsync(host_s.data() + (size_t)t * n * elem_bytes, spk_out, (size_t)n * elem_bytes, stream));
            }
        }
        CHECK_CU(cuStreamSynchronize(stream));
        std::vector<char> host_out(out_bytes);
        CHECK_CU(cuMemcpyDtoH(host_out.data(), d_out, out_bytes));
        std::string v_path = dump_gate_dir + "/v_cuda_N" + std::to_string(n) + "_" + dtype_str + ".bin";
        std::string s_path = dump_gate_dir + "/s_cuda_N" + std::to_string(n) + "_" + dtype_str + ".bin";
        std::ofstream(v_path, std::ios::binary).write(host_out.data(), out_bytes);
        std::ofstream(s_path, std::ios::binary).write(host_s.data(), host_s.size());
        std::printf("{\"gate_dumped\": true, \"n\": %d, \"dtype\": \"%s\"}\n", n, dtype_str.c_str());
        CHECK_CU(cuCtxDestroy(ctx));
        return 0;
    }

    CUgraph graph = nullptr;
    CUgraphExec graph_exec = nullptr;
    if (variant == "cuda_graph") {
        CHECK_CU(cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_GLOBAL));
        launch_host_loop(n_steps);
        CHECK_CU(cuStreamEndCapture(stream, &graph));
        CHECK_CU(cuGraphInstantiate(&graph_exec, graph, 0));
    }

    int pers_grid = 1;
    int pers_block = 128;
    if (is_persistent && !use_smem_pers) {
        int max_blocks_per_sm = 0;
        CHECK_CU(cuOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm, fn_pers, pers_block, 0));
        int max_coop_blocks = max_blocks_per_sm * num_sms;
        int want_blocks = (n + pers_block - 1) / pers_block;
        pers_grid = std::min(want_blocks, max_coop_blocks);
    }

    auto run_once = [&]() {
        if (variant == "cuda_host_loop") {
            launch_host_loop(n_steps);
        } else if (variant == "cuda_graph") {
            CHECK_CU(cuGraphLaunch(graph_exec, stream));
        } else if (is_persistent) {
            if (use_smem_pers) {
                void* args[] = {&n, &n_steps, &output_mode, &skip_zero, &d_wt, &d_a, &d_b, &d_c, &d_d, &d_ie, &d_v0, &d_u0, &d_out};
                CHECK_CU(cuLaunchKernel(fn_pers, 1, 1, 1, pers_block, 1, 1, 0, stream, args, nullptr));
            } else {
                void* args[] = {&n, &n_steps, &output_mode, &skip_zero, &d_wt, &d_a, &d_b, &d_c, &d_d, &d_ie, &d_v0, &d_u0, &d_spk0, &d_spk1, &d_out, &d_bar_count, &d_bar_sense};
                CHECK_CU(cuLaunchCooperativeKernel(fn_pers, pers_grid, 1, 1, pers_block, 1, 1, 0, stream, args));
            }
        }
    };

    // 1 warmup run
    reset_buffers();
    run_once();
    CHECK_CU(cuStreamSynchronize(stream));

    CUevent ev_start, ev_stop;
    CHECK_CU(cuEventCreate(&ev_start, CU_EVENT_DEFAULT));
    CHECK_CU(cuEventCreate(&ev_stop, CU_EVENT_DEFAULT));

    std::vector<double> times_ms;
    times_ms.reserve(n_warm);
    for (int w = 0; w < n_warm; ++w) {
        reset_buffers();
        CHECK_CU(cuEventRecord(ev_start, stream));
        run_once();
        CHECK_CU(cuEventRecord(ev_stop, stream));
        CHECK_CU(cuEventSynchronize(ev_stop));
        float ms = 0.0f;
        CHECK_CU(cuEventElapsedTime(&ms, ev_start, ev_stop));
        times_ms.push_back((double)ms);
    }

    double med = 0.0, iqr = 0.0, rtf = 0.0;
    compute_stats(times_ms, med, iqr, rtf);
    std::printf("{\"compile_ms\": %.3f, \"median_ms\": %.3f, \"iqr_ms\": %.3f, \"rtf\": %.4f, \"skipped_reason\": null}\n",
                compile_ms, med, iqr, rtf);

    if (graph_exec) CHECK_CU(cuGraphExecDestroy(graph_exec));
    if (graph) CHECK_CU(cuGraphDestroy(graph));
    CHECK_CU(cuEventDestroy(ev_start));
    CHECK_CU(cuEventDestroy(ev_stop));
    CHECK_CU(cuStreamDestroy(stream));
    CHECK_CU(cuMemFree(d_wt));
    CHECK_CU(cuMemFree(d_params));
    CHECK_CU(cuMemFree(d_v));
    CHECK_CU(cuMemFree(d_u));
    CHECK_CU(cuMemFree(d_spk0));
    CHECK_CU(cuMemFree(d_spk1));
    CHECK_CU(cuMemFree(d_out));
    CHECK_CU(cuMemFree(d_bar_count));
    CHECK_CU(cuMemFree(d_bar_sense));
    CHECK_CU(cuModuleUnload(mod));
    CHECK_CU(cuCtxDestroy(ctx));
    return 0;
}

#endif // __CUDACC_RTC__

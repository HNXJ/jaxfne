// Native C++/CUDA benchmark for Izhikevich E/I 1000 ms (10,000 steps, dt = 0.1 ms).
//
// Variants:
//   - cuda_host       : standard host loop (cuBLAS GEMV/GEMM + elementwise update kernel)
//   - cuda_graph      : CUDA Graph capture of the full 10,000-step loop
//   - cuda_persistent : persistent warp-cooperative single-kernel loop (on-chip SMEM state,
//                       128-bit vectorized coalesced row dot products, cuLaunchCooperativeKernel)
//   - cuda_event      : event-driven CSC sparse kernel (warp-aggregated spike compaction +
//                       CSC outgoing synapse scatter via atomicAdd; persistent single-block
//                       SMEM or multi-block cooperative grid sync, with CUDA Graph fallback)
//
// Build (on hosts without nvcc driver binary, using NVIDIA CUDA 12.9 NVRTC + g++):
//   g++ -O3 -std=c++17 -x c++ bench_cuda.cu \
//       -I<cuda_rt>/include -I<cuda_nvcc>/include -I<cuda_cccl>/include \
//       -I<cublas>/include -I<nvrtc>/include \
//       -L<cuda_rt>/lib -L<cublas>/lib -L<nvrtc>/lib \
//       -Wl,-rpath,<cuda_rt>/lib:<cublas>/lib:<nvrtc>/lib \
//       -l:libcudart.so.12 -l:libcublas.so.12 -l:libnvrtc.so.12 -lcuda -o bench_cuda

#include <cuda.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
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
#include <map>
#include <sstream>
#include <string>
#include <vector>

#define CHECK_CUDA(call)                                                               \
    do {                                                                               \
        cudaError_t err__ = (call);                                                    \
        if (err__ != cudaSuccess) {                                                    \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,         \
                         cudaGetErrorString(err__));                                   \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

#define CHECK_CU(call)                                                                 \
    do {                                                                               \
        CUresult err__ = (call);                                                       \
        if (err__ != CUDA_SUCCESS) {                                                   \
            const char* s__ = nullptr;                                                 \
            cuGetErrorString(err__, &s__);                                             \
            std::fprintf(stderr, "CU driver error %s:%d: %s (%d)\n", __FILE__,         \
                         __LINE__, s__ ? s__ : "unknown", (int)err__);                 \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

#define CHECK_CUBLAS(call)                                                             \
    do {                                                                               \
        cublasStatus_t st__ = (call);                                                  \
        if (st__ != CUBLAS_STATUS_SUCCESS) {                                           \
            std::fprintf(stderr, "cuBLAS error %s:%d: status=%d\n", __FILE__,          \
                         __LINE__, (int)st__);                                         \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

#define CHECK_NVRTC(call)                                                              \
    do {                                                                               \
        nvrtcResult r__ = (call);                                                      \
        if (r__ != NVRTC_SUCCESS) {                                                    \
            std::fprintf(stderr, "NVRTC error %s:%d: %s\n", __FILE__, __LINE__,        \
                         nvrtcGetErrorString(r__));                                    \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

// -----------------------------------------------------------------------------
// Uncompressed .npz (ZIP STORED + .npy) loader — loads exact shared arrays.
// -----------------------------------------------------------------------------
static uint16_t rd16(const uint8_t* p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}
static uint32_t rd32(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static uint64_t rd64(const uint8_t* p) {
    return (uint64_t)rd32(p) | ((uint64_t)rd32(p + 4) << 32);
}

static std::map<std::string, std::vector<double>> load_npz_f64(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        std::fprintf(stderr, "Failed to open npz file: %s\n", path.c_str());
        std::exit(1);
    }
    std::streamsize fsize = ifs.tellg();
    if (fsize < 22) {
        std::fprintf(stderr, "Invalid npz file (too small): %s\n", path.c_str());
        std::exit(1);
    }

    std::streamsize tail_len = std::min<std::streamsize>(fsize, 65557);
    std::vector<uint8_t> tail((size_t)tail_len);
    ifs.seekg(fsize - tail_len, std::ios::beg);
    ifs.read(reinterpret_cast<char*>(tail.data()), tail_len);

    int64_t eocd_pos = -1;
    for (int64_t i = tail_len - 22; i >= 0; --i) {
        if (rd32(&tail[(size_t)i]) == 0x06054b50u) {
            eocd_pos = i;
            break;
        }
    }
    if (eocd_pos < 0) {
        std::fprintf(stderr, "ZIP EOCD not found in %s\n", path.c_str());
        std::exit(1);
    }

    uint16_t num_entries = rd16(&tail[(size_t)eocd_pos + 10]);
    uint32_t cd_size = rd32(&tail[(size_t)eocd_pos + 12]);
    uint32_t cd_offset = rd32(&tail[(size_t)eocd_pos + 16]);

    uint64_t cd_off64 = cd_offset;
    uint64_t cd_size64 = cd_size;
    uint64_t n_ent64 = num_entries;
    if (cd_offset == 0xFFFFFFFFu || cd_size == 0xFFFFFFFFu || num_entries == 0xFFFFu) {
        if (eocd_pos >= 20 && rd32(&tail[(size_t)eocd_pos - 20]) == 0x07064b50u) {
            uint64_t z64_eocd_off = rd64(&tail[(size_t)eocd_pos - 12]);
            uint8_t z64_hdr[56];
            ifs.seekg((std::streamoff)z64_eocd_off, std::ios::beg);
            ifs.read(reinterpret_cast<char*>(z64_hdr), 56);
            if (rd32(z64_hdr) == 0x06064b50u) {
                n_ent64 = rd64(z64_hdr + 32);
                cd_size64 = rd64(z64_hdr + 40);
                cd_off64 = rd64(z64_hdr + 48);
            }
        }
    }

    std::vector<uint8_t> cd((size_t)cd_size64);
    ifs.seekg((std::streamoff)cd_off64, std::ios::beg);
    ifs.read(reinterpret_cast<char*>(cd.data()), (std::streamsize)cd_size64);

    std::map<std::string, std::vector<double>> result;
    size_t pos = 0;
    for (uint64_t e = 0; e < n_ent64; ++e) {
        if (pos + 46 > cd.size() || rd32(&cd[pos]) != 0x02014b50u) {
            std::fprintf(stderr, "Corrupt ZIP central directory in %s\n", path.c_str());
            std::exit(1);
        }
        uint16_t method = rd16(&cd[pos + 10]);
        uint64_t uncomp_size = rd32(&cd[pos + 24]);
        uint16_t name_len = rd16(&cd[pos + 28]);
        uint16_t extra_len = rd16(&cd[pos + 30]);
        uint16_t comment_len = rd16(&cd[pos + 32]);
        uint64_t local_off = rd32(&cd[pos + 42]);

        std::string name(reinterpret_cast<const char*>(&cd[pos + 46]), name_len);

        size_t ex_pos = pos + 46 + name_len;
        size_t ex_end = ex_pos + extra_len;
        while (ex_pos + 4 <= ex_end) {
            uint16_t hid = rd16(&cd[ex_pos]);
            uint16_t hsz = rd16(&cd[ex_pos + 2]);
            ex_pos += 4;
            if (hid == 0x0001u) {
                size_t p = ex_pos;
                if (uncomp_size == 0xFFFFFFFFu && p + 8 <= ex_pos + hsz) {
                    uncomp_size = rd64(&cd[p]);
                    p += 8;
                }
                if (rd32(&cd[pos + 20]) == 0xFFFFFFFFu && p + 8 <= ex_pos + hsz) {
                    p += 8;
                }
                if (local_off == 0xFFFFFFFFu && p + 8 <= ex_pos + hsz) {
                    local_off = rd64(&cd[p]);
                    p += 8;
                }
            }
            ex_pos += hsz;
        }
        pos += 46 + name_len + extra_len + comment_len;

        if (method != 0) {
            std::fprintf(stderr, "NPZ entry %s is compressed (method=%u); expected uncompressed savez\n",
                         name.c_str(), method);
            std::exit(1);
        }

        uint8_t lfh[30];
        ifs.seekg((std::streamoff)local_off, std::ios::beg);
        ifs.read(reinterpret_cast<char*>(lfh), 30);
        if (rd32(lfh) != 0x04034b50u) {
            std::fprintf(stderr, "Bad local file header for %s\n", name.c_str());
            std::exit(1);
        }
        uint16_t l_name_len = rd16(lfh + 26);
        uint16_t l_extra_len = rd16(lfh + 28);
        uint64_t npy_off = local_off + 30 + l_name_len + l_extra_len;

        uint8_t npy_pre[12];
        ifs.seekg((std::streamoff)npy_off, std::ios::beg);
        ifs.read(reinterpret_cast<char*>(npy_pre), 12);
        if (npy_pre[0] != 0x93 || std::memcmp(npy_pre + 1, "NUMPY", 5) != 0) {
            std::fprintf(stderr, "Invalid NPY magic for %s\n", name.c_str());
            std::exit(1);
        }
        uint8_t major = npy_pre[6];
        uint32_t hdr_len = (major == 1) ? rd16(npy_pre + 8) : rd32(npy_pre + 8);
        uint64_t preamble_len = (major == 1) ? 10 : 12;
        uint64_t data_off = npy_off + preamble_len + hdr_len;
        uint64_t data_bytes = uncomp_size - (preamble_len + hdr_len);
        if (data_bytes % sizeof(double) != 0) {
            std::fprintf(stderr, "Unexpected byte size %llu for float64 array %s\n",
                         (unsigned long long)data_bytes, name.c_str());
            std::exit(1);
        }

        std::string key = name;
        if (key.size() > 4 && key.substr(key.size() - 4) == ".npy") {
            key = key.substr(0, key.size() - 4);
        }
        std::vector<double> vec((size_t)(data_bytes / sizeof(double)));
        ifs.seekg((std::streamoff)data_off, std::ios::beg);
        ifs.read(reinterpret_cast<char*>(vec.data()), (std::streamsize)data_bytes);
        result[key] = std::move(vec);
    }
    return result;
}

template <typename T>
static void save_npy_2d(const std::string& path, const T* data, int rows, int cols, const char* descr) {
    std::ostringstream hdr;
    hdr << "{'descr': '" << descr << "', 'fortran_order': False, 'shape': (" << rows << ", " << cols << "), }";
    std::string h = hdr.str();
    while ((10 + h.size() + 1) % 64 != 0) h.push_back(' ');
    h.push_back('\n');

    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) {
        std::fprintf(stderr, "Failed to open output npy: %s\n", path.c_str());
        std::exit(1);
    }
    uint8_t pre[10] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0,
                       (uint8_t)(h.size() & 0xFF), (uint8_t)((h.size() >> 8) & 0xFF)};
    ofs.write(reinterpret_cast<const char*>(pre), 10);
    ofs.write(h.data(), (std::streamsize)h.size());
    ofs.write(reinterpret_cast<const char*>(data), (std::streamsize)((size_t)rows * (size_t)cols * sizeof(T)));
}

// -----------------------------------------------------------------------------
// CUDA C++ Device Kernel Source (compiled via NVRTC to native sm_XX CUBIN)
// -----------------------------------------------------------------------------
static const char* kCudaKernelsSrc = R"CUDA(
typedef int int32_t;

template <typename T>
__device__ __forceinline__ T ld_global_cg(const T* ptr);

template <>
__device__ __forceinline__ float ld_global_cg<float>(const float* ptr) {
    float val;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(val) : "l"(ptr));
    return val;
}

template <>
__device__ __forceinline__ double ld_global_cg<double>(const double* ptr) {
    double val;
    asm volatile("ld.global.cg.f64 %0, [%1];" : "=d"(val) : "l"(ptr));
    return val;
}

template <typename T>
__device__ __forceinline__ T warp_dot(const T* __restrict__ w_row, const T* __restrict__ s_smem, int N_pad, int lane);

template <>
__device__ __forceinline__ float warp_dot<float>(const float* __restrict__ w_row, const float* __restrict__ s_smem, int N_pad, int lane) {
    const float4* w4 = reinterpret_cast<const float4*>(w_row);
    const float4* s4 = reinterpret_cast<const float4*>(s_smem);
    int n4 = N_pad >> 2;
    float acc = 0.0f;
    for (int k = lane; k < n4; k += 32) {
        float4 wv = w4[k];
        float4 sv = s4[k];
        acc += wv.x * sv.x;
        acc += wv.y * sv.y;
        acc += wv.z * sv.z;
        acc += wv.w * sv.w;
    }
    acc += __shfl_down_sync(0xffffffffu, acc, 16);
    acc += __shfl_down_sync(0xffffffffu, acc, 8);
    acc += __shfl_down_sync(0xffffffffu, acc, 4);
    acc += __shfl_down_sync(0xffffffffu, acc, 2);
    acc += __shfl_down_sync(0xffffffffu, acc, 1);
    return acc;
}

template <>
__device__ __forceinline__ double warp_dot<double>(const double* __restrict__ w_row, const double* __restrict__ s_smem, int N_pad, int lane) {
    const double2* w2 = reinterpret_cast<const double2*>(w_row);
    const double2* s2 = reinterpret_cast<const double2*>(s_smem);
    int n2 = N_pad >> 1;
    double acc = 0.0;
    for (int k = lane; k < n2; k += 32) {
        double2 wv = w2[k];
        double2 sv = s2[k];
        acc += wv.x * sv.x;
        acc += wv.y * sv.y;
    }
    acc += __shfl_down_sync(0xffffffffu, acc, 16);
    acc += __shfl_down_sync(0xffffffffu, acc, 8);
    acc += __shfl_down_sync(0xffffffffu, acc, 4);
    acc += __shfl_down_sync(0xffffffffu, acc, 2);
    acc += __shfl_down_sync(0xffffffffu, acc, 1);
    return acc;
}

template <typename T>
__device__ __forceinline__ void izh_update(
    T& v, T& u, T a, T b, T c, T d, T i_ext, T syn, bool& fired_out
) {
    T i_tot = i_ext + syn;
    T dv = (T(0.04) * v + T(5.0)) * v + T(140.0) - u + i_tot;
    T du = a * (b * v - u);
    T v_next = v + T(0.1) * dv;
    T u_next = u + T(0.1) * du;
    bool fired = (v_next >= T(30.0));
    v = fired ? c : v_next;
    u = fired ? (u_next + d) : u_next;
    fired_out = fired;
}

template <typename T>
__device__ void init_state_impl(
    const T* __restrict__ v0,
    const T* __restrict__ u0,
    T* __restrict__ v,
    T* __restrict__ u,
    T* __restrict__ s,
    int N,
    int B
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * N;
    if (idx >= total) return;
    int b = idx / N;
    int i = idx - b * N;
    v[idx] = (B == 1) ? v0[i] : (v0[i] + T(0.01) * T(b));
    u[idx] = u0[i];
    s[idx] = T(0.0);
}

template <typename T>
__device__ void step_update_impl(
    T* __restrict__ v_arr,
    T* __restrict__ u_arr,
    T* __restrict__ s_arr,
    const T* __restrict__ isyn_arr,
    const T* __restrict__ a_arr,
    const T* __restrict__ b_arr,
    const T* __restrict__ c_arr,
    const T* __restrict__ d_arr,
    const T* __restrict__ iext_arr,
    int32_t* __restrict__ bin_acc,
    int32_t* __restrict__ binned_out,
    T* __restrict__ v_trace_out,
    T* __restrict__ s_trace_out,
    int N,
    int B,
    int step_idx,
    int out_mode
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * N;
    if (idx >= total) return;
    int i = idx % N;

    T v = v_arr[idx];
    T u = u_arr[idx];
    bool fired = false;
    izh_update<T>(v, u, a_arr[i], b_arr[i], c_arr[i], d_arr[i], iext_arr[i], isyn_arr[idx], fired);
    T spk = fired ? T(1.0) : T(0.0);

    v_arr[idx] = v;
    u_arr[idx] = u;
    s_arr[idx] = spk;

    if (out_mode == 0) {
        int sub = step_idx % 10;
        int32_t acc = (sub == 0) ? (int32_t)fired : (bin_acc[idx] + (int32_t)fired);
        if (sub == 9) {
            int bin_idx = step_idx / 10;
            binned_out[(size_t)bin_idx * (size_t)total + (size_t)idx] = acc;
        } else {
            bin_acc[idx] = acc;
        }
    } else if (out_mode == 1) {
        v_trace_out[(size_t)step_idx * (size_t)total + (size_t)idx] = v;
    } else if (out_mode == 2) {
        v_trace_out[(size_t)step_idx * (size_t)total + (size_t)idx] = v;
        s_trace_out[(size_t)step_idx * (size_t)total + (size_t)idx] = spk;
    }
}

// Persistent warp-cooperative single-kernel loop.
// Supports both single-block-per-batch (blocks_per_batch == 1, zero global sync,
// double-buffered spikes in shared memory) and multi-block cooperative launch
// (blocks_per_batch > 1 across SMs, L2 double-buffered spikes + sense-reversing barrier).
// Neuron state (v, u, a, b, c, d, I_ext, bin_acc) stays 100% on-chip in shared memory
// for all 10,000 steps; W_pad rows are streamed with 128-bit coalesced warp dot products.
template <typename T>
__device__ void persistent_warp_impl(
    const T* __restrict__ W_pad,
    const T* __restrict__ a_arr,
    const T* __restrict__ b_arr,
    const T* __restrict__ c_arr,
    const T* __restrict__ d_arr,
    const T* __restrict__ iext_arr,
    const T* __restrict__ v0_arr,
    const T* __restrict__ u0_arr,
    T* __restrict__ s_buf0,
    T* __restrict__ s_buf1,
    int* __restrict__ barrier_cnt,
    volatile int* __restrict__ barrier_sense,
    int32_t* __restrict__ binned_out,
    T* __restrict__ v_trace_out,
    T* __restrict__ s_trace_out,
    int N,
    int N_pad,
    int B,
    int blocks_per_batch,
    int n_steps,
    int out_mode
) {
    extern __shared__ unsigned char smem_raw[];
    int b_idx = blockIdx.x / blocks_per_batch;
    int local_blk = blockIdx.x - b_idx * blocks_per_batch;

    int per_blk = (N + blocks_per_batch - 1) / blocks_per_batch;
    int i_start = local_blk * per_blk;
    int i_end = i_start + per_blk;
    if (i_end > N) i_end = N;
    int local_n = (i_end > i_start) ? (i_end - i_start) : 0;

    // Shared memory layout (all aligned to 16 bytes via N_pad multiple of 32):
    //   blocks_per_batch == 1: s_smem0[N_pad], s_smem1[N_pad], then 7*local_n T + local_n int32
    //   blocks_per_batch >  1: s_smem0[N_pad],                 then 7*local_n T + local_n int32
    T* s_smem0 = reinterpret_cast<T*>(smem_raw);
    T* s_smem1 = (blocks_per_batch == 1) ? (s_smem0 + N_pad) : s_smem0;
    T* state_base = (blocks_per_batch == 1) ? (s_smem0 + 2 * N_pad) : (s_smem0 + N_pad);

    T* v_sm    = state_base + 0 * local_n;
    T* u_sm    = state_base + 1 * local_n;
    T* a_sm    = state_base + 2 * local_n;
    T* b_sm    = state_base + 3 * local_n;
    T* c_sm    = state_base + 4 * local_n;
    T* d_sm    = state_base + 5 * local_n;
    T* iext_sm = state_base + 6 * local_n;
    int32_t* bin_sm = reinterpret_cast<int32_t*>(state_base + 7 * local_n);

    // Initialize shared-memory neuron state and padded spike buffers.
    for (int li = threadIdx.x; li < local_n; li += blockDim.x) {
        int i = i_start + li;
        v_sm[li] = (B == 1) ? v0_arr[i] : (v0_arr[i] + T(0.01) * T(b_idx));
        u_sm[li] = u0_arr[i];
        a_sm[li] = a_arr[i];
        b_sm[li] = b_arr[i];
        c_sm[li] = c_arr[i];
        d_sm[li] = d_arr[i];
        iext_sm[li] = iext_arr[i];
        bin_sm[li] = 0;
        if (blocks_per_batch > 1) {
            s_buf0[(size_t)b_idx * N + i] = T(0.0);
        }
    }
    for (int k = threadIdx.x; k < N_pad; k += blockDim.x) {
        s_smem0[k] = T(0.0);
        if (blocks_per_batch == 1) s_smem1[k] = T(0.0);
    }

    int local_sense = 0;
    __syncthreads();
    if (blocks_per_batch > 1) {
        __threadfence();
        if (threadIdx.x == 0) {
            local_sense = 1;
            int arrived = atomicAdd(&barrier_cnt[b_idx], 1) + 1;
            if (arrived == blocks_per_batch) {
                barrier_cnt[b_idx] = 0;
                __threadfence();
                barrier_sense[b_idx] = local_sense;
            } else {
                while (barrier_sense[b_idx] != local_sense) {
                    __nanosleep(32);
                }
            }
        }
        __syncthreads();
    }

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n_warps = blockDim.x >> 5;
    size_t total = (size_t)B * (size_t)N;
    size_t batch_off = (size_t)b_idx * (size_t)N;

    for (int step = 0; step < n_steps; ++step) {
        T* s_in_smem = nullptr;
        T* s_out_smem = nullptr;
        T* s_out_glob = nullptr;

        if (blocks_per_batch == 1) {
            s_in_smem  = ((step & 1) == 0) ? s_smem0 : s_smem1;
            s_out_smem = ((step & 1) == 0) ? s_smem1 : s_smem0;
        } else {
            const T* s_in_glob = ((step & 1) == 0) ? (s_buf0 + batch_off) : (s_buf1 + batch_off);
            s_out_glob         = ((step & 1) == 0) ? (s_buf1 + batch_off) : (s_buf0 + batch_off);
            for (int k = threadIdx.x; k < N; k += blockDim.x) {
                s_smem0[k] = ld_global_cg<T>(s_in_glob + k);
            }
            s_in_smem = s_smem0;
            __syncthreads();
        }

        for (int li = warp_id; li < local_n; li += n_warps) {
            int i = i_start + li;
            const T* w_row = W_pad + (size_t)i * (size_t)N_pad;
            T syn = warp_dot<T>(w_row, s_in_smem, N_pad, lane);

            if (lane == 0) {
                T v = v_sm[li];
                T u = u_sm[li];
                bool fired = false;
                izh_update<T>(v, u, a_sm[li], b_sm[li], c_sm[li], d_sm[li], iext_sm[li], syn, fired);
                T spk = fired ? T(1.0) : T(0.0);
                v_sm[li] = v;
                u_sm[li] = u;

                if (blocks_per_batch == 1) {
                    s_out_smem[i] = spk;
                } else {
                    s_out_glob[i] = spk;
                }

                if (out_mode == 0) {
                    int32_t acc = bin_sm[li] + (int32_t)fired;
                    if ((step % 10) == 9) {
                        binned_out[(size_t)(step / 10) * total + batch_off + (size_t)i] = acc;
                        bin_sm[li] = 0;
                    } else {
                        bin_sm[li] = acc;
                    }
                } else if (out_mode == 1) {
                    v_trace_out[(size_t)step * total + batch_off + (size_t)i] = v;
                } else if (out_mode == 2) {
                    v_trace_out[(size_t)step * total + batch_off + (size_t)i] = v;
                    s_trace_out[(size_t)step * total + batch_off + (size_t)i] = spk;
                }
            }
        }

        __syncthreads();
        if (blocks_per_batch > 1) {
            __threadfence();
            if (threadIdx.x == 0) {
                local_sense += 1;
                int arrived = atomicAdd(&barrier_cnt[b_idx], 1) + 1;
                if (arrived == blocks_per_batch) {
                    barrier_cnt[b_idx] = 0;
                    __threadfence();
                    barrier_sense[b_idx] = local_sense;
                } else {
                    while (barrier_sense[b_idx] != local_sense) {
                        __nanosleep(32);
                    }
                }
            }
            __syncthreads();
        }
    }
}

// Persistent single-block kernel for small N (N <= 128): 1 block per batch item,
// 1 thread per neuron (registers for v, u, a, b, c, d, I_ext), zero global sync.
// When W_T + s_smem fits in shared memory (e.g. N=100 FP32: 40.4 KB <= 48 KB),
// caches the entire weight matrix in SMEM for all 10,000 steps.
template <typename T>
__device__ void persistent_small_impl(
    const T* __restrict__ W_T,
    const T* __restrict__ a_arr,
    const T* __restrict__ b_arr,
    const T* __restrict__ c_arr,
    const T* __restrict__ d_arr,
    const T* __restrict__ iext_arr,
    const T* __restrict__ v0_arr,
    const T* __restrict__ u0_arr,
    int32_t* __restrict__ binned_out,
    T* __restrict__ v_trace_out,
    T* __restrict__ s_trace_out,
    int N,
    int B,
    int n_steps,
    int out_mode,
    int cache_w_in_smem
) {
    extern __shared__ unsigned char smem_raw[];
    T* s_smem = reinterpret_cast<T*>(smem_raw);
    T* w_smem = s_smem + N;

    int b_idx = blockIdx.x;
    int i = threadIdx.x;
    bool active = (i < N);

    if (cache_w_in_smem) {
        int total_w = N * N;
        for (int k = threadIdx.x; k < total_w; k += blockDim.x) {
            w_smem[k] = W_T[k];
        }
    }

    T v = T(0.0), u = T(0.0), a = T(0.0), b = T(0.0), c = T(0.0), d = T(0.0), i_ext = T(0.0);
    if (active) {
        v = (B == 1) ? v0_arr[i] : (v0_arr[i] + T(0.01) * T(b_idx));
        u = u0_arr[i];
        a = a_arr[i];
        b = b_arr[i];
        c = c_arr[i];
        d = d_arr[i];
        i_ext = iext_arr[i];
        s_smem[i] = T(0.0);
    }
    __syncthreads();

    const T* w_src = cache_w_in_smem ? w_smem : W_T;
    int32_t bin_acc = 0;
    size_t total = (size_t)B * (size_t)N;
    size_t base_idx = (size_t)b_idx * (size_t)N + (size_t)i;

    for (int step = 0; step < n_steps; ++step) {
        T syn = T(0.0);
        if (active) {
            const T* col = w_src + i;
            int j = 0;
            for (; j + 3 < N; j += 4) {
                syn += col[(j + 0) * N] * s_smem[j + 0];
                syn += col[(j + 1) * N] * s_smem[j + 1];
                syn += col[(j + 2) * N] * s_smem[j + 2];
                syn += col[(j + 3) * N] * s_smem[j + 3];
            }
            for (; j < N; ++j) {
                syn += col[j * N] * s_smem[j];
            }
        }
        __syncthreads();

        if (active) {
            bool fired = false;
            izh_update<T>(v, u, a, b, c, d, i_ext, syn, fired);
            T spk = fired ? T(1.0) : T(0.0);
            s_smem[i] = spk;

            if (out_mode == 0) {
                bin_acc += (int32_t)fired;
                if ((step % 10) == 9) {
                    binned_out[(size_t)(step / 10) * total + base_idx] = bin_acc;
                    bin_acc = 0;
                }
            } else if (out_mode == 1) {
                v_trace_out[(size_t)step * total + base_idx] = v;
            } else if (out_mode == 2) {
                v_trace_out[(size_t)step * total + base_idx] = v;
                s_trace_out[(size_t)step * total + base_idx] = spk;
            }
        }
        __syncthreads();
    }
}

// Event-driven CSC sparse kernels (B = 1):
//   1) event_single_block_impl: 1 block of 1024 threads, I_syn[N] and spk_list[N] in SMEM,
//      v/u/bin_acc in registers (up to 4 neurons/thread -> N <= 4096 when SMEM <= 48 KB),
//      zero global grid syncs.
//   2) event_coop_impl: multi-block persistent cooperative kernel across SMs with sense-
//      reversing global grid barrier, global I_syn[N] & spk_list[N] (e.g. N = 10000).
//   3) event_step_update_impl + event_scatter_impl: 2-kernel-per-step CUDA Graph fallback.

template <typename T>
__device__ void event_single_block_impl(
    const int32_t* __restrict__ col_ptr,
    const int32_t* __restrict__ row_idx,
    const T* __restrict__ col_val,
    const T* __restrict__ a_arr,
    const T* __restrict__ b_arr,
    const T* __restrict__ c_arr,
    const T* __restrict__ d_arr,
    const T* __restrict__ iext_arr,
    const T* __restrict__ v0_arr,
    const T* __restrict__ u0_arr,
    int32_t* __restrict__ binned_out,
    T* __restrict__ v_trace_out,
    T* __restrict__ s_trace_out,
    int N,
    int n_steps,
    int out_mode
) {
    extern __shared__ unsigned char smem_raw[];
    // Layout: isyn_sm[N] (aligned), spk_list[N], spk_count[2]
    T* isyn_sm = reinterpret_cast<T*>(smem_raw);
    int32_t* spk_list = reinterpret_cast<int32_t*>(isyn_sm + N);
    int32_t* spk_counts = spk_list + N;

    constexpr int MAX_LOCAL = 4;
    T v_reg[MAX_LOCAL];
    T u_reg[MAX_LOCAL];
    int32_t bin_reg[MAX_LOCAL];

    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int n_local = 0;
    for (int i = tid; i < N; i += bdim) {
        v_reg[n_local] = v0_arr[i];
        u_reg[n_local] = u0_arr[i];
        bin_reg[n_local] = 0;
        isyn_sm[i] = T(0.0);
        n_local++;
    }
    if (tid < 2) {
        spk_counts[tid] = 0;
    }
    __syncthreads();

    int n_iters = (N + bdim - 1) / bdim;
    int n_warps = bdim >> 5;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    for (int step = 0; step < n_steps; ++step) {
        int cur = step & 1;
        int nxt = cur ^ 1;
        int32_t* spk_count_ptr = &spk_counts[cur];
        if (tid == 0) {
            spk_counts[nxt] = 0;
        }

        // Phase 1: neuron update + clear isyn_sm + warp-aggregated spike compaction
        for (int k = 0; k < n_iters; ++k) {
            int i = tid + k * bdim;
            bool fired = false;
            if (i < N) {
                T syn = isyn_sm[i];
                isyn_sm[i] = T(0.0);
                T v = v_reg[k];
                T u = u_reg[k];
                izh_update<T>(v, u, a_arr[i], b_arr[i], c_arr[i], d_arr[i], iext_arr[i], syn, fired);
                v_reg[k] = v;
                u_reg[k] = u;

                if (out_mode == 0) {
                    int32_t acc = bin_reg[k] + (int32_t)fired;
                    if ((step % 10) == 9) {
                        binned_out[(size_t)(step / 10) * (size_t)N + (size_t)i] = acc;
                        bin_reg[k] = 0;
                    } else {
                        bin_reg[k] = acc;
                    }
                } else if (out_mode == 1) {
                    v_trace_out[(size_t)step * (size_t)N + (size_t)i] = v;
                } else if (out_mode == 2) {
                    v_trace_out[(size_t)step * (size_t)N + (size_t)i] = v;
                    s_trace_out[(size_t)step * (size_t)N + (size_t)i] = fired ? T(1.0) : T(0.0);
                }
            }

            // Warp-aggregated atomic compaction of active spike indices (all 32 lanes converge)
            unsigned mask = __ballot_sync(0xffffffffu, fired);
            if (mask != 0u) {
                int warp_cnt = __popc(mask);
                int warp_base = 0;
                if (lane == 0) {
                    warp_base = atomicAdd(spk_count_ptr, warp_cnt);
                }
                warp_base = __shfl_sync(0xffffffffu, warp_base, 0);
                if (fired) {
                    int local_off = __popc(mask & ((1u << lane) - 1u));
                    spk_list[warp_base + local_off] = i;
                }
            }
        }
        __syncthreads();

        // Phase 2: scatter outgoing CSC lists for active spikes into isyn_sm
        int n_spk = *spk_count_ptr;
        if (n_spk > 0 && step + 1 < n_steps) {
            int wps = (n_spk <= 4) ? 8 : ((n_spk <= 8) ? 4 : ((n_spk <= 16) ? 2 : 1));
            int groups = n_warps / wps;
            int grp_id = warp_id / wps;
            int grp_lane = (warp_id % wps) * 32 + lane;
            int grp_stride = wps * 32;
            for (int s_idx = grp_id; s_idx < n_spk; s_idx += groups) {
                int pre = spk_list[s_idx];
                int start = col_ptr[pre];
                int end = col_ptr[pre + 1];
                for (int e = start + grp_lane; e < end; e += grp_stride) {
                    atomicAdd(&isyn_sm[row_idx[e]], col_val[e]);
                }
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void grid_barrier_sync(
    int* __restrict__ barrier_cnt,
    volatile int* __restrict__ barrier_sense,
    int n_blocks,
    int& local_sense
) {
    __syncthreads();
    __threadfence();
    if (threadIdx.x == 0) {
        local_sense += 1;
        int arrived = atomicAdd(barrier_cnt, 1) + 1;
        if (arrived == n_blocks) {
            *barrier_cnt = 0;
            __threadfence();
            *barrier_sense = local_sense;
        } else {
            while (*barrier_sense != local_sense) {
                __nanosleep(32);
            }
        }
    }
    __syncthreads();
}

template <typename T>
__device__ void event_coop_impl(
    const int32_t* __restrict__ col_ptr,
    const int32_t* __restrict__ row_idx,
    const T* __restrict__ col_val,
    const T* __restrict__ a_arr,
    const T* __restrict__ b_arr,
    const T* __restrict__ c_arr,
    const T* __restrict__ d_arr,
    const T* __restrict__ iext_arr,
    const T* __restrict__ v0_arr,
    const T* __restrict__ u0_arr,
    T* __restrict__ v_glob,
    T* __restrict__ u_glob,
    T* __restrict__ isyn_glob,
    int32_t* __restrict__ bin_glob,
    int32_t* __restrict__ spk_list,
    int32_t* __restrict__ spk_count_ptr,
    int* __restrict__ barrier_cnt,
    volatile int* __restrict__ barrier_sense,
    int32_t* __restrict__ binned_out,
    T* __restrict__ v_trace_out,
    T* __restrict__ s_trace_out,
    int N,
    int n_steps,
    int out_mode
) {
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int bid = blockIdx.x;
    int gdim = gridDim.x;
    int global_tid = bid * bdim + tid;
    int global_stride = gdim * bdim;

    for (int i = global_tid; i < N; i += global_stride) {
        v_glob[i] = v0_arr[i];
        u_glob[i] = u0_arr[i];
        isyn_glob[i] = T(0.0);
        bin_glob[i] = 0;
    }
    if (global_tid < 2) {
        spk_count_ptr[global_tid] = 0;
    }

    int local_sense = 0;
    grid_barrier_sync(barrier_cnt, barrier_sense, gdim, local_sense);

    int n_iters = (N + global_stride - 1) / global_stride;
    int warps_per_blk = bdim >> 5;
    int total_warps = gdim * warps_per_blk;
    int global_warp = bid * warps_per_blk + (tid >> 5);
    int lane = tid & 31;

    for (int step = 0; step < n_steps; ++step) {
        int cur = step & 1;
        int nxt = cur ^ 1;
        int32_t* cur_cnt = &spk_count_ptr[cur];
        if (global_tid == 0) {
            spk_count_ptr[nxt] = 0;
        }

        // Phase 1: neuron update + clear isyn + warp-aggregated spike compaction
        for (int k = 0; k < n_iters; ++k) {
            int i = global_tid + k * global_stride;
            bool fired = false;
            if (i < N) {
                T syn = isyn_glob[i];
                isyn_glob[i] = T(0.0);
                T v = v_glob[i];
                T u = u_glob[i];
                izh_update<T>(v, u, a_arr[i], b_arr[i], c_arr[i], d_arr[i], iext_arr[i], syn, fired);
                v_glob[i] = v;
                u_glob[i] = u;

                if (out_mode == 0) {
                    int32_t acc = bin_glob[i] + (int32_t)fired;
                    if ((step % 10) == 9) {
                        binned_out[(size_t)(step / 10) * (size_t)N + (size_t)i] = acc;
                        bin_glob[i] = 0;
                    } else {
                        bin_glob[i] = acc;
                    }
                } else if (out_mode == 1) {
                    v_trace_out[(size_t)step * (size_t)N + (size_t)i] = v;
                } else if (out_mode == 2) {
                    v_trace_out[(size_t)step * (size_t)N + (size_t)i] = v;
                    s_trace_out[(size_t)step * (size_t)N + (size_t)i] = fired ? T(1.0) : T(0.0);
                }
            }

            unsigned mask = __ballot_sync(0xffffffffu, fired);
            if (mask != 0u) {
                int warp_cnt = __popc(mask);
                int warp_base = 0;
                if (lane == 0) {
                    warp_base = atomicAdd(cur_cnt, warp_cnt);
                }
                warp_base = __shfl_sync(0xffffffffu, warp_base, 0);
                if (fired) {
                    int local_off = __popc(mask & ((1u << lane) - 1u));
                    spk_list[warp_base + local_off] = i;
                }
            }
        }

        grid_barrier_sync(barrier_cnt, barrier_sense, gdim, local_sense);

        // Phase 2: CSC scatter
        int n_spk = *cur_cnt;
        if (n_spk > 0 && step + 1 < n_steps) {
            int wps = (n_spk * 8 <= total_warps) ? 8 : ((n_spk * 4 <= total_warps) ? 4 : ((n_spk * 2 <= total_warps) ? 2 : 1));
            int groups = total_warps / wps;
            int grp_id = global_warp / wps;
            int grp_lane = (global_warp % wps) * 32 + lane;
            int grp_stride = wps * 32;
            for (int s_idx = grp_id; s_idx < n_spk; s_idx += groups) {
                int pre = spk_list[s_idx];
                int start = col_ptr[pre];
                int end = col_ptr[pre + 1];
                for (int e = start + grp_lane; e < end; e += grp_stride) {
                    atomicAdd(&isyn_glob[row_idx[e]], col_val[e]);
                }
            }
        }

        grid_barrier_sync(barrier_cnt, barrier_sense, gdim, local_sense);
    }
}

template <typename T>
__device__ void event_graph_update_impl(
    T* __restrict__ v_arr,
    T* __restrict__ u_arr,
    T* __restrict__ isyn_arr,
    const T* __restrict__ a_arr,
    const T* __restrict__ b_arr,
    const T* __restrict__ c_arr,
    const T* __restrict__ d_arr,
    const T* __restrict__ iext_arr,
    int32_t* __restrict__ bin_acc,
    int32_t* __restrict__ spk_list,
    int32_t* __restrict__ spk_count_ptr,
    int32_t* __restrict__ binned_out,
    T* __restrict__ v_trace_out,
    T* __restrict__ s_trace_out,
    int N,
    int step_idx,
    int out_mode
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = threadIdx.x & 31;
    bool fired = false;
    if (i < N) {
        T syn = isyn_arr[i];
        isyn_arr[i] = T(0.0);
        T v = v_arr[i];
        T u = u_arr[i];
        izh_update<T>(v, u, a_arr[i], b_arr[i], c_arr[i], d_arr[i], iext_arr[i], syn, fired);
        v_arr[i] = v;
        u_arr[i] = u;
        if (out_mode == 0) {
            int sub = step_idx % 10;
            int32_t acc = (sub == 0) ? (int32_t)fired : (bin_acc[i] + (int32_t)fired);
            if (sub == 9) {
                binned_out[(size_t)(step_idx / 10) * (size_t)N + (size_t)i] = acc;
            } else {
                bin_acc[i] = acc;
            }
        } else if (out_mode == 1) {
            v_trace_out[(size_t)step_idx * (size_t)N + (size_t)i] = v;
        } else if (out_mode == 2) {
            v_trace_out[(size_t)step_idx * (size_t)N + (size_t)i] = v;
            s_trace_out[(size_t)step_idx * (size_t)N + (size_t)i] = fired ? T(1.0) : T(0.0);
        }
    }
    unsigned mask = __ballot_sync(0xffffffffu, fired);
    if (mask != 0u) {
        int warp_cnt = __popc(mask);
        int warp_base = 0;
        if (lane == 0) {
            warp_base = atomicAdd(spk_count_ptr, warp_cnt);
        }
        warp_base = __shfl_sync(0xffffffffu, warp_base, 0);
        if (fired) {
            int local_off = __popc(mask & ((1u << lane) - 1u));
            spk_list[warp_base + local_off] = i;
        }
    }
}

template <typename T>
__device__ void event_graph_scatter_impl(
    const int32_t* __restrict__ col_ptr,
    const int32_t* __restrict__ row_idx,
    const T* __restrict__ col_val,
    const int32_t* __restrict__ spk_list,
    int32_t* __restrict__ spk_count_ptr,
    T* __restrict__ isyn_arr
) {
    int n_spk = *spk_count_ptr;
    int warps_per_blk = blockDim.x >> 5;
    int total_warps = gridDim.x * warps_per_blk;
    int global_warp = blockIdx.x * warps_per_blk + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (n_spk > 0) {
        for (int s_idx = global_warp; s_idx < n_spk; s_idx += total_warps) {
            int pre = spk_list[s_idx];
            int start = col_ptr[pre];
            int end = col_ptr[pre + 1];
            for (int e = start + lane; e < end; e += 32) {
                atomicAdd(&isyn_arr[row_idx[e]], col_val[e]);
            }
        }
    }
}

extern "C" {

__global__ void persistent_small_f32(
    const float* W_T, const float* a, const float* b, const float* c, const float* d,
    const float* iext, const float* v0, const float* u0,
    int32_t* binned_out, float* v_trace_out, float* s_trace_out,
    int N, int B, int n_steps, int out_mode, int cache_w_in_smem
) {
    persistent_small_impl<float>(W_T, a, b, c, d, iext, v0, u0, binned_out, v_trace_out, s_trace_out, N, B, n_steps, out_mode, cache_w_in_smem);
}

__global__ void persistent_small_f64(
    const double* W_T, const double* a, const double* b, const double* c, const double* d,
    const double* iext, const double* v0, const double* u0,
    int32_t* binned_out, double* v_trace_out, double* s_trace_out,
    int N, int B, int n_steps, int out_mode, int cache_w_in_smem
) {
    persistent_small_impl<double>(W_T, a, b, c, d, iext, v0, u0, binned_out, v_trace_out, s_trace_out, N, B, n_steps, out_mode, cache_w_in_smem);
}

__global__ void init_state_f32(const float* v0, const float* u0, float* v, float* u, float* s, int N, int B) {
    init_state_impl<float>(v0, u0, v, u, s, N, B);
}
__global__ void init_state_f64(const double* v0, const double* u0, double* v, double* u, double* s, int N, int B) {
    init_state_impl<double>(v0, u0, v, u, s, N, B);
}

__global__ void step_update_f32(
    float* v, float* u, float* s, const float* isyn,
    const float* a, const float* b, const float* c, const float* d, const float* iext,
    int32_t* bin_acc, int32_t* binned_out, float* v_trace_out, float* s_trace_out,
    int N, int B, int step_idx, int out_mode
) {
    step_update_impl<float>(v, u, s, isyn, a, b, c, d, iext, bin_acc, binned_out, v_trace_out, s_trace_out, N, B, step_idx, out_mode);
}

__global__ void step_update_f64(
    double* v, double* u, double* s, const double* isyn,
    const double* a, const double* b, const double* c, const double* d, const double* iext,
    int32_t* bin_acc, int32_t* binned_out, double* v_trace_out, double* s_trace_out,
    int N, int B, int step_idx, int out_mode
) {
    step_update_impl<double>(v, u, s, isyn, a, b, c, d, iext, bin_acc, binned_out, v_trace_out, s_trace_out, N, B, step_idx, out_mode);
}

__global__ void persistent_warp_f32(
    const float* W_pad, const float* a, const float* b, const float* c, const float* d,
    const float* iext, const float* v0, const float* u0,
    float* s_buf0, float* s_buf1, int* barrier_cnt, volatile int* barrier_sense,
    int32_t* binned_out, float* v_trace_out, float* s_trace_out,
    int N, int N_pad, int B, int blocks_per_batch, int n_steps, int out_mode
) {
    persistent_warp_impl<float>(W_pad, a, b, c, d, iext, v0, u0, s_buf0, s_buf1, barrier_cnt, barrier_sense, binned_out, v_trace_out, s_trace_out, N, N_pad, B, blocks_per_batch, n_steps, out_mode);
}

__global__ void persistent_warp_f64(
    const double* W_pad, const double* a, const double* b, const double* c, const double* d,
    const double* iext, const double* v0, const double* u0,
    double* s_buf0, double* s_buf1, int* barrier_cnt, volatile int* barrier_sense,
    int32_t* binned_out, double* v_trace_out, double* s_trace_out,
    int N, int N_pad, int B, int blocks_per_batch, int n_steps, int out_mode
) {
    persistent_warp_impl<double>(W_pad, a, b, c, d, iext, v0, u0, s_buf0, s_buf1, barrier_cnt, barrier_sense, binned_out, v_trace_out, s_trace_out, N, N_pad, B, blocks_per_batch, n_steps, out_mode);
}

__global__ void event_single_f32(
    const int32_t* col_ptr, const int32_t* row_idx, const float* col_val,
    const float* a, const float* b, const float* c, const float* d,
    const float* iext, const float* v0, const float* u0,
    int32_t* binned_out, float* v_trace_out, float* s_trace_out,
    int N, int n_steps, int out_mode
) {
    event_single_block_impl<float>(col_ptr, row_idx, col_val, a, b, c, d, iext, v0, u0, binned_out, v_trace_out, s_trace_out, N, n_steps, out_mode);
}

__global__ void event_single_f64(
    const int32_t* col_ptr, const int32_t* row_idx, const double* col_val,
    const double* a, const double* b, const double* c, const double* d,
    const double* iext, const double* v0, const double* u0,
    int32_t* binned_out, double* v_trace_out, double* s_trace_out,
    int N, int n_steps, int out_mode
) {
    event_single_block_impl<double>(col_ptr, row_idx, col_val, a, b, c, d, iext, v0, u0, binned_out, v_trace_out, s_trace_out, N, n_steps, out_mode);
}

__global__ void event_coop_f32(
    const int32_t* col_ptr, const int32_t* row_idx, const float* col_val,
    const float* a, const float* b, const float* c, const float* d,
    const float* iext, const float* v0, const float* u0,
    float* v_glob, float* u_glob, float* isyn_glob, int32_t* bin_glob,
    int32_t* spk_list, int32_t* spk_count_ptr, int* barrier_cnt, volatile int* barrier_sense,
    int32_t* binned_out, float* v_trace_out, float* s_trace_out,
    int N, int n_steps, int out_mode
) {
    event_coop_impl<float>(col_ptr, row_idx, col_val, a, b, c, d, iext, v0, u0, v_glob, u_glob, isyn_glob, bin_glob, spk_list, spk_count_ptr, barrier_cnt, barrier_sense, binned_out, v_trace_out, s_trace_out, N, n_steps, out_mode);
}

__global__ void event_coop_f64(
    const int32_t* col_ptr, const int32_t* row_idx, const double* col_val,
    const double* a, const double* b, const double* c, const double* d,
    const double* iext, const double* v0, const double* u0,
    double* v_glob, double* u_glob, double* isyn_glob, int32_t* bin_glob,
    int32_t* spk_list, int32_t* spk_count_ptr, int* barrier_cnt, volatile int* barrier_sense,
    int32_t* binned_out, double* v_trace_out, double* s_trace_out,
    int N, int n_steps, int out_mode
) {
    event_coop_impl<double>(col_ptr, row_idx, col_val, a, b, c, d, iext, v0, u0, v_glob, u_glob, isyn_glob, bin_glob, spk_list, spk_count_ptr, barrier_cnt, barrier_sense, binned_out, v_trace_out, s_trace_out, N, n_steps, out_mode);
}

__global__ void event_graph_update_f32(
    float* v, float* u, float* isyn,
    const float* a, const float* b, const float* c, const float* d, const float* iext,
    int32_t* bin_acc, int32_t* spk_list, int32_t* spk_count_ptr,
    int32_t* binned_out, float* v_trace_out, float* s_trace_out,
    int N, int step_idx, int out_mode
) {
    event_graph_update_impl<float>(v, u, isyn, a, b, c, d, iext, bin_acc, spk_list, spk_count_ptr, binned_out, v_trace_out, s_trace_out, N, step_idx, out_mode);
}

__global__ void event_graph_update_f64(
    double* v, double* u, double* isyn,
    const double* a, const double* b, const double* c, const double* d, const double* iext,
    int32_t* bin_acc, int32_t* spk_list, int32_t* spk_count_ptr,
    int32_t* binned_out, double* v_trace_out, double* s_trace_out,
    int N, int step_idx, int out_mode
) {
    event_graph_update_impl<double>(v, u, isyn, a, b, c, d, iext, bin_acc, spk_list, spk_count_ptr, binned_out, v_trace_out, s_trace_out, N, step_idx, out_mode);
}

__global__ void event_graph_scatter_f32(
    const int32_t* col_ptr, const int32_t* row_idx, const float* col_val,
    const int32_t* spk_list, int32_t* spk_count_ptr, float* isyn
) {
    event_graph_scatter_impl<float>(col_ptr, row_idx, col_val, spk_list, spk_count_ptr, isyn);
}

__global__ void event_graph_scatter_f64(
    const int32_t* col_ptr, const int32_t* row_idx, const double* col_val,
    const int32_t* spk_list, int32_t* spk_count_ptr, double* isyn
) {
    event_graph_scatter_impl<double>(col_ptr, row_idx, col_val, spk_list, spk_count_ptr, isyn);
}

} // extern "C"
)CUDA";

struct CompiledModule {
    CUmodule mod = nullptr;
    double nvrtc_ms = 0.0;
    std::string arch;
    CUfunction init_f32 = nullptr, init_f64 = nullptr;
    CUfunction step_f32 = nullptr, step_f64 = nullptr;
    CUfunction pers_f32 = nullptr, pers_f64 = nullptr;
    CUfunction pers_sm_f32 = nullptr, pers_sm_f64 = nullptr;
    CUfunction ev_single_f32 = nullptr, ev_single_f64 = nullptr;
    CUfunction ev_coop_f32 = nullptr, ev_coop_f64 = nullptr;
    CUfunction ev_gupd_f32 = nullptr, ev_gupd_f64 = nullptr;
    CUfunction ev_gscat_f32 = nullptr, ev_gscat_f64 = nullptr;
};

static CompiledModule compile_kernels(int sm_major, int sm_minor) {
    CompiledModule cm;
    cm.arch = "sm_" + std::to_string(sm_major) + std::to_string(sm_minor);
    std::string arch_opt = "--gpu-architecture=" + cm.arch;

    auto t0 = std::chrono::steady_clock::now();
    nvrtcProgram prog;
    CHECK_NVRTC(nvrtcCreateProgram(&prog, kCudaKernelsSrc, "izh_kernels.cu", 0, nullptr, nullptr));
    const char* opts[] = {arch_opt.c_str(), "--std=c++17", "--fmad=false"};
    nvrtcResult res = nvrtcCompileProgram(prog, 3, opts);
    size_t log_sz = 0;
    nvrtcGetProgramLogSize(prog, &log_sz);
    if (log_sz > 1) {
        std::string log(log_sz, '\0');
        nvrtcGetProgramLog(prog, &log[0]);
        if (res != NVRTC_SUCCESS) {
            std::fprintf(stderr, "NVRTC compile log:\n%s\n", log.c_str());
        }
    }
    CHECK_NVRTC(res);

    size_t cubin_sz = 0;
    CHECK_NVRTC(nvrtcGetCUBINSize(prog, &cubin_sz));
    std::vector<char> cubin(cubin_sz);
    CHECK_NVRTC(nvrtcGetCUBIN(prog, cubin.data()));
    CHECK_NVRTC(nvrtcDestroyProgram(&prog));

    CHECK_CU(cuModuleLoadData(&cm.mod, cubin.data()));
    auto t1 = std::chrono::steady_clock::now();
    cm.nvrtc_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    CHECK_CU(cuModuleGetFunction(&cm.init_f32, cm.mod, "init_state_f32"));
    CHECK_CU(cuModuleGetFunction(&cm.init_f64, cm.mod, "init_state_f64"));
    CHECK_CU(cuModuleGetFunction(&cm.step_f32, cm.mod, "step_update_f32"));
    CHECK_CU(cuModuleGetFunction(&cm.step_f64, cm.mod, "step_update_f64"));
    CHECK_CU(cuModuleGetFunction(&cm.pers_f32, cm.mod, "persistent_warp_f32"));
    CHECK_CU(cuModuleGetFunction(&cm.pers_f64, cm.mod, "persistent_warp_f64"));
    CHECK_CU(cuModuleGetFunction(&cm.pers_sm_f32, cm.mod, "persistent_small_f32"));
    CHECK_CU(cuModuleGetFunction(&cm.pers_sm_f64, cm.mod, "persistent_small_f64"));
    CHECK_CU(cuModuleGetFunction(&cm.ev_single_f32, cm.mod, "event_single_f32"));
    CHECK_CU(cuModuleGetFunction(&cm.ev_single_f64, cm.mod, "event_single_f64"));
    CHECK_CU(cuModuleGetFunction(&cm.ev_coop_f32, cm.mod, "event_coop_f32"));
    CHECK_CU(cuModuleGetFunction(&cm.ev_coop_f64, cm.mod, "event_coop_f64"));
    CHECK_CU(cuModuleGetFunction(&cm.ev_gupd_f32, cm.mod, "event_graph_update_f32"));
    CHECK_CU(cuModuleGetFunction(&cm.ev_gupd_f64, cm.mod, "event_graph_update_f64"));
    CHECK_CU(cuModuleGetFunction(&cm.ev_gscat_f32, cm.mod, "event_graph_scatter_f32"));
    CHECK_CU(cuModuleGetFunction(&cm.ev_gscat_f64, cm.mod, "event_graph_scatter_f64"));
    return cm;
}

template <typename T>
static void cublas_syn(cublasHandle_t handle, const T* d_W, const T* d_s, T* d_isyn, int N, int B);

template <>
void cublas_syn<float>(cublasHandle_t handle, const float* d_W, const float* d_s, float* d_isyn, int N, int B) {
    const float alpha = 1.0f, beta = 0.0f;
    if (B == 1) {
        CHECK_CUBLAS(cublasSgemv(handle, CUBLAS_OP_T, N, N, &alpha, d_W, N, d_s, 1, &beta, d_isyn, 1));
    } else {
        CHECK_CUBLAS(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, B, N, &alpha, d_W, N, d_s, N, &beta, d_isyn, N));
    }
}

template <>
void cublas_syn<double>(cublasHandle_t handle, const double* d_W, const double* d_s, double* d_isyn, int N, int B) {
    const double alpha = 1.0, beta = 0.0;
    if (B == 1) {
        CHECK_CUBLAS(cublasDgemv(handle, CUBLAS_OP_T, N, N, &alpha, d_W, N, d_s, 1, &beta, d_isyn, 1));
    } else {
        CHECK_CUBLAS(cublasDgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, B, N, &alpha, d_W, N, d_s, N, &beta, d_isyn, N));
    }
}

static void compute_stats(std::vector<double> vals, double& med, double& iqr) {
    std::sort(vals.begin(), vals.end());
    auto pct = [&](double p) -> double {
        double idx = (p / 100.0) * (double)(vals.size() - 1);
        size_t lo = (size_t)std::floor(idx);
        size_t hi = (size_t)std::ceil(idx);
        double f = idx - (double)lo;
        return vals[lo] * (1.0 - f) + vals[hi] * f;
    };
    med = pct(50.0);
    iqr = pct(75.0) - pct(25.0);
}

template <typename T>
static int run_typed(
    const CompiledModule& cm,
    const std::map<std::string, std::vector<double>>& inp,
    int N,
    int B,
    const std::string& dtype_str,
    const std::string& variant,
    const std::string& out_mode_str,
    int n_steps,
    int n_warm,
    const std::string& out_v_path,
    const std::string& out_s_path,
    const std::string& mode,
    int num_sms,
    size_t max_static_smem,
    int force_event_mode
) {
    const bool is_f32 = (sizeof(T) == 4);
    int out_mode = (mode == "gate") ? 2 : ((out_mode_str == "full_v") ? 1 : 0);
    int N_pad = ((N + 31) / 32) * 32;

    auto cast_vec = [&](const std::string& k) {
        const auto& src = inp.at(k);
        std::vector<T> dst(src.size());
        for (size_t i = 0; i < src.size(); ++i) dst[i] = (T)src[i];
        return dst;
    };
    std::vector<T> h_W = cast_vec("W");
    std::vector<T> h_a = cast_vec("a");
    std::vector<T> h_b = cast_vec("b");
    std::vector<T> h_c = cast_vec("c");
    std::vector<T> h_d = cast_vec("d");
    std::vector<T> h_I = cast_vec("I_ext");
    std::vector<T> h_v0 = cast_vec("v0");
    std::vector<T> h_u0 = cast_vec("u0");

    CUfunction f_init = is_f32 ? cm.init_f32 : cm.init_f64;
    CUfunction f_step = is_f32 ? cm.step_f32 : cm.step_f64;
    CUfunction f_pers = is_f32 ? cm.pers_f32 : cm.pers_f64;
    CUfunction f_pers_sm = is_f32 ? cm.pers_sm_f32 : cm.pers_sm_f64;
    CUfunction f_ev_single = is_f32 ? cm.ev_single_f32 : cm.ev_single_f64;
    CUfunction f_ev_coop = is_f32 ? cm.ev_coop_f32 : cm.ev_coop_f64;
    CUfunction f_ev_gupd = is_f32 ? cm.ev_gupd_f32 : cm.ev_gupd_f64;
    CUfunction f_ev_gscat = is_f32 ? cm.ev_gscat_f32 : cm.ev_gscat_f64;

    if (variant == "cuda_event" && B != 1) {
        std::printf(
            "{\"n\": %d, \"b\": %d, \"dtype\": \"%s\", \"variant\": \"%s\", "
            "\"output_mode\": \"%s\", \"compile_ms\": %.3f, \"median_ms\": null, "
            "\"iqr_ms\": null, \"rtf\": null, \"gate_pass\": null, \"max_dv\": null, "
            "\"spike_delta\": null, \"skipped_reason\": \"cuda_event supports B=1 only\"}\n",
            N, B, dtype_str.c_str(), variant.c_str(), out_mode_str.c_str(), cm.nvrtc_ms);
        return 0;
    }

    int event_mode = -1;  // 0 = single-block SMEM, 1 = multi-block coop, 2 = CUDA Graph 2-kernel
    int ev_grid = 1, ev_block = 1024;
    size_t ev_smem = 0;
    std::vector<int32_t> h_col_ptr, h_row_idx;
    std::vector<T> h_col_val;

    if (variant == "cuda_event") {
        // Build CSC outgoing synapse lists per presynaptic neuron j (column j of W).
        h_col_ptr.resize((size_t)N + 1);
        h_row_idx.reserve((size_t)(0.12 * (double)N * (double)N) + 64);
        h_col_val.reserve((size_t)(0.12 * (double)N * (double)N) + 64);
        for (int j = 0; j < N; ++j) {
            h_col_ptr[j] = (int32_t)h_row_idx.size();
            for (int i = 0; i < N; ++i) {
                T val = h_W[(size_t)i * (size_t)N + (size_t)j];
                if (val != T(0.0)) {
                    h_row_idx.push_back(i);
                    h_col_val.push_back(val);
                }
            }
        }
        h_col_ptr[N] = (int32_t)h_row_idx.size();

        // Check if single-block SMEM persistent fits (MAX_LOCAL=4 -> N <= 4096, SMEM <= max_static_smem).
        // On sm_86, float32 has native SMEM atomicAdd and full FP32 throughput on 1 SM (avoiding
        // global grid barriers), whereas float64 benefits from multi-block cooperative across all SMs.
        size_t req_smem = (size_t)N * sizeof(T) + (size_t)(N + 2) * sizeof(int32_t);
        bool allow_single = (force_event_mode == 0) || (force_event_mode < 0 && is_f32 && N <= 4 * 1024 && req_smem <= max_static_smem);
        if (allow_single && N <= 4 * 1024 && req_smem <= max_static_smem) {
            int max_bps = 0;
            CHECK_CU(cuOccupancyMaxActiveBlocksPerMultiprocessor(&max_bps, f_ev_single, 1024, req_smem));
            if (max_bps >= 1) {
                event_mode = 0;
                ev_grid = 1;
                ev_block = 1024;
                ev_smem = req_smem;
            }
        }
        if (event_mode < 0 && force_event_mode != 2) {
            int max_bps = 0;
            CHECK_CU(cuOccupancyMaxActiveBlocksPerMultiprocessor(&max_bps, f_ev_coop, 256, 0));
            if (max_bps >= 1) {
                event_mode = 1;
                ev_block = 256;
                ev_grid = std::min(num_sms, max_bps * num_sms);
                ev_smem = 0;
            }
        }
        if (event_mode < 0) {
            event_mode = 2;
            ev_block = 256;
            ev_grid = (N + ev_block - 1) / ev_block;
            ev_smem = 0;
        }
    }

    bool use_small_pers = (variant == "cuda_persistent" && N <= 128 && is_f32);
    int cache_w_smem = 0;
    int pers_grid = 0, pers_block = 256, pers_bpb = 1;
    size_t pers_smem = 0;

    if (variant == "cuda_persistent") {
        if (use_small_pers) {
            pers_bpb = 1;
            pers_grid = B;
            pers_block = ((N + 31) / 32) * 32;
            if (pers_block < 32) pers_block = 32;
            cache_w_smem = 0;
            pers_smem = (size_t)N * sizeof(T);
            int max_bps = 0;
            CHECK_CU(cuOccupancyMaxActiveBlocksPerMultiprocessor(&max_bps, f_pers_sm, pers_block, pers_smem));
            if (max_bps <= 0 || pers_grid > max_bps * num_sms) {
                if (cache_w_smem) {
                    cache_w_smem = 0;
                    pers_smem = (size_t)N * sizeof(T);
                    CHECK_CU(cuOccupancyMaxActiveBlocksPerMultiprocessor(&max_bps, f_pers_sm, pers_block, pers_smem));
                }
                if (max_bps <= 0 || pers_grid > max_bps * num_sms) {
                    std::printf(
                        "{\"n\": %d, \"b\": %d, \"dtype\": \"%s\", \"variant\": \"%s\", "
                        "\"output_mode\": \"%s\", \"compile_ms\": %.3f, \"median_ms\": null, "
                        "\"iqr_ms\": null, \"rtf\": null, \"gate_pass\": null, \"max_dv\": null, "
                        "\"spike_delta\": null, \"skipped_reason\": \"does not fit on-chip\"}\n",
                        N, B, dtype_str.c_str(), variant.c_str(), out_mode_str.c_str(), cm.nvrtc_ms);
                    return 0;
                }
            }
        } else {
            if (B == 1) {
                pers_block = 256;
                pers_bpb = std::min(num_sms, std::max(1, (N + 7) / 8));
            } else if (B >= num_sms) {
                pers_bpb = 1;
                pers_block = 256;
            } else {
                pers_block = 256;
                pers_bpb = (N <= 500) ? 1 : std::max(1, num_sms / B);
            }
            pers_grid = B * pers_bpb;

            int per_blk = (N + pers_bpb - 1) / pers_bpb;
            size_t s_vecs = (pers_bpb == 1) ? (2u * (size_t)N_pad) : (size_t)N_pad;
            pers_smem = s_vecs * sizeof(T) + (size_t)per_blk * (7u * sizeof(T) + sizeof(int32_t));

            bool fits = (pers_smem <= max_static_smem);
            if (fits) {
                int max_bps = 0;
                CHECK_CU(cuOccupancyMaxActiveBlocksPerMultiprocessor(&max_bps, f_pers, pers_block, pers_smem));
                int max_coop_blocks = max_bps * num_sms;
                if (max_bps <= 0 || pers_grid > max_coop_blocks) {
                    fits = false;
                }
            }
            if (!fits) {
                std::printf(
                    "{\"n\": %d, \"b\": %d, \"dtype\": \"%s\", \"variant\": \"%s\", "
                    "\"output_mode\": \"%s\", \"compile_ms\": %.3f, \"median_ms\": null, "
                    "\"iqr_ms\": null, \"rtf\": null, \"gate_pass\": null, \"max_dv\": null, "
                    "\"spike_delta\": null, \"skipped_reason\": \"does not fit on-chip\"}\n",
                    N, B, dtype_str.c_str(), variant.c_str(), out_mode_str.c_str(), cm.nvrtc_ms);
                return 0;
            }
        }
    }

    // Build zero-padded row-major W_pad (or W_T for small single-block) for persistent kernel.
    std::vector<T> h_Wpad;
    if (variant == "cuda_persistent") {
        if (use_small_pers) {
            h_Wpad.resize((size_t)N * (size_t)N);
            for (int i = 0; i < N; ++i) {
                for (int j = 0; j < N; ++j) {
                    h_Wpad[(size_t)j * N + i] = h_W[(size_t)i * N + j];
                }
            }
        } else {
            h_Wpad.assign((size_t)N * (size_t)N_pad, T(0.0));
            for (int i = 0; i < N; ++i) {
                std::memcpy(&h_Wpad[(size_t)i * N_pad], &h_W[(size_t)i * N], (size_t)N * sizeof(T));
            }
        }
    }

    T *d_W = nullptr, *d_Wpad = nullptr;
    T *d_a = nullptr, *d_b = nullptr, *d_c = nullptr, *d_d = nullptr, *d_I = nullptr;
    T *d_v0 = nullptr, *d_u0 = nullptr;
    T *d_v = nullptr, *d_u = nullptr, *d_s = nullptr, *d_isyn = nullptr;
    T *d_s_buf0 = nullptr, *d_s_buf1 = nullptr;
    int *d_barrier_cnt = nullptr, *d_barrier_sense = nullptr;
    int32_t *d_bin_acc = nullptr, *d_binned = nullptr;
    T *d_v_trace = nullptr, *d_s_trace = nullptr;
    int32_t *d_col_ptr = nullptr, *d_row_idx = nullptr;
    T *d_col_val = nullptr;
    int32_t *d_spk_list = nullptr, *d_spk_count = nullptr;

    size_t nn = (size_t)N * (size_t)N;
    size_t bn = (size_t)B * (size_t)N;
    int n_bins = n_steps / 10;

    if (variant == "cuda_persistent") {
        CHECK_CUDA(cudaMalloc(&d_Wpad, h_Wpad.size() * sizeof(T)));
        CHECK_CUDA(cudaMemcpy(d_Wpad, h_Wpad.data(), h_Wpad.size() * sizeof(T), cudaMemcpyHostToDevice));
        if (!use_small_pers && pers_bpb > 1) {
            CHECK_CUDA(cudaMalloc(&d_s_buf0, bn * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_s_buf1, bn * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_barrier_cnt, (size_t)B * sizeof(int)));
            CHECK_CUDA(cudaMalloc(&d_barrier_sense, (size_t)B * sizeof(int)));
        }
    } else if (variant == "cuda_event") {
        size_t nnz = h_row_idx.size();
        CHECK_CUDA(cudaMalloc(&d_col_ptr, h_col_ptr.size() * sizeof(int32_t)));
        CHECK_CUDA(cudaMemcpy(d_col_ptr, h_col_ptr.data(), h_col_ptr.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&d_row_idx, std::max<size_t>(1, nnz) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_col_val, std::max<size_t>(1, nnz) * sizeof(T)));
        if (nnz > 0) {
            CHECK_CUDA(cudaMemcpy(d_row_idx, h_row_idx.data(), nnz * sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_col_val, h_col_val.data(), nnz * sizeof(T), cudaMemcpyHostToDevice));
        }
        if (event_mode > 0) {
            CHECK_CUDA(cudaMalloc(&d_v, bn * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_u, bn * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_isyn, bn * sizeof(T)));
            CHECK_CUDA(cudaMalloc(&d_bin_acc, bn * sizeof(int32_t)));
            CHECK_CUDA(cudaMalloc(&d_spk_list, (size_t)N * sizeof(int32_t)));
            CHECK_CUDA(cudaMalloc(&d_spk_count, 2 * sizeof(int32_t)));
            if (event_mode == 1) {
                CHECK_CUDA(cudaMalloc(&d_barrier_cnt, sizeof(int)));
                CHECK_CUDA(cudaMalloc(&d_barrier_sense, sizeof(int)));
            } else {
                CHECK_CUDA(cudaMalloc(&d_s, bn * sizeof(T)));
            }
        }
    } else {
        CHECK_CUDA(cudaMalloc(&d_W, nn * sizeof(T)));
        CHECK_CUDA(cudaMemcpy(d_W, h_W.data(), nn * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&d_v, bn * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_u, bn * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_s, bn * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_isyn, bn * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_bin_acc, bn * sizeof(int32_t)));
    }

    CHECK_CUDA(cudaMalloc(&d_a, (size_t)N * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_b, (size_t)N * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_c, (size_t)N * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_d, (size_t)N * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_I, (size_t)N * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_v0, (size_t)N * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&d_u0, (size_t)N * sizeof(T)));
    CHECK_CUDA(cudaMemcpy(d_a, h_a.data(), (size_t)N * sizeof(T), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_b, h_b.data(), (size_t)N * sizeof(T), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_c, h_c.data(), (size_t)N * sizeof(T), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_d, h_d.data(), (size_t)N * sizeof(T), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_I, h_I.data(), (size_t)N * sizeof(T), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_v0, h_v0.data(), (size_t)N * sizeof(T), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_u0, h_u0.data(), (size_t)N * sizeof(T), cudaMemcpyHostToDevice));

    if (out_mode == 0) {
        CHECK_CUDA(cudaMalloc(&d_binned, (size_t)n_bins * bn * sizeof(int32_t)));
    } else if (out_mode == 1) {
        CHECK_CUDA(cudaMalloc(&d_v_trace, (size_t)n_steps * bn * sizeof(T)));
    } else if (out_mode == 2) {
        CHECK_CUDA(cudaMalloc(&d_v_trace, (size_t)n_steps * bn * sizeof(T)));
        CHECK_CUDA(cudaMalloc(&d_s_trace, (size_t)n_steps * bn * sizeof(T)));
    }

    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreate(&stream));

    cublasHandle_t handle = nullptr;
    if (variant != "cuda_persistent" && variant != "cuda_event") {
        CHECK_CUBLAS(cublasCreate(&handle));
        CHECK_CUBLAS(cublasSetStream(handle, stream));
        CHECK_CUBLAS(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH));
    }

    int init_block = 256;
    int init_grid = (int)((bn + init_block - 1) / init_block);

    auto launch_host_once = [&]() {
        void* init_args[] = {&d_v0, &d_u0, &d_v, &d_u, &d_s, &N, &B};
        CHECK_CU(cuLaunchKernel(f_init, init_grid, 1, 1, init_block, 1, 1, 0, stream, init_args, nullptr));
        for (int step = 0; step < n_steps; ++step) {
            cublas_syn<T>(handle, d_W, d_s, d_isyn, N, B);
            void* step_args[] = {
                &d_v, &d_u, &d_s, &d_isyn,
                &d_a, &d_b, &d_c, &d_d, &d_I,
                &d_bin_acc, &d_binned, &d_v_trace, &d_s_trace,
                &N, &B, &step, &out_mode
            };
            CHECK_CU(cuLaunchKernel(f_step, init_grid, 1, 1, init_block, 1, 1, 0, stream, step_args, nullptr));
        }
    };

    auto launch_persistent_once = [&]() {
        if (use_small_pers) {
            void* args[] = {
                &d_Wpad, &d_a, &d_b, &d_c, &d_d, &d_I, &d_v0, &d_u0,
                &d_binned, &d_v_trace, &d_s_trace,
                &N, &B, &n_steps, &out_mode, &cache_w_smem
            };
            CHECK_CU(cuLaunchKernel(f_pers_sm, pers_grid, 1, 1, pers_block, 1, 1, (unsigned int)pers_smem, stream, args, nullptr));
            return;
        }
        if (pers_bpb > 1) {
            CHECK_CUDA(cudaMemsetAsync(d_barrier_cnt, 0, (size_t)B * sizeof(int), stream));
            CHECK_CUDA(cudaMemsetAsync(d_barrier_sense, 0, (size_t)B * sizeof(int), stream));
        }
        void* args[] = {
            &d_Wpad, &d_a, &d_b, &d_c, &d_d, &d_I, &d_v0, &d_u0,
            &d_s_buf0, &d_s_buf1, &d_barrier_cnt, &d_barrier_sense,
            &d_binned, &d_v_trace, &d_s_trace,
            &N, &N_pad, &B, &pers_bpb, &n_steps, &out_mode
        };
        if (pers_bpb == 1) {
            CHECK_CU(cuLaunchKernel(f_pers, pers_grid, 1, 1, pers_block, 1, 1, (unsigned int)pers_smem, stream, args, nullptr));
        } else {
            CHECK_CU(cuLaunchCooperativeKernel(f_pers, pers_grid, 1, 1, pers_block, 1, 1, (unsigned int)pers_smem, stream, args));
        }
    };

    auto launch_event_graph_seq = [&]() {
        void* init_args[] = {&d_v0, &d_u0, &d_v, &d_u, &d_s, &N, &B};
        CHECK_CU(cuLaunchKernel(f_init, init_grid, 1, 1, init_block, 1, 1, 0, stream, init_args, nullptr));
        CHECK_CUDA(cudaMemsetAsync(d_isyn, 0, bn * sizeof(T), stream));
        CHECK_CUDA(cudaMemsetAsync(d_spk_count, 0, 2 * sizeof(int32_t), stream));
        int scat_grid = std::min(num_sms, std::max(1, (N + 255) / 256));
        for (int step = 0; step < n_steps; ++step) {
            void* upd_args[] = {
                &d_v, &d_u, &d_isyn,
                &d_a, &d_b, &d_c, &d_d, &d_I,
                &d_bin_acc, &d_spk_list, &d_spk_count,
                &d_binned, &d_v_trace, &d_s_trace,
                &N, &step, &out_mode
            };
            CHECK_CU(cuLaunchKernel(f_ev_gupd, ev_grid, 1, 1, ev_block, 1, 1, 0, stream, upd_args, nullptr));
            if (step + 1 < n_steps) {
                void* scat_args[] = {&d_col_ptr, &d_row_idx, &d_col_val, &d_spk_list, &d_spk_count, &d_isyn};
                CHECK_CU(cuLaunchKernel(f_ev_gscat, scat_grid, 1, 1, 256, 1, 1, 0, stream, scat_args, nullptr));
                CHECK_CUDA(cudaMemsetAsync(d_spk_count, 0, sizeof(int32_t), stream));
            }
        }
    };

    auto launch_event_once = [&]() {
        if (event_mode == 0) {
            void* args[] = {
                &d_col_ptr, &d_row_idx, &d_col_val,
                &d_a, &d_b, &d_c, &d_d, &d_I, &d_v0, &d_u0,
                &d_binned, &d_v_trace, &d_s_trace,
                &N, &n_steps, &out_mode
            };
            CHECK_CU(cuLaunchKernel(f_ev_single, ev_grid, 1, 1, ev_block, 1, 1, (unsigned int)ev_smem, stream, args, nullptr));
        } else if (event_mode == 1) {
            CHECK_CUDA(cudaMemsetAsync(d_barrier_cnt, 0, sizeof(int), stream));
            CHECK_CUDA(cudaMemsetAsync(d_barrier_sense, 0, sizeof(int), stream));
            void* args[] = {
                &d_col_ptr, &d_row_idx, &d_col_val,
                &d_a, &d_b, &d_c, &d_d, &d_I, &d_v0, &d_u0,
                &d_v, &d_u, &d_isyn, &d_bin_acc,
                &d_spk_list, &d_spk_count, &d_barrier_cnt, &d_barrier_sense,
                &d_binned, &d_v_trace, &d_s_trace,
                &N, &n_steps, &out_mode
            };
            CHECK_CU(cuLaunchCooperativeKernel(f_ev_coop, ev_grid, 1, 1, ev_block, 1, 1, 0, stream, args));
        } else {
            launch_event_graph_seq();
        }
    };

    if (mode == "gate") {
        if (variant == "cuda_persistent") {
            launch_persistent_once();
        } else if (variant == "cuda_event") {
            launch_event_once();
        } else {
            launch_host_once();
        }
        CHECK_CUDA(cudaStreamSynchronize(stream));
        std::vector<T> h_vt((size_t)n_steps * bn);
        std::vector<T> h_st((size_t)n_steps * bn);
        CHECK_CUDA(cudaMemcpy(h_vt.data(), d_v_trace, h_vt.size() * sizeof(T), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_st.data(), d_s_trace, h_st.size() * sizeof(T), cudaMemcpyDeviceToHost));
        const char* descr = is_f32 ? "<f4" : "<f8";
        save_npy_2d<T>(out_v_path, h_vt.data(), n_steps, N, descr);
        save_npy_2d<T>(out_s_path, h_st.data(), n_steps, N, descr);
        std::printf("{\"status\": \"ok\", \"variant\": \"%s\", \"n\": %d, \"dtype\": \"%s\"}\n",
                    variant.c_str(), N, dtype_str.c_str());
    } else {
        double compile_ms = cm.nvrtc_ms;
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t graph_exec = nullptr;

        if (variant == "cuda_graph") {
            void* init_args[] = {&d_v0, &d_u0, &d_v, &d_u, &d_s, &N, &B};
            CHECK_CU(cuLaunchKernel(f_init, init_grid, 1, 1, init_block, 1, 1, 0, stream, init_args, nullptr));
            cublas_syn<T>(handle, d_W, d_s, d_isyn, N, B);
            CHECK_CUDA(cudaStreamSynchronize(stream));

            auto tg0 = std::chrono::steady_clock::now();
            CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            launch_host_once();
            CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
            CHECK_CUDA(cudaGraphInstantiate(&graph_exec, graph, 0));
            auto tg1 = std::chrono::steady_clock::now();
            compile_ms += std::chrono::duration<double, std::milli>(tg1 - tg0).count();
        } else if (variant == "cuda_event" && event_mode == 2) {
            auto tg0 = std::chrono::steady_clock::now();
            CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            launch_event_graph_seq();
            CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
            CHECK_CUDA(cudaGraphInstantiate(&graph_exec, graph, 0));
            auto tg1 = std::chrono::steady_clock::now();
            compile_ms += std::chrono::duration<double, std::milli>(tg1 - tg0).count();
        }

        auto run_once = [&]() {
            if (variant == "cuda_host") {
                launch_host_once();
            } else if (variant == "cuda_graph" || (variant == "cuda_event" && event_mode == 2)) {
                CHECK_CUDA(cudaGraphLaunch(graph_exec, stream));
            } else if (variant == "cuda_event") {
                launch_event_once();
            } else {
                launch_persistent_once();
            }
        };

        // One untimed warmup run (matches JAX warmup).
        run_once();
        CHECK_CUDA(cudaStreamSynchronize(stream));

        cudaEvent_t ev_start, ev_stop;
        CHECK_CUDA(cudaEventCreate(&ev_start));
        CHECK_CUDA(cudaEventCreate(&ev_stop));

        std::vector<double> times_ms;
        times_ms.reserve((size_t)n_warm);
        for (int r = 0; r < n_warm; ++r) {
            CHECK_CUDA(cudaEventRecord(ev_start, stream));
            run_once();
            CHECK_CUDA(cudaEventRecord(ev_stop, stream));
            CHECK_CUDA(cudaEventSynchronize(ev_stop));
            float ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms, ev_start, ev_stop));
            times_ms.push_back((double)ms);
        }

        double med = 0.0, iqr = 0.0;
        compute_stats(times_ms, med, iqr);
        double rtf = (med > 0.0) ? (1000.0 / med) : 0.0;

        std::printf(
            "{\"n\": %d, \"b\": %d, \"dtype\": \"%s\", \"variant\": \"%s\", "
            "\"output_mode\": \"%s\", \"compile_ms\": %.3f, \"median_ms\": %.3f, "
            "\"iqr_ms\": %.3f, \"rtf\": %.3f, \"gate_pass\": null, \"max_dv\": null, "
            "\"spike_delta\": null, \"skipped_reason\": null}\n",
            N, B, dtype_str.c_str(), variant.c_str(), out_mode_str.c_str(),
            compile_ms, med, iqr, rtf);

        CHECK_CUDA(cudaEventDestroy(ev_start));
        CHECK_CUDA(cudaEventDestroy(ev_stop));
        if (graph_exec) CHECK_CUDA(cudaGraphExecDestroy(graph_exec));
        if (graph) CHECK_CUDA(cudaGraphDestroy(graph));
    }

    if (handle) CHECK_CUBLAS(cublasDestroy(handle));
    CHECK_CUDA(cudaStreamDestroy(stream));
    cudaFree(d_W);
    cudaFree(d_Wpad);
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    cudaFree(d_d);
    cudaFree(d_I);
    cudaFree(d_v0);
    cudaFree(d_u0);
    cudaFree(d_v);
    cudaFree(d_u);
    cudaFree(d_s);
    cudaFree(d_isyn);
    cudaFree(d_s_buf0);
    cudaFree(d_s_buf1);
    cudaFree(d_barrier_cnt);
    cudaFree(d_barrier_sense);
    cudaFree(d_bin_acc);
    cudaFree(d_binned);
    cudaFree(d_v_trace);
    cudaFree(d_s_trace);
    cudaFree(d_col_ptr);
    cudaFree(d_row_idx);
    cudaFree(d_col_val);
    cudaFree(d_spk_list);
    cudaFree(d_spk_count);
    return 0;
}

int main(int argc, char** argv) {
    std::string mode = "bench";
    std::string inputs_path;
    int N = 100;
    int B = 1;
    std::string dtype_str = "float32";
    std::string variant = "cuda_host";
    std::string out_mode = "binned_spikes";
    int n_steps = 10000;
    int n_warm = 10;
    std::string out_v_path;
    std::string out_s_path;
    int force_event_mode = -1;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", flag);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--mode") mode = need("--mode");
        else if (a == "--inputs") inputs_path = need("--inputs");
        else if (a == "--n") N = std::stoi(need("--n"));
        else if (a == "--b") B = std::stoi(need("--b"));
        else if (a == "--dtype") dtype_str = need("--dtype");
        else if (a == "--variant") variant = need("--variant");
        else if (a == "--output-mode") out_mode = need("--output-mode");
        else if (a == "--steps") n_steps = std::stoi(need("--steps"));
        else if (a == "--warm-runs") n_warm = std::stoi(need("--warm-runs"));
        else if (a == "--out-v") out_v_path = need("--out-v");
        else if (a == "--out-s") out_s_path = need("--out-s");
        else if (a == "--event-mode") force_event_mode = std::stoi(need("--event-mode"));
        else if (a == "--info") mode = "info";
        else {
            std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
            return 2;
        }
    }

    CHECK_CUDA(cudaSetDevice(0));
    CHECK_CUDA(cudaFree(0));

    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));

    if (mode == "info") {
        int drv_ver = 0, rt_ver = 0, nvrtc_maj = 0, nvrtc_min = 0;
        CHECK_CUDA(cudaDriverGetVersion(&drv_ver));
        CHECK_CUDA(cudaRuntimeGetVersion(&rt_ver));
        CHECK_NVRTC(nvrtcVersion(&nvrtc_maj, &nvrtc_min));
        std::printf(
            "{\"gpu_name\": \"%s\", \"sm\": \"sm_%d%d\", \"num_sms\": %d, "
            "\"shared_mem_per_block\": %zu, \"l2_cache_bytes\": %d, "
            "\"total_global_mem\": %zu, \"cuda_driver_version\": %d, "
            "\"cuda_runtime_version\": %d, \"nvrtc_version\": \"%d.%d\"}\n",
            prop.name, prop.major, prop.minor, prop.multiProcessorCount,
            prop.sharedMemPerBlock, prop.l2CacheSize, prop.totalGlobalMem,
            drv_ver, rt_ver, nvrtc_maj, nvrtc_min);
        return 0;
    }

    CompiledModule cm = compile_kernels(prop.major, prop.minor);
    auto inp = load_npz_f64(inputs_path);

    int rc = 0;
    if (dtype_str == "float32") {
        rc = run_typed<float>(cm, inp, N, B, dtype_str, variant, out_mode, n_steps, n_warm,
                              out_v_path, out_s_path, mode, prop.multiProcessorCount,
                              prop.sharedMemPerBlock, force_event_mode);
    } else if (dtype_str == "float64") {
        rc = run_typed<double>(cm, inp, N, B, dtype_str, variant, out_mode, n_steps, n_warm,
                               out_v_path, out_s_path, mode, prop.multiProcessorCount,
                               prop.sharedMemPerBlock, force_event_mode);
    } else {
        std::fprintf(stderr, "Unsupported dtype: %s\n", dtype_str.c_str());
        return 2;
    }

    CHECK_CU(cuModuleUnload(cm.mod));
    return rc;
}

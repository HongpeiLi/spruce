/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef PREFOS_CUDA_HASH_CUH
#define PREFOS_CUDA_HASH_CUH

#include "PREFOS_CudaWorkspaceInternal.cuh"
#include <climits>
#include <cmath>
#include <cub/device/device_radix_sort.cuh>

namespace prefos_cuda_hash
{
template <typename T>
inline cudaError_t reserve(T *&pointer, size_t count, cudaStream_t stream)
{
    if (pointer || count == 0) return cudaSuccess;
    return cudaMallocAsync(reinterpret_cast<void **>(&pointer), count * sizeof(T),
                           stream);
}

inline cudaError_t prepare(PreFOSCudaWorkspace *context)
{
    auto &h = context->hash;
    size_t n = context->rows > context->columns ? context->rows : context->columns;
#define HASH_RESERVE(field, count)                                                  \
    do                                                                              \
    {                                                                               \
        cudaError_t e = reserve(h.field, count, context->stream);                   \
        if (e != cudaSuccess) return e;                                             \
    } while (0)
    HASH_RESERVE(keys_in, n);
    HASH_RESERVE(keys_out, n);
    HASH_RESERVE(ids_in, n);
    HASH_RESERVE(ids_out, n);
    HASH_RESERVE(support, n);
    HASH_RESERVE(coefficient, n);
    HASH_RESERVE(active, 1);
    HASH_RESERVE(eligible, context->columns);
    HASH_RESERVE(dirty, context->rows);
#undef HASH_RESERVE
    return cudaSuccess;
}

inline cudaError_t sort(PreFOSCudaWorkspace *context, size_t count)
{
    if (count == 0) return cudaSuccess;
    auto &h = context->hash;
    size_t bytes = 0;
    cudaError_t status = cub::DeviceRadixSort::SortPairs(
        nullptr, bytes, h.keys_in, h.keys_out, h.ids_in, h.ids_out,
        static_cast<int>(count), 0, 64, context->stream);
    if (status != cudaSuccess) return status;
    if (h.sort_bytes < bytes)
    {
        void *storage = nullptr;
        status = cudaMallocAsync(&storage, bytes, context->stream);
        if (status != cudaSuccess) return status;
        status = cudaFreeAsync(h.sort_storage, context->stream);
        if (status != cudaSuccess)
        {
            cudaFreeAsync(storage, context->stream);
            return status;
        }
        h.sort_storage = storage;
        h.sort_bytes = bytes;
    }
    return cub::DeviceRadixSort::SortPairs(
        h.sort_storage, h.sort_bytes, h.keys_in, h.keys_out, h.ids_in, h.ids_out,
        static_cast<int>(count), 0, 64, context->stream);
}

/* Hash contiguous segments, then concatenate them in their original order.
 * H(left || right) = H(left) * 33^len(right) + H(right) modulo 2^32.
 * Unlike a floating-point sum this gives exactly the serial CPU hash. */
template <int Width, bool Columns>
__global__ void hash_kernel(size_t count, const int *order, const int *pointers,
                            const int *indices, const double *values,
                            const unsigned char *mask, const unsigned char *dirty,
                            PreFOSCudaHashScratch h)
{
    size_t item =
        (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / Width;
    int lane = threadIdx.x % Width;
    if (item >= count) return;
    int id = order ? order[item] : static_cast<int>(item);
    int start = pointers[id], length = pointers[id + 1] - start;
    if (Width == 1 && length >= 32) return;
    bool valid = (Columns ? mask[id] != 0 : mask[id] == 0) && length > 0 &&
                 values[start] != 0.0;
    int begin = start + static_cast<int>(static_cast<size_t>(length) * lane / Width);
    int end =
        start + static_cast<int>(static_cast<size_t>(length) * (lane + 1) / Width);
    double maximum = 0.0;
    uint32_t support = 0, coefficient = 0, power = 1;
    int invalid = !valid;
    if (valid)
        for (int p = begin; p < end; ++p)
        {
            maximum = fmax(maximum, fabs(values[p]));
            support = 33U * support + static_cast<uint32_t>(indices[p]);
            power *= 33U;
            if (Columns && dirty[indices[p]]) invalid = 1;
        }
    __shared__ double maxima[Width == 256 ? 256 : 1];
    __shared__ uint32_t supports[Width == 256 ? 256 : 1];
    __shared__ uint32_t coefficients[Width == 256 ? 256 : 1];
    __shared__ uint32_t powers[Width == 256 ? 256 : 1];
    __shared__ int invalids[Width == 256 ? 256 : 1];
    if (Width == 32)
    {
        for (int offset = 16; offset > 0; offset /= 2)
        {
            maximum = fmax(maximum, __shfl_down_sync(0xffffffffU, maximum, offset));
            invalid |= __shfl_down_sync(0xffffffffU, invalid, offset);
        }
        maximum = __shfl_sync(0xffffffffU, maximum, 0);
        invalid = __shfl_sync(0xffffffffU, invalid, 0);
    }
    if (Width == 256)
    {
        maxima[lane] = maximum;
        invalids[lane] = invalid;
        __syncthreads();
        for (int offset = 128; offset > 0; offset /= 2)
        {
            if (lane < offset)
            {
                maxima[lane] = fmax(maxima[lane], maxima[lane + offset]);
                invalids[lane] |= invalids[lane + offset];
            }
            __syncthreads();
        }
        maximum = maxima[0];
        invalid = invalids[0];
    }
    if (!invalid)
    {
        double scale = values[start] > 0.0 ? 1.0 / maximum : -1.0 / maximum;
        for (int p = begin; p < end; ++p)
            coefficient = 33U * coefficient +
                          static_cast<uint32_t>(
                              static_cast<int32_t>(round(values[p] * scale * 1e6)));
        if (Width == 32)
            for (int offset = 1; offset < 32; offset *= 2)
            {
                uint32_t right_support =
                    __shfl_down_sync(0xffffffffU, support, offset);
                uint32_t right_coefficient =
                    __shfl_down_sync(0xffffffffU, coefficient, offset);
                uint32_t right_power = __shfl_down_sync(0xffffffffU, power, offset);
                if (lane + offset < 32)
                {
                    support = support * right_power + right_support;
                    coefficient = coefficient * right_power + right_coefficient;
                    power *= right_power;
                }
            }
        if (Width == 256)
        {
            supports[lane] = support;
            coefficients[lane] = coefficient;
            powers[lane] = power;
            __syncthreads();
            for (int offset = 1; offset < 256; offset *= 2)
            {
                if (lane % (2 * offset) == 0)
                {
                    supports[lane] = supports[lane] * powers[lane + offset] +
                                     supports[lane + offset];
                    coefficients[lane] = coefficients[lane] * powers[lane + offset] +
                                         coefficients[lane + offset];
                    powers[lane] *= powers[lane + offset];
                }
                __syncthreads();
            }
            support = supports[0];
            coefficient = coefficients[0];
            power = powers[0];
        }
    }
    if (lane == 0)
    {
        h.ids_in[id] = invalid ? -1 : id;
        if (invalid)
        {
            h.support[id] = h.coefficient[id] = INT_MAX;
            h.keys_in[id] = UINT64_MAX;
        }
        else
        {
            support += 5381U * power;
            coefficient += 5381U * power;
            h.support[id] = static_cast<int>(support);
            h.coefficient[id] = static_cast<int>(coefficient);
            uint64_t key = (static_cast<uint64_t>(support ^ 0x80000000U) << 32U) |
                           (coefficient ^ 0x80000000U);
            h.keys_in[id] = key;
            atomicAdd(h.active, 1);
        }
    }
}

template <bool Columns>
inline cudaError_t
launch(PreFOSCudaWorkspace *context, size_t count, const int *pointers,
       const int *indices, const double *values, const unsigned char *mask,
       const unsigned char *dirty, size_t medium_count, const int *medium_ids,
       size_t long_count, const int *long_ids)
{
    if (count)
        hash_kernel<1, Columns><<<static_cast<unsigned>((count + 255) / 256), 256, 0,
                                  context->stream>>>(
            count, nullptr, pointers, indices, values, mask, dirty, context->hash);
    if (medium_count)
        hash_kernel<32, Columns>
            <<<static_cast<unsigned>((medium_count + 7) / 8), 256, 0,
               context->stream>>>(medium_count, medium_ids, pointers, indices,
                                  values, mask, dirty, context->hash);
    if (long_count)
        hash_kernel<256, Columns>
            <<<static_cast<unsigned>(long_count), 256, 0, context->stream>>>(
                long_count, long_ids, pointers, indices, values, mask, dirty,
                context->hash);
    return cudaGetLastError();
}
} // namespace prefos_cuda_hash
#endif

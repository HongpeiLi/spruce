/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include "PREFOS_CudaHash.cuh"
#include "PREFOS_CudaLinearPropagation.h"
#include "PREFOS_CudaWorkspaceInternal.cuh"

#include <cub/device/device_radix_sort.cuh>
#include <cuda_runtime.h>

#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>

namespace
{

template <typename T>
cudaError_t copy_to_device(T *target, const T *source, size_t count,
                           cudaStream_t stream)
{
    return count == 0 ? cudaSuccess
                      : cudaMemcpyAsync(target, source, count * sizeof(T),
                                        cudaMemcpyHostToDevice, stream);
}

template <typename T>
cudaError_t copy_to_host(T *target, const T *source, size_t count,
                         cudaStream_t stream)
{
    return count == 0 ? cudaSuccess
                      : cudaMemcpyAsync(target, source, count * sizeof(T),
                                        cudaMemcpyDeviceToHost, stream);
}

PreFOSCudaPropagationStatus status_from_cuda(cudaError_t status)
{
    if (status == cudaSuccess) return PREFOS_CUDA_PROPAGATION_OK;
    if (status == cudaErrorMemoryAllocation)
        return PREFOS_CUDA_PROPAGATION_OUT_OF_MEMORY;
    return PREFOS_CUDA_PROPAGATION_ERROR;
}

} // namespace

extern "C" PreFOSCudaPropagationStatus prefos_cuda_parallel_row_hash_sort(
    PreFOSCudaWorkspace *context, const unsigned char *remove_rows,
    int *sorted_rows, int *support_hashes, int *coefficient_hashes,
    size_t *active_rows, double *milliseconds)
{
    using Clock = std::chrono::steady_clock;
    auto start = Clock::now();
    int host_active = 0;
    cudaError_t cuda_status = cudaSuccess;
    PreFOSCudaPropagationStatus result = PREFOS_CUDA_PROPAGATION_OK;

    if (active_rows) *active_rows = 0;
    if (milliseconds) *milliseconds = 0.0;
    if (!context || !remove_rows || !sorted_rows || !support_hashes ||
        !coefficient_hashes || !active_rows ||
        context->rows > static_cast<size_t>(INT_MAX) ||
        context->rows > static_cast<size_t>(UINT_MAX))
        return PREFOS_CUDA_PROPAGATION_ERROR;

#define PREFOS_CUDA_PARALLEL_CHECK(call)                                   \
    do                                                                      \
    {                                                                       \
        cuda_status = (call);                                               \
        if (cuda_status != cudaSuccess)                                     \
        {                                                                   \
            result = status_from_cuda(cuda_status);                         \
            goto cleanup;                                                   \
        }                                                                   \
    } while (0)

    PREFOS_CUDA_PARALLEL_CHECK(prefos_cuda_hash::prepare(context));
    PREFOS_CUDA_PARALLEL_CHECK(
        prefos_cuda_update_vector(context->remove_rows, remove_rows, context->rows,
                                  context->stream, context->mirror_remove_rows));
    PREFOS_CUDA_PARALLEL_CHECK(
        cudaMemsetAsync(context->hash.active, 0, sizeof(int), context->stream));
    PREFOS_CUDA_PARALLEL_CHECK(prefos_cuda_hash::launch<false>(
        context, context->rows, context->row_pointers, context->column_indices,
        context->values, context->remove_rows, nullptr, context->n_medium_rows,
        context->medium_rows, context->n_long_rows, context->long_rows));
    PREFOS_CUDA_PARALLEL_CHECK(prefos_cuda_hash::sort(context, context->rows));
    PREFOS_CUDA_PARALLEL_CHECK(
        copy_to_host(&host_active, context->hash.active, 1, context->stream));
    PREFOS_CUDA_PARALLEL_CHECK(copy_to_host(support_hashes, context->hash.support,
                                            context->rows, context->stream));
    PREFOS_CUDA_PARALLEL_CHECK(copy_to_host(coefficient_hashes,
                                            context->hash.coefficient, context->rows,
                                            context->stream));
    PREFOS_CUDA_PARALLEL_CHECK(copy_to_host(sorted_rows, context->hash.ids_out,
                                            context->rows, context->stream));
    PREFOS_CUDA_PARALLEL_CHECK(cudaStreamSynchronize(context->stream));
    if (host_active < 0 || static_cast<size_t>(host_active) > context->rows)
    {
        result = PREFOS_CUDA_PROPAGATION_ERROR;
        goto cleanup;
    }
    /* UINT64_MAX is also a possible live hash. Preserve the full key space
     * and discard sentinel IDs after sorting instead of changing a live key. */
    if (host_active > 0 && static_cast<size_t>(host_active) < context->rows)
    {
        size_t output = 0;
        for (size_t i = 0; i < context->rows; ++i)
            if (sorted_rows[i] >= 0) sorted_rows[output++] = sorted_rows[i];
        if (output != static_cast<size_t>(host_active))
        {
            result = PREFOS_CUDA_PROPAGATION_ERROR;
            goto cleanup;
        }
    }
    *active_rows = static_cast<size_t>(host_active);

cleanup:
    if (result != PREFOS_CUDA_PROPAGATION_OK)
        (void) cudaStreamSynchronize(context->stream);
    if (milliseconds)
        *milliseconds =
            std::chrono::duration<double, std::milli>(Clock::now() - start)
                .count();
    return result;
#undef PREFOS_CUDA_PARALLEL_CHECK
}

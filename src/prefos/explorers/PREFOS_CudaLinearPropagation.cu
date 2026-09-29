/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include "PREFOS_CudaLinearPropagation.h"
#include "PREFOS_CudaWorkspaceInternal.cuh"

#include <cub/block/block_reduce.cuh>
#include <cub/warp/warp_reduce.cuh>
#include <cuda_runtime.h>
#include <type_traits>

#include <cfloat>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <new>
#include <thread>
#include <utility>

namespace
{

constexpr int kThreads = 256;
constexpr int kLongRowThreshold = 256;

template <typename T>
cudaError_t allocate_device(T **pointer, size_t count, cudaStream_t stream)
{
    *pointer = nullptr;
    return count == 0 ? cudaSuccess
                      : cudaMallocAsync(reinterpret_cast<void **>(pointer),
                                        count * sizeof(T), stream);
}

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

__global__ void column_stats_kernel(
    size_t rows, const int *row_pointers, const int *column_indices,
    const double *values, const double *constraint_lower,
    const double *constraint_upper, const unsigned char *remove_rows,
    int *column_degrees, int *down_locked, int *up_locked)
{
    size_t row = static_cast<size_t>(blockIdx.x);
    if (row >= rows || remove_rows[row]) return;
    bool finite_lower = isfinite(constraint_lower[row]);
    bool finite_upper = isfinite(constraint_upper[row]);
    for (int p = row_pointers[row] + static_cast<int>(threadIdx.x);
         p < row_pointers[row + 1]; p += static_cast<int>(blockDim.x))
    {
        int column = column_indices[p];
        double coefficient = values[p];
        if (coefficient == 0.0) continue;
        atomicAdd(column_degrees + column, 1);
        if (coefficient > 0.0)
        {
            if (finite_lower) atomicExch(down_locked + column, 1);
            if (finite_upper) atomicExch(up_locked + column, 1);
        }
        else
        {
            if (finite_upper) atomicExch(down_locked + column, 1);
            if (finite_lower) atomicExch(up_locked + column, 1);
        }
    }
}

#include "PREFOS_CudaLinearPropagationKernels.cuh"

enum class WarmupPhase
{
    idle,
    running,
    ready,
    failed
};

struct WarmupState
{
    std::mutex mutex;
    std::condition_variable condition;
    std::thread worker;
    WarmupPhase phase = WarmupPhase::idle;
    PreFOSCudaPropagationStatus status = PREFOS_CUDA_PROPAGATION_UNAVAILABLE;

    ~WarmupState()
    {
        if (worker.joinable()) worker.join();
    }
};

WarmupState &warmup_state()
{
    static WarmupState state;
    return state;
}

PreFOSCudaPropagationStatus perform_warmup()
{
    int device = 0;
    int device_count = 0;
    cudaMemPool_t pool;
    uint64_t release_threshold = UINT64_MAX;
    cudaError_t status = cudaGetDeviceCount(&device_count);
    if (status != cudaSuccess || device_count == 0)
        return PREFOS_CUDA_PROPAGATION_UNAVAILABLE;
    status = cudaFree(nullptr);
    if (status != cudaSuccess) return status_from_cuda(status);
    status = cudaGetDevice(&device);
    if (status != cudaSuccess) return status_from_cuda(status);
    status = cudaDeviceGetDefaultMemPool(&pool, device);
    if (status != cudaSuccess) return status_from_cuda(status);
    status = cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold,
                                     &release_threshold);
    return status_from_cuda(status);
}

void free_context(PreFOSCudaLinearPropagationContext *context)
{
    if (!context) return;
    if (context->stream)
    {
        cudaFreeAsync(context->row_pointers, context->stream);
        cudaFreeAsync(context->column_indices, context->stream);
        cudaFreeAsync(context->values, context->stream);
        cudaFreeAsync(context->constraint_lower, context->stream);
        cudaFreeAsync(context->constraint_upper, context->stream);
        cudaFreeAsync(context->candidate_map, context->stream);
        cudaFreeAsync(context->remove_rows, context->stream);
        cudaFreeAsync(context->lower_bounds, context->stream);
        cudaFreeAsync(context->upper_bounds, context->stream);
        cudaFreeAsync(context->lower_candidates, context->stream);
        cudaFreeAsync(context->upper_candidates, context->stream);
        cudaFreeAsync(context->lower_source_rows, context->stream);
        cudaFreeAsync(context->upper_source_rows, context->stream);
        cudaFreeAsync(context->long_rows, context->stream);
        cudaFreeAsync(context->medium_rows, context->stream);
        cudaFreeAsync(context->column_length_order, context->stream);
        cudaFreeAsync(context->row_activity, context->stream);
        cudaFreeAsync(context->candidate_packet, context->stream);
        cudaFreeAsync(context->hash.keys_in, context->stream);
        cudaFreeAsync(context->hash.keys_out, context->stream);
        cudaFreeAsync(context->hash.ids_in, context->stream);
        cudaFreeAsync(context->hash.ids_out, context->stream);
        cudaFreeAsync(context->hash.support, context->stream);
        cudaFreeAsync(context->hash.coefficient, context->stream);
        cudaFreeAsync(context->hash.active, context->stream);
        cudaFreeAsync(context->hash.eligible, context->stream);
        cudaFreeAsync(context->hash.dirty, context->stream);
        cudaFreeAsync(context->hash.sort_storage, context->stream);
        if (context->linear_start) cudaEventDestroy(context->linear_start);
        if (context->linear_stop) cudaEventDestroy(context->linear_stop);
        cudaFreeAsync(context->suspected_infeasible_row, context->stream);
        cudaFreeAsync(context->numerical_error, context->stream);
        cudaFreeAsync(context->cone_types, context->stream);
        cudaFreeAsync(context->cone_starts, context->stream);
        cudaFreeAsync(context->cone_indices, context->stream);
        cudaFreeAsync(context->cone_matrix_orders, context->stream);
        cudaFreeAsync(context->cone_power_alphas, context->stream);
        cudaFreeAsync(context->cone_flags, context->stream);
        cudaFreeAsync(context->column_to_cone, context->stream);
        cudaFreeAsync(context->column_to_cone_position, context->stream);
        cudaFreeAsync(context->csc_column_pointers, context->stream);
        cudaFreeAsync(context->csc_row_indices, context->stream);
        cudaFreeAsync(context->csc_values, context->stream);
        cudaFreeAsync(context->affine_row_pointers, context->stream);
        cudaFreeAsync(context->affine_column_indices, context->stream);
        cudaFreeAsync(context->affine_values, context->stream);
        cudaFreeAsync(context->affine_offsets, context->stream);
        cudaFreeAsync(context->affine_cone_types, context->stream);
        cudaFreeAsync(context->affine_cone_starts, context->stream);
        cudaFreeAsync(context->affine_cone_indices, context->stream);
        cudaFreeAsync(context->affine_cone_matrix_orders, context->stream);
        cudaFreeAsync(context->affine_cone_power_alphas, context->stream);
        cudaFreeAsync(context->affine_lower_bounds, context->stream);
        cudaFreeAsync(context->affine_upper_bounds, context->stream);
        cudaFreeAsync(context->affine_lower_candidates, context->stream);
        cudaFreeAsync(context->affine_upper_candidates, context->stream);
        cudaFreeAsync(context->affine_cone_flags, context->stream);
        cudaFreeAsync(context->cone_activity_group_keys, context->stream);
        cudaFreeAsync(context->cone_activity_group_offsets, context->stream);
        cudaFreeAsync(context->cone_activity_sorted_positions, context->stream);
        cudaStreamSynchronize(context->stream);
        cudaStreamDestroy(context->stream);
    }
    if (context->host_candidate_packet) cudaFreeHost(context->host_candidate_packet);
    std::free(context->mirror_lower_bounds.data);
    std::free(context->mirror_upper_bounds.data);
    std::free(context->mirror_constraint_lower.data);
    std::free(context->mirror_constraint_upper.data);
    std::free(context->mirror_candidate_map.data);
    std::free(context->mirror_remove_rows.data);
    delete context;
}

} // namespace

extern "C" PreFOSCudaPropagationStatus prefos_cuda_linear_propagation_warmup(void)
{
    (void) prefos_cuda_linear_propagation_warmup_async();
    return prefos_cuda_linear_propagation_warmup_wait();
}

extern "C" int prefos_cuda_linear_propagation_warmup_async(void)
{
    WarmupState &state = warmup_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    if (state.phase == WarmupPhase::ready || state.phase == WarmupPhase::running)
        return 1;
    if (state.phase == WarmupPhase::failed) return 0;
    state.phase = WarmupPhase::running;
    try
    {
        state.worker = std::thread(
            [&state]()
            {
                PreFOSCudaPropagationStatus status = perform_warmup();
                {
                    std::lock_guard<std::mutex> worker_lock(state.mutex);
                    state.status = status;
                    state.phase = status == PREFOS_CUDA_PROPAGATION_OK
                                      ? WarmupPhase::ready
                                      : WarmupPhase::failed;
                }
                state.condition.notify_all();
            });
    }
    catch (...)
    {
        state.status = PREFOS_CUDA_PROPAGATION_ERROR;
        state.phase = WarmupPhase::failed;
        return 0;
    }
    return 1;
}

extern "C" int prefos_cuda_linear_propagation_warmup_ready(void)
{
    WarmupState &state = warmup_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    return state.phase == WarmupPhase::ready;
}

extern "C" PreFOSCudaPropagationStatus prefos_cuda_linear_propagation_warmup_wait(void)
{
    WarmupState &state = warmup_state();
    std::thread completed_worker;
    PreFOSCudaPropagationStatus status;
    {
        std::unique_lock<std::mutex> lock(state.mutex);
        if (state.phase == WarmupPhase::idle)
        {
            lock.unlock();
            if (!prefos_cuda_linear_propagation_warmup_async())
            {
                lock.lock();
                return state.status;
            }
            lock.lock();
        }
        state.condition.wait(lock, [&state]()
                             { return state.phase != WarmupPhase::running; });
        status = state.status;
        if (state.worker.joinable()) completed_worker = std::move(state.worker);
    }
    if (completed_worker.joinable()) completed_worker.join();
    return status;
}

extern "C" void prefos_cuda_linear_propagation_release_cache(void)
{
    int device = 0;
    cudaMemPool_t pool;
    uint64_t release_threshold = 0;
    uint64_t retained_threshold = UINT64_MAX;
    if (prefos_cuda_linear_propagation_warmup_wait() != PREFOS_CUDA_PROPAGATION_OK) return;
    if (cudaGetDevice(&device) != cudaSuccess) return;
    if (cudaDeviceGetDefaultMemPool(&pool, device) != cudaSuccess) return;
    (void) cudaDeviceSynchronize();
    (void) cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold,
                                   &release_threshold);
    (void) cudaMemPoolTrimTo(pool, 0);
    (void) cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold,
                                   &retained_threshold);
}

extern "C" PreFOSCudaPropagationStatus prefos_cuda_linear_column_stats(
    size_t rows, size_t columns, size_t nnz, const int *row_pointers,
    const int *column_indices, const double *values,
    const double *constraint_lower, const double *constraint_upper,
    const unsigned char *remove_rows, int *column_degrees,
    unsigned char *down_locked, unsigned char *up_locked, double *milliseconds)
{
    using Clock = std::chrono::steady_clock;
    auto start = Clock::now();
    cudaStream_t stream = nullptr;
    int *device_row_pointers = nullptr;
    int *device_column_indices = nullptr;
    double *device_values = nullptr;
    double *device_lower = nullptr;
    double *device_upper = nullptr;
    unsigned char *device_remove_rows = nullptr;
    int *device_degrees = nullptr;
    int *device_down_locked = nullptr;
    int *device_up_locked = nullptr;
    int *host_down_locked = nullptr;
    int *host_up_locked = nullptr;
    cudaError_t cuda_status = cudaSuccess;
    PreFOSCudaPropagationStatus result = PREFOS_CUDA_PROPAGATION_OK;

    if (milliseconds) *milliseconds = 0.0;
    if ((rows > 0 && (!row_pointers || !constraint_lower || !constraint_upper ||
                      !remove_rows)) ||
        (nnz > 0 && (!column_indices || !values)) ||
        (columns > 0 && (!column_degrees || !down_locked || !up_locked)) ||
        rows > static_cast<size_t>(UINT_MAX))
        return PREFOS_CUDA_PROPAGATION_ERROR;
    result = prefos_cuda_linear_propagation_warmup();
    if (result != PREFOS_CUDA_PROPAGATION_OK) return result;
    host_down_locked = new (std::nothrow) int[columns];
    host_up_locked = new (std::nothrow) int[columns];
    if (columns > 0 && (!host_down_locked || !host_up_locked))
    {
        result = PREFOS_CUDA_PROPAGATION_OUT_OF_MEMORY;
        goto cleanup;
    }

#define PREFOS_CUDA_STATS_CHECK(call)                                               \
    do                                                                              \
    {                                                                               \
        cuda_status = (call);                                                       \
        if (cuda_status != cudaSuccess)                                             \
        {                                                                           \
            result = status_from_cuda(cuda_status);                                 \
            goto cleanup;                                                           \
        }                                                                           \
    } while (0)

    PREFOS_CUDA_STATS_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    PREFOS_CUDA_STATS_CHECK(allocate_device(&device_row_pointers, rows + 1, stream));
    PREFOS_CUDA_STATS_CHECK(allocate_device(&device_column_indices, nnz, stream));
    PREFOS_CUDA_STATS_CHECK(allocate_device(&device_values, nnz, stream));
    PREFOS_CUDA_STATS_CHECK(allocate_device(&device_lower, rows, stream));
    PREFOS_CUDA_STATS_CHECK(allocate_device(&device_upper, rows, stream));
    PREFOS_CUDA_STATS_CHECK(allocate_device(&device_remove_rows, rows, stream));
    PREFOS_CUDA_STATS_CHECK(allocate_device(&device_degrees, columns, stream));
    PREFOS_CUDA_STATS_CHECK(allocate_device(&device_down_locked, columns, stream));
    PREFOS_CUDA_STATS_CHECK(allocate_device(&device_up_locked, columns, stream));
    PREFOS_CUDA_STATS_CHECK(
        copy_to_device(device_row_pointers, row_pointers, rows + 1, stream));
    PREFOS_CUDA_STATS_CHECK(
        copy_to_device(device_column_indices, column_indices, nnz, stream));
    PREFOS_CUDA_STATS_CHECK(copy_to_device(device_values, values, nnz, stream));
    PREFOS_CUDA_STATS_CHECK(copy_to_device(device_lower, constraint_lower, rows, stream));
    PREFOS_CUDA_STATS_CHECK(copy_to_device(device_upper, constraint_upper, rows, stream));
    PREFOS_CUDA_STATS_CHECK(
        copy_to_device(device_remove_rows, remove_rows, rows, stream));
    if (columns > 0)
    {
        PREFOS_CUDA_STATS_CHECK(cudaMemsetAsync(device_degrees, 0,
                                                columns * sizeof(int), stream));
        PREFOS_CUDA_STATS_CHECK(cudaMemsetAsync(device_down_locked, 0,
                                                columns * sizeof(int), stream));
        PREFOS_CUDA_STATS_CHECK(cudaMemsetAsync(device_up_locked, 0,
                                                columns * sizeof(int), stream));
    }
    if (rows > 0)
    {
        column_stats_kernel<<<static_cast<unsigned int>(rows), kThreads, 0, stream>>>(
            rows, device_row_pointers, device_column_indices, device_values,
            device_lower, device_upper, device_remove_rows, device_degrees,
            device_down_locked, device_up_locked);
        PREFOS_CUDA_STATS_CHECK(cudaGetLastError());
    }
    PREFOS_CUDA_STATS_CHECK(
        copy_to_host(column_degrees, device_degrees, columns, stream));
    PREFOS_CUDA_STATS_CHECK(
        copy_to_host(host_down_locked, device_down_locked, columns, stream));
    PREFOS_CUDA_STATS_CHECK(
        copy_to_host(host_up_locked, device_up_locked, columns, stream));
    PREFOS_CUDA_STATS_CHECK(cudaStreamSynchronize(stream));
    for (size_t column = 0; column < columns; ++column)
    {
        down_locked[column] = static_cast<unsigned char>(host_down_locked[column] != 0);
        up_locked[column] = static_cast<unsigned char>(host_up_locked[column] != 0);
    }

cleanup:
    if (stream)
    {
        cudaFreeAsync(device_row_pointers, stream);
        cudaFreeAsync(device_column_indices, stream);
        cudaFreeAsync(device_values, stream);
        cudaFreeAsync(device_lower, stream);
        cudaFreeAsync(device_upper, stream);
        cudaFreeAsync(device_remove_rows, stream);
        cudaFreeAsync(device_degrees, stream);
        cudaFreeAsync(device_down_locked, stream);
        cudaFreeAsync(device_up_locked, stream);
        (void) cudaStreamSynchronize(stream);
        (void) cudaStreamDestroy(stream);
    }
    delete[] host_down_locked;
    delete[] host_up_locked;
    if (milliseconds)
        *milliseconds =
            std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    return result;
#undef PREFOS_CUDA_STATS_CHECK
}

extern "C" PreFOSCudaPropagationStatus prefos_cuda_workspace_column_stats(
    PreFOSCudaWorkspace *context, const double *constraint_lower,
    const double *constraint_upper, const unsigned char *remove_rows,
    int *column_degrees, unsigned char *down_locked,
    unsigned char *up_locked, double *milliseconds)
{
    using Clock = std::chrono::steady_clock;
    auto start = Clock::now();
    int *device_degrees = nullptr, *device_down_locked = nullptr;
    int *device_up_locked = nullptr;
    int *host_down_locked = nullptr, *host_up_locked = nullptr;
    cudaError_t cuda_status = cudaSuccess;
    PreFOSCudaPropagationStatus result = PREFOS_CUDA_PROPAGATION_OK;

    if (milliseconds) *milliseconds = 0.0;
    if (!context || !constraint_lower || !constraint_upper || !remove_rows ||
        !column_degrees || !down_locked || !up_locked ||
        context->rows > static_cast<size_t>(UINT_MAX))
        return PREFOS_CUDA_PROPAGATION_ERROR;
    host_down_locked = new (std::nothrow) int[context->columns];
    host_up_locked = new (std::nothrow) int[context->columns];
    if (context->columns > 0 && (!host_down_locked || !host_up_locked))
    {
        result = PREFOS_CUDA_PROPAGATION_OUT_OF_MEMORY;
        goto cleanup;
    }

#define PREFOS_CUDA_WORKSPACE_STATS_CHECK(call)                              \
    do                                                                        \
    {                                                                         \
        cuda_status = (call);                                                 \
        if (cuda_status != cudaSuccess)                                       \
        {                                                                     \
            result = status_from_cuda(cuda_status);                           \
            goto cleanup;                                                     \
        }                                                                     \
    } while (0)

    PREFOS_CUDA_WORKSPACE_STATS_CHECK(prefos_cuda_update_vector(
        context->constraint_lower, constraint_lower, context->rows, context->stream,
        context->mirror_constraint_lower));
    PREFOS_CUDA_WORKSPACE_STATS_CHECK(prefos_cuda_update_vector(
        context->constraint_upper, constraint_upper, context->rows, context->stream,
        context->mirror_constraint_upper));
    PREFOS_CUDA_WORKSPACE_STATS_CHECK(
        prefos_cuda_update_vector(context->remove_rows, remove_rows, context->rows,
                                  context->stream, context->mirror_remove_rows));
    PREFOS_CUDA_WORKSPACE_STATS_CHECK(
        allocate_device(&device_degrees, context->columns, context->stream));
    PREFOS_CUDA_WORKSPACE_STATS_CHECK(allocate_device(
        &device_down_locked, context->columns, context->stream));
    PREFOS_CUDA_WORKSPACE_STATS_CHECK(allocate_device(
        &device_up_locked, context->columns, context->stream));
    PREFOS_CUDA_WORKSPACE_STATS_CHECK(cudaMemsetAsync(
        device_degrees, 0, context->columns * sizeof(int), context->stream));
    PREFOS_CUDA_WORKSPACE_STATS_CHECK(cudaMemsetAsync(
        device_down_locked, 0, context->columns * sizeof(int),
        context->stream));
    PREFOS_CUDA_WORKSPACE_STATS_CHECK(cudaMemsetAsync(
        device_up_locked, 0, context->columns * sizeof(int),
        context->stream));
    if (context->rows > 0)
    {
        column_stats_kernel<<<static_cast<unsigned int>(context->rows),
                              kThreads, 0, context->stream>>>(
            context->rows, context->row_pointers, context->column_indices,
            context->values, context->constraint_lower,
            context->constraint_upper, context->remove_rows, device_degrees,
            device_down_locked, device_up_locked);
        PREFOS_CUDA_WORKSPACE_STATS_CHECK(cudaGetLastError());
    }
    PREFOS_CUDA_WORKSPACE_STATS_CHECK(copy_to_host(
        column_degrees, device_degrees, context->columns, context->stream));
    PREFOS_CUDA_WORKSPACE_STATS_CHECK(copy_to_host(
        host_down_locked, device_down_locked, context->columns,
        context->stream));
    PREFOS_CUDA_WORKSPACE_STATS_CHECK(copy_to_host(
        host_up_locked, device_up_locked, context->columns, context->stream));
    PREFOS_CUDA_WORKSPACE_STATS_CHECK(cudaStreamSynchronize(context->stream));
    for (size_t column = 0; column < context->columns; ++column)
    {
        down_locked[column] =
            static_cast<unsigned char>(host_down_locked[column] != 0);
        up_locked[column] =
            static_cast<unsigned char>(host_up_locked[column] != 0);
    }

cleanup:
    cudaFreeAsync(device_degrees, context->stream);
    cudaFreeAsync(device_down_locked, context->stream);
    cudaFreeAsync(device_up_locked, context->stream);
    (void) cudaStreamSynchronize(context->stream);
    delete[] host_down_locked;
    delete[] host_up_locked;
    if (milliseconds)
        *milliseconds =
            std::chrono::duration<double, std::milli>(Clock::now() - start)
                .count();
    return result;
#undef PREFOS_CUDA_WORKSPACE_STATS_CHECK
}

extern "C" PreFOSCudaPropagationStatus prefos_cuda_workspace_create(
    size_t rows, size_t columns, size_t nnz, const int *row_pointers,
    const int *column_indices, const double *values, const double *constraint_lower,
    const double *constraint_upper, const int *candidate_map,
    const unsigned char *remove_rows, size_t n_cones, const int *cone_types,
    const int *cone_starts, const int *cone_indices,
    const int *cone_matrix_orders, const double *cone_power_alphas,
    const int *column_to_cone, const int *column_to_cone_position,
    PreFOSCudaWorkspace **output, double *setup_milliseconds, size_t *long_rows)
{
    using Clock = std::chrono::steady_clock;
    auto start = Clock::now();
    PreFOSCudaWorkspace *context;
    int *host_long_rows = nullptr;
    cudaError_t status;
    PreFOSCudaPropagationStatus warmup_status;

    if (!output) return PREFOS_CUDA_PROPAGATION_ERROR;
    *output = nullptr;
    if (setup_milliseconds) *setup_milliseconds = 0.0;
    if (long_rows) *long_rows = 0;
    warmup_status = prefos_cuda_linear_propagation_warmup();
    if (warmup_status != PREFOS_CUDA_PROPAGATION_OK) return warmup_status;
    context = new (std::nothrow) PreFOSCudaWorkspace{};
    if (!context) return PREFOS_CUDA_PROPAGATION_OUT_OF_MEMORY;
    context->rows = rows;
    context->columns = columns;
    context->nnz = nnz;
    context->n_cones = n_cones;
    context->n_cone_indices =
        n_cones > 0 && cone_starts ? static_cast<size_t>(cone_starts[n_cones]) : 0;

#define PREFOS_CUDA_CHECK(call)                                                        \
    do                                                                              \
    {                                                                               \
        status = (call);                                                            \
        if (status != cudaSuccess)                                                  \
        {                                                                           \
            PreFOSCudaPropagationStatus result = status_from_cuda(status);             \
            delete[] host_long_rows;                                                \
            free_context(context);                                                  \
            return result;                                                          \
        }                                                                           \
    } while (0)

    PREFOS_CUDA_CHECK(
        cudaStreamCreateWithFlags(&context->stream, cudaStreamNonBlocking));
    host_long_rows = new (std::nothrow) int[rows];
    if (rows > 0 && !host_long_rows)
    {
        free_context(context);
        return PREFOS_CUDA_PROPAGATION_OUT_OF_MEMORY;
    }
    for (size_t row = 0; row < rows; ++row)
        if (row_pointers[row + 1] - row_pointers[row] >= kLongRowThreshold)
            host_long_rows[context->n_long_rows++] = static_cast<int>(row);
    for (size_t row = 0; row < rows; ++row)
        if (row_pointers[row + 1] - row_pointers[row] >= 32 &&
            row_pointers[row + 1] - row_pointers[row] < kLongRowThreshold)
            host_long_rows[context->n_long_rows + context->n_medium_rows++] =
                static_cast<int>(row);

    PREFOS_CUDA_CHECK(
        allocate_device(&context->row_pointers, rows + 1, context->stream));
    PREFOS_CUDA_CHECK(allocate_device(&context->column_indices, nnz, context->stream));
    PREFOS_CUDA_CHECK(allocate_device(&context->values, nnz, context->stream));
    PREFOS_CUDA_CHECK(
        allocate_device(&context->constraint_lower, rows, context->stream));
    PREFOS_CUDA_CHECK(
        allocate_device(&context->constraint_upper, rows, context->stream));
    PREFOS_CUDA_CHECK(
        allocate_device(&context->candidate_map, columns, context->stream));
    PREFOS_CUDA_CHECK(allocate_device(&context->remove_rows, rows, context->stream));
    PREFOS_CUDA_CHECK(
        allocate_device(&context->lower_bounds, columns, context->stream));
    PREFOS_CUDA_CHECK(
        allocate_device(&context->upper_bounds, columns, context->stream));
    PREFOS_CUDA_CHECK(
        allocate_device(&context->lower_candidates, columns, context->stream));
    PREFOS_CUDA_CHECK(
        allocate_device(&context->upper_candidates, columns, context->stream));
    PREFOS_CUDA_CHECK(
        allocate_device(&context->lower_source_rows, columns, context->stream));
    PREFOS_CUDA_CHECK(
        allocate_device(&context->upper_source_rows, columns, context->stream));
    PREFOS_CUDA_CHECK(
        allocate_device(&context->long_rows, context->n_long_rows, context->stream));
    PREFOS_CUDA_CHECK(allocate_device(&context->medium_rows, context->n_medium_rows,
                                      context->stream));
    PREFOS_CUDA_CHECK(
        allocate_device(&context->suspected_infeasible_row, 1, context->stream));
    PREFOS_CUDA_CHECK(allocate_device(&context->numerical_error, 1, context->stream));
    PREFOS_CUDA_CHECK(
        allocate_device(&context->cone_types, n_cones, context->stream));
    PREFOS_CUDA_CHECK(
        allocate_device(&context->cone_starts, n_cones > 0 ? n_cones + 1 : 0,
                        context->stream));
    PREFOS_CUDA_CHECK(allocate_device(&context->cone_indices,
                                      context->n_cone_indices, context->stream));
    PREFOS_CUDA_CHECK(
        allocate_device(&context->cone_matrix_orders, n_cones, context->stream));
    PREFOS_CUDA_CHECK(
        allocate_device(&context->cone_power_alphas, n_cones, context->stream));
    PREFOS_CUDA_CHECK(
        allocate_device(&context->cone_flags, n_cones, context->stream));
    PREFOS_CUDA_CHECK(
        allocate_device(&context->column_to_cone, n_cones > 0 ? columns : 0,
                        context->stream));
    PREFOS_CUDA_CHECK(allocate_device(&context->column_to_cone_position,
                                      n_cones > 0 ? columns : 0,
                                      context->stream));

    PREFOS_CUDA_CHECK(copy_to_device(context->row_pointers, row_pointers, rows + 1,
                                  context->stream));
    PREFOS_CUDA_CHECK(copy_to_device(context->column_indices, column_indices, nnz,
                                  context->stream));
    PREFOS_CUDA_CHECK(copy_to_device(context->values, values, nnz, context->stream));
    PREFOS_CUDA_CHECK(prefos_cuda_update_vector(
        context->constraint_lower, constraint_lower, rows, context->stream,
        context->mirror_constraint_lower));
    PREFOS_CUDA_CHECK(prefos_cuda_update_vector(
        context->constraint_upper, constraint_upper, rows, context->stream,
        context->mirror_constraint_upper));
    PREFOS_CUDA_CHECK(
        prefos_cuda_update_vector(context->candidate_map, candidate_map, columns,
                                  context->stream, context->mirror_candidate_map));
    PREFOS_CUDA_CHECK(prefos_cuda_update_vector(context->remove_rows, remove_rows,
                                                rows, context->stream,
                                                context->mirror_remove_rows));
    PREFOS_CUDA_CHECK(copy_to_device(context->long_rows, host_long_rows,
                                  context->n_long_rows, context->stream));
    PREFOS_CUDA_CHECK(copy_to_device(context->medium_rows,
                                     host_long_rows + context->n_long_rows,
                                     context->n_medium_rows, context->stream));
    PREFOS_CUDA_CHECK(
        copy_to_device(context->cone_types, cone_types, n_cones, context->stream));
    PREFOS_CUDA_CHECK(copy_to_device(context->cone_starts, cone_starts,
                                     n_cones > 0 ? n_cones + 1 : 0,
                                     context->stream));
    PREFOS_CUDA_CHECK(copy_to_device(context->cone_indices, cone_indices,
                                     context->n_cone_indices, context->stream));
    PREFOS_CUDA_CHECK(copy_to_device(context->cone_matrix_orders,
                                     cone_matrix_orders, n_cones,
                                     context->stream));
    PREFOS_CUDA_CHECK(copy_to_device(context->cone_power_alphas,
                                     cone_power_alphas, n_cones,
                                     context->stream));
    PREFOS_CUDA_CHECK(copy_to_device(context->column_to_cone, column_to_cone,
                                     n_cones > 0 ? columns : 0,
                                     context->stream));
    PREFOS_CUDA_CHECK(copy_to_device(context->column_to_cone_position,
                                     column_to_cone_position,
                                     n_cones > 0 ? columns : 0,
                                     context->stream));
    PREFOS_CUDA_CHECK(cudaStreamSynchronize(context->stream));
    delete[] host_long_rows;
    host_long_rows = nullptr;
    *output = context;
    if (long_rows) *long_rows = context->n_long_rows;
    if (setup_milliseconds)
        *setup_milliseconds =
            std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    return PREFOS_CUDA_PROPAGATION_OK;
#undef PREFOS_CUDA_CHECK
}

extern "C" PreFOSCudaPropagationStatus prefos_cuda_linear_propagation_create(
    size_t rows, size_t columns, size_t nnz, const int *row_pointers,
    const int *column_indices, const double *values,
    const double *constraint_lower, const double *constraint_upper,
    const int *candidate_map, const unsigned char *remove_rows,
    PreFOSCudaLinearPropagationContext **output, double *setup_milliseconds,
    size_t *long_rows)
{
    return prefos_cuda_workspace_create(
        rows, columns, nnz, row_pointers, column_indices, values,
        constraint_lower, constraint_upper, candidate_map, remove_rows, 0,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, output,
        setup_milliseconds, long_rows);
}

extern "C" PreFOSCudaPropagationStatus prefos_cuda_linear_propagation_round(
    PreFOSCudaLinearPropagationContext *context, const double *lower_bounds,
    const double *upper_bounds, const double *constraint_lower,
    const double *constraint_upper, const unsigned char *remove_rows,
    const int *candidate_map, double feasibility_tolerance,
    double maximum_inferred_bound_magnitude, double *lower_candidates,
    double *upper_candidates, int *lower_source_rows, int *upper_source_rows,
    int *suspected_infeasible_row, double *transfer_milliseconds,
    double *kernel_milliseconds)
{
    using Clock = std::chrono::steady_clock;
    auto total_start = Clock::now();
    cudaError_t status;
    int numerical_error = 0;
    float elapsed = 0.0F;
    if (!context) return PREFOS_CUDA_PROPAGATION_ERROR;
    unsigned int column_blocks =
        static_cast<unsigned int>((context->columns + kThreads - 1) / kThreads);
    unsigned int row_blocks =
        static_cast<unsigned int>((context->rows + kThreads - 1) / kThreads);
    if (transfer_milliseconds) *transfer_milliseconds = 0.0;
    if (kernel_milliseconds) *kernel_milliseconds = 0.0;

#define PREFOS_CUDA_ROUND_CHECK(call)                                               \
    do                                                                              \
    {                                                                               \
        status = (call);                                                            \
        if (status != cudaSuccess)                                                  \
        {                                                                           \
            return status_from_cuda(status);                                        \
        }                                                                           \
    } while (0)

    if (context->columns >= 4096 && !context->candidate_packet)
    {
        context->candidate_capacity = context->columns / 32 + 32;
        if (context->candidate_capacity > 8192) context->candidate_capacity = 8192;
        size_t bytes =
            sizeof(PreFOSCudaCandidateHeader) +
            context->candidate_capacity * sizeof(PreFOSCudaBoundCandidate);
        /* Bounded pinned staging (at most 256 KiB), with a dense overflow path. */
        if (!context->host_candidate_packet)
            PREFOS_CUDA_ROUND_CHECK(cudaMallocHost(
                reinterpret_cast<void **>(&context->host_candidate_packet), bytes));
        PREFOS_CUDA_ROUND_CHECK(
            cudaMallocAsync(reinterpret_cast<void **>(&context->candidate_packet),
                            bytes, context->stream));
    }
    if (!context->row_activity)
        PREFOS_CUDA_ROUND_CHECK(
            allocate_device(&context->row_activity, context->rows, context->stream));
    PREFOS_CUDA_ROUND_CHECK(prefos_cuda_update_vector(
        context->lower_bounds, lower_bounds, context->columns, context->stream,
        context->mirror_lower_bounds));
    PREFOS_CUDA_ROUND_CHECK(prefos_cuda_update_vector(
        context->upper_bounds, upper_bounds, context->columns, context->stream,
        context->mirror_upper_bounds));
    PREFOS_CUDA_ROUND_CHECK(prefos_cuda_update_vector(
        context->constraint_lower, constraint_lower, context->rows, context->stream,
        context->mirror_constraint_lower));
    PREFOS_CUDA_ROUND_CHECK(prefos_cuda_update_vector(
        context->constraint_upper, constraint_upper, context->rows, context->stream,
        context->mirror_constraint_upper));
    PREFOS_CUDA_ROUND_CHECK(
        prefos_cuda_update_vector(context->remove_rows, remove_rows, context->rows,
                                  context->stream, context->mirror_remove_rows));
    if (candidate_map)
        PREFOS_CUDA_ROUND_CHECK(prefos_cuda_update_vector(
            context->candidate_map, candidate_map, context->columns, context->stream,
            context->mirror_candidate_map));
    if (!context->linear_start)
        PREFOS_CUDA_ROUND_CHECK(cudaEventCreate(&context->linear_start));
    if (!context->linear_stop)
        PREFOS_CUDA_ROUND_CHECK(cudaEventCreate(&context->linear_stop));
    PREFOS_CUDA_ROUND_CHECK(cudaEventRecord(context->linear_start, context->stream));
    initialize_round_kernel<<<column_blocks, kThreads, 0, context->stream>>>(
        context->columns, context->lower_candidates, context->upper_candidates,
        context->lower_source_rows, context->upper_source_rows,
        context->suspected_infeasible_row, context->numerical_error,
        context->candidate_packet);
    PREFOS_CUDA_ROUND_CHECK(cudaGetLastError());
    propagation_kernel<<<row_blocks, kThreads, 0, context->stream>>>(
        context->rows, context->row_pointers, context->column_indices,
        context->values, context->constraint_lower, context->constraint_upper,
        context->candidate_map, context->remove_rows, context->lower_bounds,
        context->upper_bounds, feasibility_tolerance,
        maximum_inferred_bound_magnitude, context->lower_candidates,
        context->upper_candidates, context->lower_source_rows,
        context->upper_source_rows, context->suspected_infeasible_row,
        context->numerical_error, context->row_activity, false);
    PREFOS_CUDA_ROUND_CHECK(cudaGetLastError());
    if (context->n_medium_rows > 0)
    {
        tiled_row_propagation_kernel<32>
            <<<static_cast<unsigned int>((context->n_medium_rows + 7) / 8), kThreads,
               0, context->stream>>>(
                context->n_medium_rows, context->medium_rows, context->row_pointers,
                context->column_indices, context->values, context->constraint_lower,
                context->constraint_upper, context->candidate_map,
                context->remove_rows, context->lower_bounds, context->upper_bounds,
                feasibility_tolerance, maximum_inferred_bound_magnitude,
                context->lower_candidates, context->upper_candidates,
                context->lower_source_rows, context->upper_source_rows,
                context->suspected_infeasible_row, context->numerical_error,
                context->row_activity, false);
        PREFOS_CUDA_ROUND_CHECK(cudaGetLastError());
    }
    if (context->n_long_rows > 0)
    {
        tiled_row_propagation_kernel<256>
            <<<static_cast<unsigned int>(context->n_long_rows), kThreads, 0,
               context->stream>>>(
                context->n_long_rows, context->long_rows, context->row_pointers,
                context->column_indices, context->values, context->constraint_lower,
                context->constraint_upper, context->candidate_map,
                context->remove_rows, context->lower_bounds, context->upper_bounds,
                feasibility_tolerance, maximum_inferred_bound_magnitude,
                context->lower_candidates, context->upper_candidates,
                context->lower_source_rows, context->upper_source_rows,
                context->suspected_infeasible_row, context->numerical_error,
                context->row_activity, false);
        PREFOS_CUDA_ROUND_CHECK(cudaGetLastError());
    }
    if (context->csc_ready)
    {
        recover_sources_csc<<<column_blocks, kThreads, 0, context->stream>>>(
            context->columns, context->csc_column_pointers, context->csc_row_indices,
            context->csc_values, context->row_activity, context->constraint_lower,
            context->constraint_upper, context->lower_bounds, context->upper_bounds,
            maximum_inferred_bound_magnitude, context->lower_candidates,
            context->upper_candidates, context->lower_source_rows,
            context->upper_source_rows);
    }
    else
    {
        recover_sources_csr<1><<<row_blocks, kThreads, 0, context->stream>>>(
            context->rows, nullptr, context->row_pointers, context->column_indices,
            context->values, context->row_activity, context->candidate_map,
            context->constraint_lower, context->constraint_upper,
            context->lower_bounds, context->upper_bounds,
            maximum_inferred_bound_magnitude, context->lower_candidates,
            context->upper_candidates, context->lower_source_rows,
            context->upper_source_rows);
        if (context->n_medium_rows)
            recover_sources_csr<32>
                <<<static_cast<unsigned>((context->n_medium_rows + 7) / 8), kThreads,
                   0, context->stream>>>(
                    context->n_medium_rows, context->medium_rows,
                    context->row_pointers, context->column_indices, context->values,
                    context->row_activity, context->candidate_map,
                    context->constraint_lower, context->constraint_upper,
                    context->lower_bounds, context->upper_bounds,
                    maximum_inferred_bound_magnitude, context->lower_candidates,
                    context->upper_candidates, context->lower_source_rows,
                    context->upper_source_rows);
        if (context->n_long_rows)
            recover_sources_csr<256><<<static_cast<unsigned>(context->n_long_rows),
                                       kThreads, 0, context->stream>>>(
                context->n_long_rows, context->long_rows, context->row_pointers,
                context->column_indices, context->values, context->row_activity,
                context->candidate_map, context->constraint_lower,
                context->constraint_upper, context->lower_bounds,
                context->upper_bounds, maximum_inferred_bound_magnitude,
                context->lower_candidates, context->upper_candidates,
                context->lower_source_rows, context->upper_source_rows);
    }
    PREFOS_CUDA_ROUND_CHECK(cudaGetLastError());
    if (context->candidate_packet)
    {
        pack_bound_candidates<<<column_blocks, kThreads, 0, context->stream>>>(
            context->columns, context->candidate_capacity, context->lower_candidates,
            context->upper_candidates, context->lower_source_rows,
            context->upper_source_rows, context->numerical_error,
            context->suspected_infeasible_row, context->candidate_packet);
        PREFOS_CUDA_ROUND_CHECK(cudaGetLastError());
    }
    PREFOS_CUDA_ROUND_CHECK(cudaEventRecord(context->linear_stop, context->stream));
    bool compact = false;
    if (context->candidate_packet)
    {
        size_t bytes =
            sizeof(PreFOSCudaCandidateHeader) +
            context->candidate_capacity * sizeof(PreFOSCudaBoundCandidate);
        PREFOS_CUDA_ROUND_CHECK(cudaMemcpyAsync(
            context->host_candidate_packet, context->candidate_packet, bytes,
            cudaMemcpyDeviceToHost, context->stream));
        PREFOS_CUDA_ROUND_CHECK(cudaStreamSynchronize(context->stream));
        const auto *packet = context->host_candidate_packet;
        if (packet->count < 0 ||
            static_cast<size_t>(packet->count) > context->columns)
            return PREFOS_CUDA_PROPAGATION_ERROR;
        compact = static_cast<size_t>(packet->count) <= context->candidate_capacity;
        if (compact)
        {
            numerical_error = packet->numerical_error;
            *suspected_infeasible_row = packet->infeasible_row;
            for (size_t column = 0; column < context->columns; ++column)
            {
                lower_candidates[column] = -INFINITY;
                upper_candidates[column] = INFINITY;
                lower_source_rows[column] = upper_source_rows[column] = -1;
            }
            const auto *entries =
                reinterpret_cast<const PreFOSCudaBoundCandidate *>(packet + 1);
            for (int i = 0; i < packet->count; ++i)
            {
                const auto &entry = entries[i];
                if (entry.column < 0 ||
                    static_cast<size_t>(entry.column) >= context->columns)
                    return PREFOS_CUDA_PROPAGATION_ERROR;
                lower_candidates[entry.column] = entry.lower;
                upper_candidates[entry.column] = entry.upper;
                lower_source_rows[entry.column] = entry.lower_row;
                upper_source_rows[entry.column] = entry.upper_row;
            }
        }
    }
    if (!compact)
    {
        PREFOS_CUDA_ROUND_CHECK(copy_to_host(lower_candidates,
                                             context->lower_candidates,
                                             context->columns, context->stream));
        PREFOS_CUDA_ROUND_CHECK(copy_to_host(upper_candidates,
                                             context->upper_candidates,
                                             context->columns, context->stream));
        PREFOS_CUDA_ROUND_CHECK(copy_to_host(lower_source_rows,
                                             context->lower_source_rows,
                                             context->columns, context->stream));
        PREFOS_CUDA_ROUND_CHECK(copy_to_host(upper_source_rows,
                                             context->upper_source_rows,
                                             context->columns, context->stream));
        PREFOS_CUDA_ROUND_CHECK(copy_to_host(suspected_infeasible_row,
                                             context->suspected_infeasible_row, 1,
                                             context->stream));
        PREFOS_CUDA_ROUND_CHECK(copy_to_host(
            &numerical_error, context->numerical_error, 1, context->stream));
        PREFOS_CUDA_ROUND_CHECK(cudaStreamSynchronize(context->stream));
    }
    PREFOS_CUDA_ROUND_CHECK(
        cudaEventElapsedTime(&elapsed, context->linear_start, context->linear_stop));
    if (*suspected_infeasible_row == INT_MAX) *suspected_infeasible_row = -1;
    for (size_t column = 0; column < context->columns; ++column)
    {
        if ((isfinite(lower_candidates[column]) && lower_source_rows[column] < 0) ||
            (isfinite(upper_candidates[column]) && upper_source_rows[column] < 0))
            return PREFOS_CUDA_PROPAGATION_ERROR;
    }
    if (kernel_milliseconds) *kernel_milliseconds = static_cast<double>(elapsed);
    if (transfer_milliseconds)
    {
        double total =
            std::chrono::duration<double, std::milli>(Clock::now() - total_start)
                .count();
        *transfer_milliseconds = fmax(0.0, total - static_cast<double>(elapsed));
    }
    return numerical_error ? PREFOS_CUDA_PROPAGATION_ERROR : PREFOS_CUDA_PROPAGATION_OK;
#undef PREFOS_CUDA_ROUND_CHECK
}

extern "C" void
prefos_cuda_linear_propagation_free(PreFOSCudaLinearPropagationContext *context)
{
    free_context(context);
}

extern "C" void prefos_cuda_workspace_free(PreFOSCudaWorkspace *context)
{
    free_context(context);
}

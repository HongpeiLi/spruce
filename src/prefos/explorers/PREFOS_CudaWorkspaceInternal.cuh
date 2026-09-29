/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef PREFOS_CUDA_WORKSPACE_INTERNAL_CUH
#define PREFOS_CUDA_WORKSPACE_INTERNAL_CUH

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

struct PreFOSCudaVectorMirror
{
    unsigned char *data;
    size_t bytes;
    bool valid;
};

/* These input vectors are read-only on the device. Every host writer must use
 * this helper, including cone and structural explorers sharing the workspace. */
template <typename T>
inline cudaError_t prefos_cuda_update_vector(T *target, const T *source,
                                             size_t count, cudaStream_t stream,
                                             PreFOSCudaVectorMirror &mirror)
{
    size_t bytes = count * sizeof(T);
    if (!bytes) return cudaSuccess;
    if (mirror.bytes != bytes)
    {
        std::free(mirror.data);
        mirror.data = static_cast<unsigned char *>(std::malloc(bytes));
        mirror.bytes = mirror.data ? bytes : 0;
        mirror.valid = false;
    }
    const auto *input = reinterpret_cast<const unsigned char *>(source);
    auto *output = reinterpret_cast<unsigned char *>(target);
    size_t begins[8], ends[8], segments = 0, changed = 0;
    constexpr size_t chunk = 65536;
    if (mirror.valid)
        for (size_t offset = 0; offset < bytes; offset += chunk)
        {
            size_t end = bytes - offset < chunk ? bytes : offset + chunk;
            if (std::memcmp(mirror.data + offset, input + offset, end - offset) == 0)
                continue;
            changed += end - offset;
            if (segments && ends[segments - 1] == offset)
                ends[segments - 1] = end;
            else
            {
                if (segments == 8)
                {
                    changed = bytes;
                    break;
                }
                begins[segments] = offset;
                ends[segments++] = end;
            }
        }
    if (mirror.valid && !changed) return cudaSuccess;
    if (!mirror.valid || changed > bytes / 4)
    {
        segments = 1;
        begins[0] = 0;
        ends[0] = bytes;
    }
    mirror.valid = false;
    for (size_t i = 0; i < segments; ++i)
    {
        size_t offset = begins[i], length = ends[i] - offset;
        cudaError_t status = cudaMemcpyAsync(output + offset, input + offset, length,
                                             cudaMemcpyHostToDevice, stream);
        if (status != cudaSuccess) return status;
        if (mirror.data) std::memcpy(mirror.data + offset, input + offset, length);
    }
    mirror.valid = mirror.data != nullptr;
    return cudaSuccess;
}

/* Private, stream-local storage shared by the row and column explorers. */
struct PreFOSCudaHashScratch
{
    uint64_t *keys_in, *keys_out;
    int *ids_in, *ids_out, *support, *coefficient, *active;
    unsigned char *eligible, *dirty;
    void *sort_storage;
    size_t sort_bytes;
};

struct PreFOSCudaRowActivity
{
    double minimum, maximum, minimum_error, maximum_error;
    int infinite_minimum, infinite_maximum;
    int valid;
};

struct PreFOSCudaBoundCandidate
{
    double lower, upper;
    int column, lower_row, upper_row;
};

struct PreFOSCudaCandidateHeader
{
    int count, numerical_error, infeasible_row, reserved;
};

struct PreFOSCudaWorkspace
{
    cudaStream_t stream;
    size_t rows;
    size_t columns;
    size_t nnz;
    size_t n_cones;
    size_t n_cone_indices;
    size_t n_long_rows;
    size_t n_medium_rows;
    int *medium_rows;
    PreFOSCudaHashScratch hash;
    PreFOSCudaRowActivity *row_activity;
    cudaEvent_t linear_start, linear_stop;
    PreFOSCudaCandidateHeader *candidate_packet, *host_candidate_packet;
    size_t candidate_capacity;
    PreFOSCudaVectorMirror mirror_lower_bounds, mirror_upper_bounds;
    PreFOSCudaVectorMirror mirror_constraint_lower, mirror_constraint_upper;
    PreFOSCudaVectorMirror mirror_candidate_map, mirror_remove_rows;
    int *row_pointers;
    int *column_indices;
    double *values;
    double *constraint_lower;
    double *constraint_upper;
    int *candidate_map;
    unsigned char *remove_rows;
    double *lower_bounds;
    double *upper_bounds;
    double *lower_candidates;
    double *upper_candidates;
    int *lower_source_rows;
    int *upper_source_rows;
    int *long_rows;
    int *suspected_infeasible_row;
    int *numerical_error;
    int *cone_types;
    int *cone_starts;
    int *cone_indices;
    int *cone_matrix_orders;
    double *cone_power_alphas;
    unsigned char *cone_flags;
    int *column_to_cone;
    int *column_to_cone_position;

    int csc_ready;
    size_t csc_nnz;
    int *csc_column_pointers;
    int *csc_row_indices;
    double *csc_values;
    int *column_length_order;
    size_t n_medium_columns, n_long_columns;

    size_t affine_rows;
    size_t affine_nnz;
    size_t n_affine_cones;
    int *affine_row_pointers;
    int *affine_column_indices;
    double *affine_values;
    double *affine_offsets;
    int *affine_cone_types;
    int *affine_cone_starts;
    int *affine_cone_indices;
    int *affine_cone_matrix_orders;
    double *affine_cone_power_alphas;
    double *affine_lower_bounds;
    double *affine_upper_bounds;
    double *affine_lower_candidates;
    double *affine_upper_candidates;
    unsigned char *affine_cone_flags;

    int cone_activity_groups_ready;
    size_t n_cone_activity_groups;
    uint64_t *cone_activity_group_keys;
    int *cone_activity_group_offsets;
    int *cone_activity_sorted_positions;
};

#endif

/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */
#include "PREFOS_CudaLinearPropagation.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define REQUIRE(x)                                                                  \
    do                                                                              \
    {                                                                               \
        if (!(x))                                                                   \
        {                                                                           \
            std::fprintf(stderr, "line %d: %s\n", __LINE__, #x);                    \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)
#define OK(x) REQUIRE((x) == PREFOS_CUDA_PROPAGATION_OK)

static void check_hashes(const std::vector<int> &pointers,
                         const std::vector<int> &indices,
                         const std::vector<double> &values,
                         const std::vector<unsigned char> &eligible,
                         const std::vector<unsigned char> &dirty,
                         const std::vector<int> &sorted,
                         const std::vector<int> &support,
                         const std::vector<int> &coefficient, size_t active)
{
    size_t expected = 0;
    uint64_t previous = 0;
    std::vector<unsigned char> seen(eligible.size());
    for (size_t i = 0; i < eligible.size(); ++i)
    {
        int begin = pointers[i], end = pointers[i + 1];
        bool valid = eligible[i] && end > begin && values[begin] != 0.0;
        for (int p = begin; p < end && valid; ++p)
            if (!dirty.empty() && dirty[indices[p]]) valid = false;
        if (!valid)
        {
            REQUIRE(support[i] == INT32_MAX && coefficient[i] == INT32_MAX);
            continue;
        }
        ++expected;
        double maximum = 0.0;
        uint32_t sh = 5381, ch = 5381;
        for (int p = begin; p < end; ++p)
        {
            maximum = std::fmax(maximum, std::fabs(values[p]));
            sh = 33U * sh + static_cast<uint32_t>(indices[p]);
        }
        double scale = values[begin] > 0 ? 1.0 / maximum : -1.0 / maximum;
        for (int p = begin; p < end; ++p)
            ch = 33U * ch + static_cast<uint32_t>(static_cast<int32_t>(
                                std::round(values[p] * scale * 1e6)));
        REQUIRE(static_cast<uint32_t>(support[i]) == sh);
        REQUIRE(static_cast<uint32_t>(coefficient[i]) == ch);
    }
    REQUIRE(active == expected);
    for (size_t i = 0; i < active; ++i)
    {
        int id = sorted[i];
        REQUIRE(id >= 0 && static_cast<size_t>(id) < eligible.size() && !seen[id]);
        seen[id] = 1;
        uint64_t key =
            (static_cast<uint64_t>(static_cast<uint32_t>(support[id]) ^ 0x80000000U)
             << 32) |
            (static_cast<uint32_t>(coefficient[id]) ^ 0x80000000U);
        REQUIRE(i == 0 || previous <= key);
        previous = key;
    }
}

int main()
{
    auto warmup = prefos_cuda_linear_propagation_warmup();
    if (warmup == PREFOS_CUDA_PROPAGATION_UNAVAILABLE) return 77;
    OK(warmup);
    const int lengths[] = {0, 1, 2, 31, 32, 33, 63, 127, 255, 256, 257, 1024, 4096};
    const size_t n = 8192, m = 520;
    std::vector<int> pointers(m + 1), indices, map(n), sorted(std::max(n, m)),
        support(sorted.size()), coefficient(sorted.size());
    std::vector<double> values, row_lower(m, -INFINITY), row_upper(m, 1.0),
        lower(n, 0.0), upper(n, 10.0);
    std::vector<unsigned char> removed(m), eligible(n, 1), dirty(m);
    for (size_t row = 0; row < m; ++row)
    {
        pointers[row] = static_cast<int>(indices.size());
        int length = lengths[row % 13];
        for (int p = 0; p < length; ++p)
        {
            indices.push_back(p);
            values.push_back((row % 3 == 0 ? -1.0 : 1.0) *
                             (p == 1 && row % 17 == 1 ? -1.0 : 1.0) *
                             (1.0 + (p % 7)));
        }
    }
    pointers[m] = static_cast<int>(indices.size());
    for (size_t c = 0; c < n; ++c) map[c] = static_cast<int>(c);
    PreFOSCudaWorkspace *context = nullptr;
    double ms = 0.0;
    size_t long_rows = 0, active = 0, active_nnz = 0;
    OK(prefos_cuda_linear_propagation_create(
        m, n, values.size(), pointers.data(), indices.data(), values.data(),
        row_lower.data(), row_upper.data(), map.data(), removed.data(), &context,
        &ms, &long_rows));
    REQUIRE(long_rows > 0);
    for (int pass = 0; pass < 3; ++pass)
    {
        if (pass == 1)
            for (size_t row = 0; row < m; row += 7) removed[row] = 1;
        if (pass == 2)
        {
            dirty[1] = 1;
            eligible[10] = 0;
        }
        OK(prefos_cuda_parallel_row_hash_sort(context, removed.data(), sorted.data(),
                                              support.data(), coefficient.data(),
                                              &active, &ms));
        std::vector<unsigned char> row_eligible(m);
        for (size_t row = 0; row < m; ++row) row_eligible[row] = !removed[row];
        check_hashes(pointers, indices, values, row_eligible, {}, sorted, support,
                     coefficient, active);
        std::vector<int> cp(n + 1);
        OK(prefos_cuda_workspace_build_csc(context, removed.data(), cp.data(),
                                           &active_nnz, &ms));
        std::vector<int> ri(active_nnz);
        std::vector<double> cv(active_nnz);
        OK(prefos_cuda_workspace_copy_csc(context, ri.data(), cv.data(), &ms));
        OK(prefos_cuda_parallel_column_hash_sort(
            context, eligible.data(), dirty.data(), sorted.data(), support.data(),
            coefficient.data(), &active, &ms));
        check_hashes(cp, ri, cv, eligible, dirty, sorted, support, coefficient,
                     active);
        /* Alternating row/column calls exercises scratch growth/reuse. */
    }
    std::vector<double> mixed_lower(n), mixed_upper(n);
    std::vector<int> mixed_ls(n), mixed_us(n);
    int mixed_infeasible = -1;
    double kernel_ms = 0.0;
    upper[0] = INFINITY;
    OK(prefos_cuda_linear_propagation_round(
        context, lower.data(), upper.data(), row_lower.data(), row_upper.data(),
        removed.data(), map.data(), 1e-8, 1e12, mixed_lower.data(),
        mixed_upper.data(), mixed_ls.data(), mixed_us.data(), &mixed_infeasible, &ms,
        &kernel_ms));
    REQUIRE(mixed_infeasible == -1);
    for (size_t c = 0; c < n; ++c)
    {
        if (c < 4096)
        {
            REQUIRE(std::isfinite(mixed_upper[c]));
            REQUIRE(std::fabs(mixed_upper[c] - 1.0 / (1.0 + c % 7)) < 1e-10);
            REQUIRE(mixed_us[c] >= 0 && !removed[mixed_us[c]] &&
                    mixed_us[c] % 3 != 0);
        }
        else
            REQUIRE(!std::isfinite(mixed_upper[c]));
    }
    upper[0] = 10.0;
    prefos_cuda_workspace_free(context);

    /* Dense first-round changes overflow compact output; later sparse changes
     * fit. Reuse the same workspace while changing bounds, sides and masks. */
    std::vector<int> rp(n + 1), ci(n), lo_source(n), hi_source(n);
    std::vector<double> av(n, 1.0), rl(n, -INFINITY), ru(n, 1.0), lc(n), uc(n);
    removed.assign(n, 0);
    for (size_t c = 0; c < n; ++c) rp[c] = ci[c] = static_cast<int>(c);
    rp[n] = static_cast<int>(n);
    OK(prefos_cuda_linear_propagation_create(
        n, n, n, rp.data(), ci.data(), av.data(), rl.data(), ru.data(), map.data(),
        removed.data(), &context, &ms, &long_rows));
    for (int pass = 0; pass < 5; ++pass)
    {
        if (pass == 1) std::fill(upper.begin(), upper.end(), 1.0);
        if (pass == 2)
        {
            ru[31] = 0.5;
            ru[n - 1] = 0.25;
        }
        if (pass == 3)
        {
            removed[31] = 1;
            map[n - 1] = -1;
        }
        if (pass == 4)
        {
            lower[17] = 0.1;
            ru[17] = 0.2;
        }
        if (pass == 1)
        {
            std::vector<int> cp(n + 1);
            OK(prefos_cuda_workspace_build_csc(context, removed.data(), cp.data(),
                                               &active_nnz, &ms));
        }
        int infeasible = -1;
        double kernel_ms = 0;
        OK(prefos_cuda_linear_propagation_round(
            context, lower.data(), upper.data(), rl.data(), ru.data(),
            removed.data(), map.data(), 1e-8, 1e12, lc.data(), uc.data(),
            lo_source.data(), hi_source.data(), &infeasible, &ms, &kernel_ms));
        REQUIRE(infeasible == -1);
        for (size_t c = 0; c < n; ++c)
        {
            bool tightened = !removed[c] && map[c] >= 0 && ru[c] < upper[c];
            REQUIRE(std::isfinite(uc[c]) == tightened);
            if (tightened)
            {
                REQUIRE(std::fabs(uc[c] - ru[c]) < 1e-10);
                REQUIRE(hi_source[c] == static_cast<int>(c));
            }
            REQUIRE(!std::isfinite(lc[c]));
        }
    }
    prefos_cuda_workspace_free(context);
    std::puts("CUDA hash, source recovery, delta uploads and compact/dense output "
              "tests passed");
    return 0;
}

/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */
#include "PREFOS_CudaLinearPropagation.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define OK(x)                                                                       \
    do                                                                              \
    {                                                                               \
        auto status = (x);                                                          \
        if (status != PREFOS_CUDA_PROPAGATION_OK)                                   \
        {                                                                           \
            std::fprintf(stderr, "line %d status %d\n", __LINE__, status);          \
            return 1;                                                               \
        }                                                                           \
    } while (0)
int main()
{
    if (prefos_cuda_linear_propagation_warmup() != PREFOS_CUDA_PROPAGATION_OK)
        return 77;
    const int lengths[] = {8, 64, 512, 8192};
    for (int which = 0; which < 4; ++which)
    {
        const int length = lengths[which], n = 32768, m = which == 3 ? 1024 : 8192;
        std::vector<int> rp(m + 1), ci(static_cast<size_t>(m) * length), map(n),
            cp(n + 1);
        std::vector<double> av(ci.size(), 1.0), rl(m, -INFINITY),
            ru(m, 11.0 * length), lower(n), upper(n, 10.0);
        std::vector<unsigned char> removed(m), eligible(n, 1), dirty(m);
        std::vector<int> sorted(n), sh(n), ch(n), ls(n), us(n);
        std::vector<double> lc(n), uc(n);
        for (int c = 0; c < n; ++c) map[c] = c;
        for (int row = 0; row < m; ++row)
        {
            rp[row] = row * length;
            for (int p = 0; p < length; ++p) ci[rp[row] + p] = (row * 17 + p) % n;
        }
        rp[m] = static_cast<int>(ci.size());
        PreFOSCudaWorkspace *context = nullptr;
        double ms;
        size_t long_rows, count, nnz;
        OK(prefos_cuda_linear_propagation_create(
            m, n, ci.size(), rp.data(), ci.data(), av.data(), rl.data(), ru.data(),
            map.data(), removed.data(), &context, &ms, &long_rows));
        OK(prefos_cuda_workspace_build_csc(context, removed.data(), cp.data(), &nnz,
                                           &ms));
        for (int rep = 0; rep < 7; ++rep)
        {
            double row_ms, col_ms;
            OK(prefos_cuda_parallel_row_hash_sort(context, removed.data(),
                                                  sorted.data(), sh.data(),
                                                  ch.data(), &count, &row_ms));
            OK(prefos_cuda_parallel_column_hash_sort(
                context, eligible.data(), dirty.data(), sorted.data(), sh.data(),
                ch.data(), &count, &col_ms));
            std::printf(
                "{\"length\":%d,\"repeat\":%d,\"row_ms\":%.9f,\"column_ms\":%.9f}\n",
                length, rep, row_ms, col_ms);
        }
        for (int changes = 0; changes < 3; ++changes)
        {
            for (int r = 0; r < m; ++r)
                ru[r] =
                    changes == 2 || (changes == 1 && r < 3) ? 1.0 : 11.0 * length;
            for (int rep = 0; rep < 7; ++rep)
            {
                double transfer_ms, kernel_ms;
                int infeasible;
                auto start = std::chrono::steady_clock::now();
                OK(prefos_cuda_linear_propagation_round(
                    context, lower.data(), upper.data(), rl.data(), ru.data(),
                    removed.data(), map.data(), 1e-8, 1e12, lc.data(), uc.data(),
                    ls.data(), us.data(), &infeasible, &transfer_ms, &kernel_ms));
                double total = std::chrono::duration<double, std::milli>(
                                   std::chrono::steady_clock::now() - start)
                                   .count();
                if (infeasible >= 0) return 1;
                std::printf("{\"length\":%d,\"changes\":%d,\"repeat\":%d,\"round_"
                            "ms\":%.9f,\"kernel_ms\":%.9f,\"nonkernel_ms\":%.9f}\n",
                            length, changes, rep, total, kernel_ms, transfer_ms);
            }
        }
        prefos_cuda_workspace_free(context);
    }
    return 0;
}

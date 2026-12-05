/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include "core/numerics.h"
#include "test.h"

static int comparisons(void)
{
    const PfNumerics nm = pf_numerics_default();
    CHECK(pf_le(1.0, 1.0 + 1e-9, &nm) && pf_le(1.0 + 1e-9, 1.0, &nm));
    CHECK(pf_eq(1e6, 1e6 + 1e-2, &nm)); /* relative at large scale */
    CHECK(!pf_eq(1.0, 1.0 + 1e-6, &nm));
    CHECK(pf_lt(1.0, 1.0 + 1e-6, &nm) && pf_gt(1.0 + 1e-6, 1.0, &nm));
    CHECK(pf_le(-PF_INF, -1e300, &nm) && !pf_le(PF_INF, 1e300, &nm));
    CHECK(pf_eq(PF_INF, PF_INF, &nm));
    return 0;
}

static int improvement(void)
{
    PfNumerics nm = pf_numerics_default();
    CHECK(pf_improves_lower(0.0, -PF_INF, &nm));
    CHECK(!pf_improves_lower(1.0 + 1e-4, 1.0, &nm));
    CHECK(pf_improves_lower(1.5, 1.0, &nm));
    CHECK(pf_improves_upper(0.5, 1.0, &nm) && !pf_improves_upper(1.0, 1.0, &nm));
    nm.strict = true;
    CHECK(pf_improves_lower(1.0 + 1e-12, 1.0, &nm));
    return 0;
}

static int cancellation(void)
{
    const PfNumerics nm = pf_numerics_default();
    /* 0.1 + 0.2 - 0.3 leaves rounding residue that must read as zero. */
    PfAcc acc = pf_acc(0.1);
    pf_acc_add(&acc, 0.2);
    pf_acc_add(&acc, -0.3);
    CHECK(pf_acc_value(&acc, &nm) == 0.0);
    CHECK(pf_combine(1.0, -1.0 / 3.0, 3.0, &nm) == 0.0);
    CHECK(pf_combine(1.0, -0.5, 1.0, &nm) == 0.5);
    /* Compensated summation: ten times 0.1 is 1.0 (the naive sum is
     * 0.9999999999999999). */
    acc = pf_acc(0.0);
    for (int k = 0; k < 10; ++k) pf_acc_add(&acc, 0.1);
    CHECK(pf_acc_value(&acc, &nm) == 1.0);
    /* A small result next to large terms is residue relative to their magnitude. */
    acc = pf_acc(1e16);
    pf_acc_add(&acc, 10.0);
    pf_acc_add(&acc, -1e16);
    CHECK(pf_acc_value(&acc, &nm) == 0.0);
    return 0;
}

static int widening(void)
{
    CHECK(pf_down(1.0) < 1.0 && pf_up(1.0) > 1.0);
    CHECK(pf_down(0.0) < 0.0 && pf_up(0.0) > 0.0);
    CHECK(pf_down(-PF_INF) == -PF_INF && pf_up(PF_INF) == PF_INF);
    return 0;
}

int main(void)
{
    int failures = 0;
    RUN(comparisons, failures);
    RUN(improvement, failures);
    RUN(cancellation, failures);
    RUN(widening, failures);
    return failures != 0;
}

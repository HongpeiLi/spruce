/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include "core/numerics.h"
#include "test.h"

static int comparisons(void)
{
    const SpNumerics nm = sp_numerics_default();
    CHECK(sp_le(1.0, 1.0 + 1e-9, &nm) && sp_le(1.0 + 1e-9, 1.0, &nm));
    CHECK(sp_eq(1e6, 1e6 + 1e-2, &nm)); /* relative at large scale */
    CHECK(!sp_eq(1.0, 1.0 + 1e-6, &nm));
    CHECK(sp_lt(1.0, 1.0 + 1e-6, &nm) && sp_gt(1.0 + 1e-6, 1.0, &nm));
    CHECK(sp_le(-SP_INF, -1e300, &nm) && !sp_le(SP_INF, 1e300, &nm));
    CHECK(sp_eq(SP_INF, SP_INF, &nm));
    return 0;
}

static int improvement(void)
{
    SpNumerics nm = sp_numerics_default();
    CHECK(sp_improves_lower(0.0, -SP_INF, &nm));
    CHECK(!sp_improves_lower(1.0 + 1e-4, 1.0, &nm));
    CHECK(sp_improves_lower(1.5, 1.0, &nm));
    CHECK(sp_improves_upper(0.5, 1.0, &nm) && !sp_improves_upper(1.0, 1.0, &nm));
    nm.strict = true;
    CHECK(sp_improves_lower(1.0 + 1e-12, 1.0, &nm));
    return 0;
}

static int cancellation(void)
{
    const SpNumerics nm = sp_numerics_default();
    /* 0.1 + 0.2 - 0.3 leaves rounding residue that must read as zero. */
    SpAcc acc = sp_acc(0.1);
    sp_acc_add(&acc, 0.2);
    sp_acc_add(&acc, -0.3);
    CHECK(sp_acc_value(&acc, &nm) == 0.0);
    CHECK(sp_combine(1.0, -1.0 / 3.0, 3.0, &nm) == 0.0);
    CHECK(sp_combine(1.0, -0.5, 1.0, &nm) == 0.5);
    /* Compensated summation: ten times 0.1 is 1.0 (the naive sum is
     * 0.9999999999999999). */
    acc = sp_acc(0.0);
    for (int k = 0; k < 10; ++k) sp_acc_add(&acc, 0.1);
    CHECK(sp_acc_value(&acc, &nm) == 1.0);
    /* A small result next to large terms is residue relative to their magnitude. */
    acc = sp_acc(1e16);
    sp_acc_add(&acc, 10.0);
    sp_acc_add(&acc, -1e16);
    CHECK(sp_acc_value(&acc, &nm) == 0.0);
    return 0;
}

static int widening(void)
{
    CHECK(sp_down(1.0) < 1.0 && sp_up(1.0) > 1.0);
    CHECK(sp_down(0.0) < 0.0 && sp_up(0.0) > 0.0);
    CHECK(sp_down(-SP_INF) == -SP_INF && sp_up(SP_INF) == SP_INF);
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

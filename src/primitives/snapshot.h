/*
 * Copyright 2026 Hongpei Li
 * SPDX-License-Identifier: Apache-2.0
 */

/* Snapshots of rows while presolving (design §7). A record that needs the entries
 * of a row its primitive leaves unchanged refers to a snapshot of the row on the
 * tape (tape.h). A row's snapshot is taken once and reused for as long as the row is
 * unchanged: the tape's cache subscribes, on the workspace's changes, to the kinds
 * that alter a row's entries (its coefficients, its size, its removal), and before
 * it reuses a snapshot it takes its pending changes and forgets the snapshots of the
 * rows that changed. The subscription is made on first use, so a presolve that needs
 * no row pays nothing. A tape is written by one workspace. */

#ifndef SP_SNAPSHOT_H
#define SP_SNAPSHOT_H

#include <stdint.h>

struct SpWorkspace;
struct SpSnapshotCache;

/* The number of a snapshot of row i as it is now; -1 when memory runs out, which
 * fails the tape. */
int32_t sp_snapshot_row(struct SpWorkspace *ws, int32_t i);

/* The same for row r of G (design §7, conic proofs): rows of G have snapshots as
 * rows of A do, on the same tape, reused while the row's entries stay. */
int32_t sp_snapshot_affine_row(struct SpWorkspace *ws, int32_t r);

void sp_snapshot_cache_free(struct SpSnapshotCache *cache);

#endif

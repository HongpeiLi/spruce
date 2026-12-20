<!--
Copyright 2026 Hongpei Li
SPDX-License-Identifier: Apache-2.0
-->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/spruce-wordmark-dark.svg">
    <img alt="Spruce" src="docs/assets/spruce-wordmark-light.svg" width="620">
  </picture>
</p>

# Spruce

A presolver for linear, quadratic and conic optimization problems, written in C11 with no
dependencies.

Spruce, formerly PreFOS 2, is a rewrite of PreFOS. [docs/design.md](docs/design.md)
describes the design: one mutable problem changed only by a small set of primitive
transformations, each carrying its own inverse; rules that discover reductions without
writing; a schedule in the style of PSLP; and a recovery engine that replays the inverses.
The previous implementation, PreFOS, lives on `main`.

## Status

Milestone M0 (foundation) is in place: workspace, primitives `fix`, `bound`, `side` and
`drop_row`, the tape and recovery, the schedule with the trivial rules, options and the
public interface. Milestone M1 (all LP rules) is next.

## Build

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

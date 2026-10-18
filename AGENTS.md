# AGENTS.md

Guidance for AI coding agents working in this repo. Humans: read README.md and CHANGELOG.md.

## Overview

fastumap is a UMAP dimensionality-reduction and clustering library for environments where a JIT
compiler at import time is unacceptable (serverless functions, CPU-limited containers, autoscaled
workers). It reimplements UMAP on NumPy/SciPy with precompiled Rust kernels shipped in the wheel,
so nothing is left to compile at import — import time is ~12 ms versus ~21 s for umap-learn.

Architecture:

- `src/fastumap/` — Python package. Core modules: `projection.py` (UMAP fit/transform),
  `layout.py` (SGD), `neighbors.py` (kNN), `clustering.py` (k-means, spectral, dbscan, hdbscan),
  `graph.py` (fuzzy simplicial set), `metrics.py`.
- `rust/` — Rust extension, `fastumap._accel`. Implements the SGD layout kernel and the k-means
  SIMD GEMM kernel. Built by maturin (the build backend in `pyproject.toml`) as an abi3 extension
  module and shipped in every prebuilt wheel. The Python numpy path remains as a silent fallback
  when the extension is absent (e.g. an unbuilt source checkout).
- `fastumap._accel` is the module name; `fastumap.accelerator_active()` reports whether it is live.

## Build

- Toolchain (moon, uv) pinned in `.prototools`; run `proto install` to bring it up.
- `uv sync` installs Python deps **and** compiles the Rust extension via maturin. This is the
  normal dev setup step. A fresh clone without `uv sync` will run on the slower numpy fallback.
- `make build` (`uv build --out-dir dist`) builds the sdist and manylinux wheel into `dist/`.
- To force-rebuild the Rust extension without a full build, run `uv sync --reinstall-package fastumap`.

## Test

- `make test` runs pytest with coverage (`uv run pytest --cov=fastumap --cov-report=term-missing`).
- `make check` = `make lint` + `make typecheck` + `make test`. Must pass before every commit.
- Coverage floor is 90% (enforced by pytest-cov in `make test`). `grade.py` is excluded from
  coverage (it is the `make grade` CLI, not part of the library).
- CI: `moon run :ci` (lint + format-check + typecheck + test + version-guard). `moon run :release`
  on main additionally publishes to PyPI via OIDC trusted publishing if the version is new.
- Multi-Python tox sweep: `make tox` (Python 3.11, 3.12, 3.13).

## Style

- `make format` — `uv run ruff format src tests bench` (line length 100, target py311).
- `make lint` — `uv run ruff check src tests bench` (`select = ["E","F","W","I","B","UP","SIM","RUF"]`).
- `make typecheck` — `uv run pyright` (strict mode).
  - `reportMissingTypeStubs`, `reportUnknownMemberType`, `reportUnknownVariableType`,
    `reportUnknownArgumentType` are relaxed to accommodate numpy 2.x and scipy's missing stubs.
    Everything else in strict is enforced.
- Keep `src/` and `tests/` fully annotated. The `fastumap._accel` stub (`_accel.abi3.so`) is an
  extension; pyright sees the `.pyi` stubs if they exist.

## Gotchas

- **Version lives only in `pyproject.toml`** (static; maturin reads it at build time; `__version__`
  at runtime is read from distribution metadata — never copy it into another file). The pre-commit
  hook auto-bumps the patch version when `src/**/*.py` changes (`.githooks/pre-commit` runs
  `scripts/bump-version patch`); CI's `version-guard` script enforces the same rule. Use
  `make bump TYPE=patch` (or `minor`/`major`) for deliberate bumps; never hand-edit.
- **Rust extension must be compiled before tests are meaningful.** After any change under `rust/`,
  run `uv sync` (or `uv sync --reinstall-package fastumap`) to rebuild `fastumap._accel`. If you
  skip this, tests still pass on the numpy fallback path but do not exercise the native kernel.
  `fastumap.accelerator_active()` tells you which path is live.
- **`make check` does not rebuild the wheel.** Rust changes require a manual `uv sync` first.
  The `:test` task treats `rust/**/*.rs` as an input and triggers a rebuild of `fastumap._accel`
  via maturin when those files change.
- **No numba or llvmlite at import.** A test enforces this. Never add a dependency that pulls in
  numba (even transitively) into the runtime deps.
- **Approximate kNN (`fastumap[ann]`) changes reproducibility.** Output above 16,384 points is
  bit-identical only within the same kNN backend. The dev group includes `faiss-cpu` so tests
  exercise both paths; production installs may not.
- **macOS has no prebuilt wheel.** It builds from the sdist and requires a Rust toolchain. The
  Linux wheels are abi3 (one wheel per platform for Python 3.11+).

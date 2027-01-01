#AGENTS.md

## Workflow

- Create a dedicated git worktree before starting any work, and do all edits,
  builds, and commits there. Keep the primary checkout clean.
- If the agent harness provides worktree management tools, use them to create
  and remove worktrees instead of running `git worktree` directly. Fall back to
  `git worktree` only when the harness does not provide such tools.
- Fetch and check the latest `origin/main` before starting work or opening or
  updating a pull request so the branch is not based on a stale `main`.

## Project goal

This repository (`sventt`) is a header-only C++20 NTT library. It supports
Arm SVE, Arm ASIMD (Advanced SIMD / NEON), x86-64 AVX2/AVX-512, and scalar
backends.

## Architecture decisions

- Keep the outer NTT orchestration ISA-independent:
  - `NTT<kernel_type>`
  - `IterativeNTT`
  - `RecursiveNTT`
  - `Modulus`, `vector.hpp`, `utility.hpp`
  - scalar reference implementation and test reference
- Do not duplicate `IterativeNTT` or `RecursiveNTT` per ISA.
- Keep ISA-dependent code in separate classes per architecture:
  - modmul
  - radix-2/4/8 layers
  - generic and blocked-generic layers
  - transposition
  - ISA-specific primitive headers and auxiliary-data layouts
- Do not introduce a generic backend tag/traits abstraction for layers.
  Each ISA gets separate classes (for example `RadixTwoSVE...`,
  `RadixTwoAVX512...`, `RadixTwoASIMD...`).
- Preserve existing SVE class names and behavior. SVE and ASIMD can coexist in
  one AArch64 translation unit;
do not use exclusive `#elif` selection for
  them. AVX-512 headers are included when `__AVX512F__` is defined;
  `_mm512_mullox_epi64` selects `vpmullq` when AVX-512DQ is available and
  otherwise emits a `vpmuludq` sequence. ASIMD headers are included when
  `__ARM_NEON` is defined, independently of the SVE guard.
- ISA-independent small helpers may be shared when they are clearly identical.
  Do not force high-performance inner loops into a lowest-common-denominator
  abstraction.
- Do not force SVE-compatible shuffle or transposition patterns onto other
  architectures when their native patterns are faster. Choose the fastest
  pattern for each ISA while preserving the required semantics and tests.

## Build configuration and ISA detection

- Keep microarchitecture, tuning, and ISA feature selection in compiler flags
  (for example `CMAKE_CXX_FLAGS` and toolchain files). Do not add project
  cache options that mirror compiler flags such as target CPU or SVE vector
  length.
- CMake detects ISA backends only to select tests, benchmarks, and examples.
  Detect availability from compiler-predefined macros with compile checks on
  every configure; do not branch on `CMAKE_SYSTEM_PROCESSOR` or parse compiler
  flag strings. Use compile-only static-library checks
  (`CMAKE_TRY_COMPILE_TARGET_TYPE=STATIC_LIBRARY`) with `static_assert` and
  `try_compile(... NO_CACHE)` so no `main` is needed and flag changes are
  picked up on reconfiguration. Report the enabled backends at configure time.
- Keep header availability consistent with the same preprocessor conditions
  used by CMake. Gate SVE code on SVE support and a fixed vector length
  (`__ARM_FEATURE_SVE_BITS != 0`). Do not validate supported SVE vector lengths
  in the top-level header or in CMake; classes that only support specific
  vector lengths (currently 128, 256, or 512 bits) should reject other lengths
  where they are used. If SVE is enabled without a fixed vector length, CMake
  should warn and disable the SVE backend rather than breaking unrelated
  backends.
- In `#if` directives, undefined macros evaluate to 0. Use `defined()` for
  feature-test macros whose meaning is presence, and explicit `== 0` / `!= 0`
  comparisons for numeric macros. Keep conditions minimal and avoid redundant
  `defined()` checks on numeric macros unless needed for clarity or to avoid
  warnings.

## x86-64 AVX2 / AVX-512 scope

- Integer modmul only. Implement for each backend:
  - `PAdic64...` (including 64-bit odd modulus support like current SVE)
  - `FixedPoint64...` (old AVX-512 code: `bit_width(modulus) <= 63`)
  - `PAdicInterleave64...` (old AVX-512 code: `bit_width(modulus) <= 63`
    and `modulus % (1 << 32) == 1`)
- Defer floating-point / binary64 modmul variants.
- Implement counterparts of the SVE layers: radix-2, radix-4, radix-8,
  generic, and blocked-generic.
- Implement the core in-register transposition classes needed by generic and
  recursive NTTs first. Additional transposition variants can be ported later.
- Use the existing class naming style with the `AVX2` / `AVX512` suffix and
  directory names under `include/sventt/*/avx2/` and `.../avx512/`.
- AVX2 has four 64-bit lanes and lacks 64-bit multiply, unsigned compare, and
  mask registers. Use inline asm for `vpmuludq` to keep instruction selection
  stable across GCC versions. Keep shuffle operations as intrinsics where the
  compiler already emits the intended `vpunpck*lqdq` / `vperm2i128` / `vpermq`
  instructions; wrapping them in asm prevented load folding and slightly
  regressed some kernels on GCC 13.
- AVX-512 targets AVX-512F; `_mm512_mullox_epi64` selects `vpmullq` for the
  low 64-bit product when AVX-512DQ is available and otherwise emits a
  `vpmuludq` sequence.
  Use inline asm for `vpmuludq` and the port-balanced masked `vpshufd` /
  `vmovdqa32` helpers for high multiplication; keep `vpermt2q`-based zip/uzp
  permutations as intrinsics because GCC hoists their index constants outside
  loops.

## Arm ASIMD scope

- ASIMD is fixed to 128-bit vectors (`cntb = 16`, `cntd = 2`). Use the
  `ASIMD` suffix and `include/sventt/*/asimd/` directories, without changing
  the SVE classes or outer NTT orchestration.
- Integer modmul only: `PAdic64ASIMD` (including 64-bit odd moduli),
  `FixedPoint64ASIMD` (`bit_width <= 63`), and `PAdicInterleave64ASIMD`
  (`bit_width <= 63`, `modulus % 2^32 == 1`).
- Do not use Apple-specific `mul53` instructions (`vmulq_u53` / `vmulhq_u53`).
  Implement 64-by-64-bit low/high products from 32-bit `vmull_u32` terms.
- Use `vld2q_u64` / `vld4q_u64` / `vst2q_u64` / `vst4q_u64` for structured
  deinterleave/interleave and lane duplication for broadcasts. Keep intrinsics
  where the generated code is good; use inline asm only when code generation
  or measured performance shows a clear effect.
- Provide radix-2/4/8, generic, and blocked-generic layers plus the core
  in-register transposition classes (`TransposeASIMDInRegister`,
  `TransposeParallelASIMDInRegister`).

## Testing

- CMake detects AVX2 / AVX-512 availability from the compiler flags and builds
  the corresponding tests. Use an AVX2-only target such as
  `-D CMAKE_CXX_FLAGS="-march=znver3"` to run AVX2 tests natively on the
  development machine.
- On AArch64, CMake detects `__ARM_NEON` and fixed SVE vector lengths from the
  compiler flags. ASIMD tests build whenever ASIMD is available; SVE tests
  build when the SVE vector length is fixed with `-msve-vector-bits`. A target
  without SVE (for example `-D CMAKE_CXX_FLAGS="-mcpu=cortex-a72"`) builds an
  ASIMD-only test suite, while an SVE target with `-msve-vector-bits` builds
  both backends. If SVE is enabled without a fixed vector length, CMake warns
  and disables the SVE backend.
- The `.devcontainer/native` container builds natively on x86-64 and AArch64
  hosts and includes `qemu-user` for testing other SVE vector lengths.
- The `.devcontainer/aarch64-cross` container provides
  `aarch64-linux-gnu-g++`, `qemu-aarch64`, and arm64 test libraries. Run
  cross-compiled test binaries inside the container with
  `qemu-aarch64 -L /usr/aarch64-linux-gnu` (for example `-cpu cortex-a72` for
  ASIMD-only, `-cpu max,sve128=on` for SVE+ASIMD). Set `OMP_NUM_THREADS=1`
  for deterministic functional runs and do not report QEMU timings as
  performance results.
- The `.devcontainer/amd64-cross` container provides `x86_64-linux-gnu-g++`,
  `qemu-x86_64`, and amd64 test libraries. Use `qemu-x86_64 -cpu max` for AVX2
  functional tests under emulation; QEMU does not support AVX-512. Use Intel
  SDE for AVX-512 functional tests on x86-64 hosts without AVX-512.
- Build AVX-512 test binaries with the Sapphire Rapids target
  (`-march=sapphirerapids` / `-mtune=sapphirerapids`).
- On hosts without AVX-512, run functional tests through Intel SDE using the
  `intel-sde` skill:

  ```sh
  ~/.local/bin/sde -spr -- <test-binary> [arguments]
  ```

- SDE is for functional testing only. Never benchmark under SDE or report SDE
  timings as performance results.
- Tests should compare results against `NTTReference` / scalar modular
  arithmetic. Include tests for both 62-bit test moduli and any extended
  modulus range claimed by a backend.

## Reports and pull requests

Pull-request descriptions and agent reports should be self-contained and
detailed enough to reproduce the work. Include:

- A summary of the motivation, design, and API/template choices, including
  assumptions made without user clarification.
- The files or components changed and the scope of behavioral changes (what is
  opt-in, what defaults changed, and what stayed unchanged).
- Correctness evidence: exact build/configure commands, compiler/container and
  host details, exact test commands, test counts and pass/fail results, and
  coverage of boundary moduli and edge cases. State explicitly what could not
  be run.
- Performance evidence: measured baseline-versus-change tables with concrete
  numbers and units, transform sizes, moduli, configurations, compiler flags,
  CPU/microarchitecture and vector length, thread count and affinity,
  repetitions, aggregation statistic (for example median), and whether setup
  or preparation time is included. Distinguish measured hardware results from
  emulator-only functional checks; never report SDE or QEMU timings as
  performance results. Call out noise, hypervisor steal, and regressions.
- Negative, neutral, or mixed results and limitations honestly, including why
  an opt-in path is not enabled by default.
- For cross-ISA work, per-backend and per-machine results, which
  emulator/hardware was used for each, and any remaining gaps.
- For stacked or conflict-resolved work, what was combined and what was
  validated after integration rather than only on the standalone branch.
- Do not include cloud instance IDs or other environment-specific identifiers
  in tracked files, commits, or pull-request text; refer to hardware by CPU or
  platform name.

## Code and commit conventions

- C++20, LLVM-based `.clang-format`.
- Keep source code minimal and avoid adding unnecessary information or
  boilerplate; write only the minimum necessary code. Prefer modern C++20
  language and standard-library features (for example ranges algorithms,
  structured bindings, and `if constexpr`) where they shorten and clarify the
  code, within the constraints above and consistent with surrounding code.
- For tests and benchmarks, use the simplest deterministic randomness:
  `std::default_random_engine` with `std::uniform_int_distribution` and
  `std::ranges::generate` is sufficient; avoid `std::mt19937_64`, modulo
  reduction, or manual fill loops unless a specific requirement justifies it.
- Prefer fixed-width integer types (`std::uint64_t`, `std::int64_t`, etc.)
  over `long` / `int`, except where an API requires another type (for example
  OpenMP or SIMD intrinsic signatures). Use `UINT64_C(...)` / `INT64_C(...)`
  for 64-bit integer constants.
- In `printf`/`fprintf`-style formatting, use `<cinttypes>` macros (`PRIu64`,
  `PRId64`, etc.) for fixed-width integer types instead of casting arguments
  to `unsigned long long` or similar types.
- Prefer type-safe standard algorithms such as `std::ranges::copy` and
  `std::ranges::fill` over `std::memcpy`/`std::memset` when operating on typed
  containers or spans. Use `std::bit_cast` for same-size object-representation
  reinterpretation, and keep `<cstring>` operations only for raw byte buffers
  or explicitly benchmarked memory primitives.
- Do not use `static_cast` where an implicit conversion suffices.
- Do not repeatedly call `set1` on the same scalar within a function; keep the
  broadcast vector in a named variable and reuse it.
- Follow IEEE style in prose and comments: spell out small numbers
  (for example, write "four 64-bit lanes", not "4 64-bit lanes").
- Respect the style and naming conventions of surrounding code in all
  languages, including blank-line placement, indentation, and small syntactic
  details such as spacing around shell redirections (`>/path`, `>>/path`).
  Avoid reformatting unrelated code while editing.
- Prefer indexed address expressions such as `&ptr[base + stride * i]` over
  pointer arithmetic such as `aux + offset`, unless an API or surrounding code
  requires otherwise.
- Basically do not mention file names that are not tracked in the repository
  tree in code, comments, commit messages, or pull-request text. Describe the
  motivation or context without naming local-only files.
- Separate semantic groups of statements with a blank line. For example,
  separate load, transpose/compute, and store blocks, or separate stages of
  a shuffle/transpose. Keep closely related statements together.
- Prefer concise, idiomatic code that relies on language defaults. For example,
  omit the redundant `return 0` at the end of `main`.
- Do not write comments that merely restate what a function, variable, or
  type name already makes clear. Keep comments for non-obvious intent,
  constraints, algorithms, rationale, or TODOs.
- Only use inline asm when code generation inspection or measured performance
  shows a clear benefit over intrinsics; otherwise keep the intrinsic version.
- Use standard `#pragma omp ...` directives instead of
  `[[omp::directive(...)]]` attributes. Clang ignores clauses after a comma in
  the attribute form, and the attribute form interacts poorly with
  clang-format.
- Add SPDX file tags to new files (`Apache-2.0`, copyright holder).
- Follow `CONTRIBUTING.md`; include `Signed-off-by` in commits.
- Keep changes and commits small and scoped to a single functional unit; do
  not mix unrelated fixes, features, or refactors. Use the project's
  `<component>: <summary>` commit subject style.

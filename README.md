# [`sve-ntt`](https://github.com/Terminus-IMRC/sve-ntt)

This repository provides a multi-threaded CPU implementation of the **number
theoretic transform (NTT)**.
This library is optimized for the following SIMD instruction sets:

- Intel Advanced Vector Extensions 2 (AVX2) and AVX-512
- Arm Advanced SIMD (ASIMD; also known as NEON)
- Arm Scalable Vector Extension (SVE) for 128-, 256-, and 512-bit vector lengths

The word "sve" in "sve-ntt" originally meant the Arm SVE instruction set, but
now it also stands for "術" (すべ, su-beh) and "全て" (すべて, su-beh-teh), which mean
"art" and "everything" in Japanese, respectively.

This library is designed to be flexible and efficient, implementing multiple NTT
algorithms (iterative, recursive, six-step, and blocked six-step).
The underlying operations (butterfly operation, inner NTT, etc.) and parameters
(unroll amount, cache block and padding size, etc.) can be customized via C++
template parameters, allowing for different configurations and optimizations.

For the optimizations applied in this implementation, refer to the paper *An
Improved Implementation of Multi-Threaded Number Theoretic Transform Using Arm
Scalable Vector Extension Instruction Set* by Yukimasa Sugizaki and Daisuke
Takahashi, published in the proceedings of International Symposium on Parallel
and Distributed Computing (ISPDC 2025; DOI:
[10.1109/ISPDC67428.2025.00020](https://doi.org/10.1109/ISPDC67428.2025.00020)).


## Building and installing

The library itself is header-only, so you do not need to build it unless you
want to run the tests or benchmarks.


### Environment setup

The source code is written in C++20 and built using CMake.
The library uses [Boost C++ libraries](https://www.boost.org/) and
[OpenMP](https://www.openmp.org/).
For tests and benchmarks, it also uses [Google
Test](https://github.com/google/googletest) and
[Benchmark](https://github.com/google/benchmark).

On Ubuntu, you can install the required packages with the following commands:

```console
$ sudo apt update
$ sudo apt install build-essential cmake libboost-dev libgtest-dev libbenchmark-dev
```

Or, you can use the provided [Development Containers](https://containers.dev/);
use [`aarch64-native`](.devcontainer/aarch64-native) for the native build on ARM
processors, or [`aarch64-cross`](.devcontainer/aarch64-cross) for
cross-compilation.


### Running tests

You can configure the build depending on the target instruction set.


#### Intel AVX2 and AVX-512 instruction sets

Specify `SVENTT_TARGET_CPU` for the target microarchitecture, which is used as
the `-march` and `-mtune` options for the compiler.
For example, when building towards the AMD Zen 4 microarchitecture:

```console
$ cmake -S . -B build/ \
    -D CMAKE_BUILD_TYPE=Release \
    -D SVENTT_TARGET_CPU=znver4
$ cmake --build build/
$ ctest --test-dir build/ --output-on-failure
```

See ["x86 Options" section of the GCC
manual](https://gcc.gnu.org/onlinedocs/gcc/x86-Options.html) for the possible
values of `SVENTT_TARGET_CPU`.


#### Arm ASIMD (NEON) instruction set

As in the case of x86-64, specify `SVENTT_TARGET_CPU` for the target
microarchitecture.
See ["AArch64 Options" section of the GCC
manual](https://gcc.gnu.org/onlinedocs/gcc/AArch64-Options.html) for the list of
microarchitectures; e.g., specify `SVENTT_TARGET_CPU=cortex-a72` for the Arm Cortex-A72 processor.


#### Arm SVE instruction set

The SVE vector length must be fixed at compile time because some parameters,
such as the number of shuffle stages, depend on it.
This library currently supports 128-bit, 256-bit, and 512-bit SVE units, which
covers all the vector lengths implemented by currently available processors.

The target microarchitecture and vector length are configured through the CMake
cache variables `SVENTT_TARGET_CPU` and `SVENTT_SVE_VECTOR_BITS`.
The ASIMD backend is enabled automatically when the target supports ASIMD and
does not require `SVENTT_SVE_VECTOR_BITS`; for example, an ASIMD-only build can
use a target without SVE such as `cortex-a72`. SVE and ASIMD can be used
together on targets that support both.
The example combinations of these values are as follows:

| Microarchitecture (processor) | `SVENTT_TARGET_CPU` | `SVENTT_SVE_VECTOR_BITS` |
| -- | -- | -- |
| Arm Neoverse N2 (Alibaba Yitian 710, Microsoft Azure Cobalt 100) | `neoverse-n2` | `128` |
| Arm Neoverse N3 (Google Axion N4A) | `neoverse-n3` | `128` |
| Arm Neoverse V1 (AWS Graviton3/3E, SiPearl Rhea1) | `neoverse-v1` | `256` |
| Arm Neoverse V2 (AWS Graviton4, Google Axion C4A, NVIDIA Grace) | `neoverse-v2` | `128` |
| Arm Neoverse V3 (Arm AGI CPU, AWS Graviton5, Microsoft Azure Cobalt 200) | `neoverse-v3` | `128` |
| Fujitsu A64FX | `a64fx` | `512` |
| FUJITSU-MONAKA | `fujitsu-monaka` | `256` |
| HiSilicon HIP12 (Huawei Kunpeng 950) | `hip12` | `256` |
| NVIDIA Olympus (NVIDIA Vera CPU) | `olympus` | `128` |

(Note: Processors such as Apple M4, M5, and M6 implement Streaming SVE mode,
which this library does not currently support.)

For example, to build and run the tests and benchmarks for the Fujitsu A64FX
processor, run the following commands:

```console
$ cmake -S . -B build/ \
    -D CMAKE_BUILD_TYPE=Release \
    -D SVENTT_TARGET_CPU=a64fx \
    -D SVENTT_SVE_VECTOR_BITS=512
$ cmake --build build/
$ ctest --test-dir build/ --output-on-failure
```

When the host CPU cannot execute binaries built for the target configuration
(e.g., when SVE is unsupported, the SVE vector length differs from the target,
or the build is cross-compiled), set `CMAKE_CROSSCOMPILING_EMULATOR` to run
tests and benchmarks through an emulator.
For example, to run 128-bit SVE tests with QEMU:

```console
$ cmake -S . -B build/ \
    -D CMAKE_BUILD_TYPE=Release \
    -D SVENTT_TARGET_CPU=neoverse-v2 \
    -D SVENTT_SVE_VECTOR_BITS=128 \
    -D CMAKE_CROSSCOMPILING_EMULATOR='qemu-aarch64;-cpu;max,sve128=on'
$ cmake --build build/
$ ctest --test-dir build/ --output-on-failure
```


### Installation

After the configuration above, you can install the headers with:

```console
$ cmake -S . -B build/ -DBUILD_TESTING=OFF
$ cmake --install build/ --prefix /path/to/prefix
```


## License and contribution

For license and copyright notices, see the SPDX file tags in each file.
Unless otherwise noted, files in this project are licensed under the Apache
License, Version 2.0 (SPDX short-form identifier: Apache-2.0) and copyrighted by
the contributors.

Everyone is encouraged to contribute to this project.
See the [CONTRIBUTING.md](CONTRIBUTING.md) file for instructions.

# syntax=docker/dockerfile:1

ARG UBUNTU_RELEASE=noble


FROM ubuntu:${UBUNTU_RELEASE} AS benchmark-builder

RUN rm -f /etc/apt/apt.conf.d/docker-clean \
  ; echo 'Binary::apt::APT::Keep-Downloaded-Packages "true";' >/etc/apt/apt.conf.d/keep-cache

RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install --no-install-recommends --upgrade --yes \
      ca-certificates \
      cmake \
      curl \
      g++-aarch64-linux-gnu \
      make

ARG BENCHMARK_VERSION=1.10.0

RUN --mount=type=tmpfs,target=/tmp \
    cd /tmp \
 && curl -L "https://github.com/google/benchmark/archive/refs/tags/v${BENCHMARK_VERSION}.tar.gz" -o benchmark.tar.gz \
 && tar xzf benchmark.tar.gz \
 && cd "benchmark-${BENCHMARK_VERSION}/" \
 && cmake . \
      -D CMAKE_SYSTEM_NAME=Linux \
      -D CMAKE_SYSTEM_PROCESSOR=aarch64 \
      -D CMAKE_CXX_COMPILER=aarch64-linux-gnu-g++ \
      -D CMAKE_BUILD_TYPE=Release \
      -D CMAKE_INSTALL_PREFIX=/opt/benchmark \
      -D BENCHMARK_ENABLE_TESTING=OFF \
      -D BENCHMARK_INSTALL_DOCS=OFF \
 && cmake --build . --target install


FROM ubuntu:${UBUNTU_RELEASE}

RUN rm -f /etc/apt/apt.conf.d/docker-clean \
  ; echo 'Binary::apt::APT::Keep-Downloaded-Packages "true";' >/etc/apt/apt.conf.d/keep-cache

RUN set -eux \
 && . /etc/os-release \
 && release="$VERSION_CODENAME" \
 && host_arch="$(dpkg --print-architecture)" \
 && dpkg --add-architecture arm64 \
 && sed -i "/^Architectures:/d; s/^\(Components:.*\)/&\nArchitectures: $host_arch/" /etc/apt/sources.list.d/ubuntu.sources \
 && { \
      echo; \
      echo "Types: deb"; \
      echo "URIs: http://ports.ubuntu.com/ubuntu-ports/"; \
      echo "Suites: $release $release-updates $release-backports $release-security"; \
      echo "Components: main restricted universe multiverse"; \
      echo "Architectures: arm64"; \
      echo "Signed-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg"; \
    } >>/etc/apt/sources.list.d/ubuntu.sources

RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install --no-install-recommends --upgrade --yes \
      clang \
      clang-format \
      cmake \
      cmake-format \
      g++ \
      g++-aarch64-linux-gnu \
      git \
      less \
      libboost-dev:arm64 \
      libgtest-dev:arm64 \
      libnuma-dev:arm64 \
      make \
      ninja-build \
      qemu-user

COPY --from=benchmark-builder /opt/benchmark /opt/benchmark

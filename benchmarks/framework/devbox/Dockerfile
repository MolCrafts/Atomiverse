# Atomiverse GPU devbox image (Lavas llm devbox / agent sandbox).
#
# One image for every NVIDIA GPU the cluster hands out: the build targets
# sm_80;90;100;120 (A100, H100/H200, B200, RTX 5090) from one source tree.
# It carries the CUDA 13 toolchain, Nsight Systems/Compute CLIs for profiling,
# the CPU build dependencies, Rust (molpy's molcxx bridge), uv, an OpenSSH
# server (the Lavas agent starts sshd and writes its config) and rsync, which
# molq's SSH transport uses to sync the tree. QE and CP2K come from the wise
# compute image as external oracles.
#
# Lavas ImageBuild receives only this file's text: nothing is COPY'd from a
# build context. Build it with benchmarks/framework/devbox/atv_devbox.py image.
FROM harbor.will/wise/wise-compute-runtime@sha256:866554d15a6bbab69f777b3918c4ef2deb50f874c3e645d333275f6d3b9e2d36 AS wise
FROM harbor.will/docker.io/library/rust@sha256:c1e5f19e773b7878c3f7a805dd00a495e747acbdc76fb2337a4ebf0418896b33 AS rust
FROM harbor.will/harbor-ext/nvidia/cuda@sha256:7acf7076898328a70cba5fb55d29e683ddee9093c6fc6ba7973541b29e04cd93
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
RUN --mount=type=bind,from=wise,source=/opt/wise,target=/mnt/wise cp -a /mnt/wise /opt/wise
ENV DEBIAN_FRONTEND=noninteractive
RUN rm -f /etc/apt/sources.list.d/cuda*.list /etc/apt/sources.list.d/*.sources && \
    printf 'Types: deb\nURIs: http://tsinghua.k8s.will/ubuntu\nSuites: noble noble-updates noble-security noble-backports\nComponents: main restricted universe multiverse\nSigned-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg\n' > /etc/apt/sources.list.d/ubuntu.sources && \
    apt-get update && apt-get install -y --no-install-recommends \
      bzip2 ninja-build g++ gfortran git ca-certificates curl pkg-config ccache gdb \
      libopenblas-dev liblapack-dev libfftw3-dev libfftw3-mpi-dev libopenmpi-dev openmpi-bin \
      libxc-dev zlib1g-dev python3 python3-dev python3-venv python3-pip python3-numpy \
      openssh-server rsync time jq less htop procps \
    && mkdir -p /run/sshd && rm -rf /var/lib/apt/lists/*
# CMake 3.31.6 (xtensor-blas needs >= 3.29; noble ships 3.28) from the internal conda-forge mirror.
# The mirror serves linux-64 only (no noarch repodata), so the env is an explicit, pre-solved package list.
RUN C=http://tsinghua.k8s.will/conda/cloud/conda-forge/linux-64 && \
    curl -fsSL $C/micromamba-2.3.1-0.tar.bz2 | tar -xj -C /usr/local bin/micromamba && \
    printf '@EXPLICIT\nhttp://tsinghua.k8s.will/conda/cloud/conda-forge/linux-64/libgomp-15.1.0-h767d61c_3.conda#3cd1a7238a0dd3d0860fdefc496cc854\nhttp://tsinghua.k8s.will/conda/cloud/conda-forge/linux-64/_libgcc_mutex-0.1-conda_forge.tar.bz2#d7c89558ba9fa0495403155b64376d81\nhttp://tsinghua.k8s.will/conda/cloud/conda-forge/linux-64/ca-certificates-2025.1.31-hbcca054_0.conda#19f3a56f68d2fd06c516076bff482c52\nhttp://tsinghua.k8s.will/conda/cloud/conda-forge/linux-64/_openmp_mutex-4.5-2_gnu.tar.bz2#73aaf86a425cc6e73fcf236a5a46396d\nhttp://tsinghua.k8s.will/conda/cloud/conda-forge/linux-64/libgcc-15.1.0-h767d61c_3.conda#9e60c55e725c20d23125a5f0dd69af5d\nhttp://tsinghua.k8s.will/conda/cloud/conda-forge/linux-64/openssl-3.5.1-h7b32b05_0.conda#c87df2ab1448ba69169652ab9547082d\nhttp://tsinghua.k8s.will/conda/cloud/conda-forge/linux-64/c-ares-1.34.5-hb9d3cd8_0.conda#f7f0d6cc2dc986d42ac2689ec88192be\nhttp://tsinghua.k8s.will/conda/cloud/conda-forge/linux-64/rhash-1.4.6-hb9d3cd8_1.conda#c1c9b02933fdb2cfb791d936c20e887e\nhttp://tsinghua.k8s.will/conda/cloud/conda-forge/linux-64/ncurses-6.5-h2d0b736_3.conda#47e340acb35de30501a76c7c799c41d7\nhttp://tsinghua.k8s.will/conda/cloud/conda-forge/linux-64/libzlib-1.3.1-hb9d3cd8_2.conda#edb0dca6bc32e4f4789199455a1dbeb8\nhttp://tsinghua.k8s.will/conda/cloud/conda-forge/linux-64/libuv-1.51.0-hb9d3cd8_0.conda#1349c022c92c5efd3fd705a79a5804d8\nhttp://tsinghua.k8s.will/conda/cloud/conda-forge/linux-64/liblzma-5.8.1-hb9d3cd8_2.conda#1a580f7796c7bf6393fddb8bbbde58dc\nhttp://tsinghua.k8s.will/conda/cloud/conda-forge/linux-64/libstdcxx-15.1.0-h8f9b012_3.conda#6d11a5edae89fe413c0569f16d308f5a\nhttp://tsinghua.k8s.will/conda/cloud/conda-forge/linux-64/libgcc-ng-15.1.0-h69a702a_3.conda#e66f2b8ad787e7beb0f846e4bd7e8493\nhttp://tsinghua.k8s.will/conda/cloud/conda-forge/linux-64/libexpat-2.7.1-hecca717_0.conda#4211416ecba1866fab0c6470986c22d6\nhttp://tsinghua.k8s.will/conda/cloud/conda-forge/linux-64/libedit-3.1.20250104-pl5321h7949ede_0.conda#c277e0a4d549b03ac1e9d6cbbe3d017b\nhttp://tsinghua.k8s.will/conda/cloud/conda-forge/linux-64/libssh2-1.11.1-hcf80075_0.conda#eecce068c7e4eddeb169591baac20ac4\nhttp://tsinghua.k8s.will/conda/cloud/conda-forge/linux-64/libstdcxx-ng-15.1.0-h4852527_3.conda#57541755b5a51691955012b8e197c06c\nhttp://tsinghua.k8s.will/conda/cloud/conda-forge/linux-64/zstd-1.5.7-hb8e6e7a_2.conda#6432cb5d4ac0046c3ac0a8a0f95842f9\nhttp://tsinghua.k8s.will/conda/cloud/conda-forge/linux-64/libev-4.33-hd590300_2.conda#172bf1cd1ff8629f2b1179945ed45055\nhttp://tsinghua.k8s.will/conda/cloud/conda-forge/linux-64/keyutils-1.6.1-h166bdaf_0.tar.bz2#30186d27e2c9fa62b45fb1476b7200e3\nhttp://tsinghua.k8s.will/conda/cloud/conda-forge/linux-64/bzip2-1.0.8-h4bc722e_7.conda#62ee74e96c5ebb0af99386de58cf9553\nhttp://tsinghua.k8s.will/conda/cloud/conda-forge/linux-64/libnghttp2-1.64.0-h161d5f1_0.conda#19e57602824042dfd0446292ef90488b\nhttp://tsinghua.k8s.will/conda/cloud/conda-forge/linux-64/krb5-1.21.3-h659f571_0.conda#3f43953b7d3fb3aaa1d0d0723d91e368\nhttp://tsinghua.k8s.will/conda/cloud/conda-forge/linux-64/libcurl-8.14.1-h332b0f4_0.conda#45f6713cb00f124af300342512219182\nhttp://tsinghua.k8s.will/conda/cloud/conda-forge/linux-64/cmake-3.31.6-h74e3db0_0.conda#d6e0e094315ee3e99ca153663e7fa669\n' > /tmp/cmake-explicit.txt && \
    micromamba create -y -r /opt/mamba -p /opt/cmake --file /tmp/cmake-explicit.txt && \
    for b in cmake ctest cpack; do ln -sf /opt/cmake/bin/$b /usr/local/bin/$b; done && \
    rm -rf /opt/mamba/pkgs /tmp/cmake-explicit.txt && cmake --version
# Rust from the official image. Crates resolve through the network (proxy) or
# a vendored directory the user points CARGO_HOME at; nothing is baked in.
RUN --mount=type=bind,from=rust,source=/usr/local,target=/mnt/rust cp -a /mnt/rust/rustup /mnt/rust/cargo /usr/local/
ENV RUSTUP_HOME=/usr/local/rustup CARGO_HOME=/usr/local/cargo PATH=/usr/local/cargo/bin:$PATH
RUN rustc --version && cargo --version
# Nsight Systems and Nsight Compute CLIs from NVIDIA's CUDA repository (signed
# by cuda-keyring), reached through the cluster HTTP proxy for this step only.
# Versions are pinned to the CUDA 13.0/13.1 generation that the GPU nodes'
# R590 driver supports.
# They are required: a profiling image without them is not built.
RUN export https_proxy=http://172.169.24.13:18119 http_proxy=http://172.169.24.13:18119 && \
    curl -fsSL -o /tmp/cuda-keyring.deb https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb && \
    dpkg -i --force-confmiss /tmp/cuda-keyring.deb && rm /tmp/cuda-keyring.deb && \
    printf 'deb [signed-by=/usr/share/keyrings/cuda-archive-keyring.gpg] https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/ /\n' > /etc/apt/sources.list.d/cuda-ubuntu2404-x86_64.list && \
    printf 'Acquire::http::Proxy::developer.download.nvidia.com "http://172.169.24.13:18119";\nAcquire::https::Proxy::developer.download.nvidia.com "http://172.169.24.13:18119";\n' > /etc/apt/apt.conf.d/90nvidia-proxy && \
    apt-get update && apt-get install -y --no-install-recommends nsight-systems-2025.6.3 nsight-compute-2025.4.1 && \
    rm -f /etc/apt/apt.conf.d/90nvidia-proxy /etc/apt/sources.list.d/cuda*.list && rm -rf /var/lib/apt/lists/* && \
    NSYS="$(ls /usr/local/cuda/bin/nsys 2>/dev/null || ls -d /opt/nvidia/nsight-systems/*/bin/nsys 2>/dev/null | sort -V | tail -1)" && \
    NCU="$(ls /usr/local/cuda/bin/ncu 2>/dev/null || ls -d /opt/nvidia/nsight-compute/*/ncu 2>/dev/null | sort -V | tail -1)" && \
    ln -sf "$NSYS" /usr/local/bin/nsys && ln -sf "$NCU" /usr/local/bin/ncu && nsys --version && ncu --version
# uv from the internal PyPI mirror.
RUN pip3 install --break-system-packages --no-cache-dir --index-url http://pypi.will/simple/ --trusted-host pypi.will uv && uv --version

# The Python environment of python -m benchmarks and the binding tests: the
# dev, native and benchmark extras of the repo's pyproject.toml, mirrored here
# because the image context does not see the repo. Keep the two lists in step.
RUN uv venv --python /usr/bin/python3 /opt/atv-venv && \
    uv pip install --python /opt/atv-venv/bin/python --index-url http://pypi.will/simple/ \
      pytest pytest-cov numpy "nanobind>=2.4" "scikit-build-core>=1.0" "maturin>=1.0,<2.0" \
      "pydantic>=2.11" && \
    /opt/atv-venv/bin/python -c "import numpy, pydantic, nanobind" && \
    printf 'export PATH=/opt/atv-venv/bin:$PATH\n' > /etc/profile.d/atv-venv.sh
# The formatters and linters of .pre-commit-config.yaml, at the versions it pins
# (python3 .github/check.py versions compares the two lists). /usr/local/bin is on
# the PATH of every session. clang-tidy finds omp.h of GCC through this directory.
RUN uv venv --python /usr/bin/python3 /opt/lint && \
    uv pip install --python /opt/lint/bin/python --index-url http://pypi.will/simple/ \
      clang-format==23.1.8 clang-tidy==23.1.8 ruff==0.17.8 gersemi==0.30.0 \
      shellcheck-py==0.12.0.1 typos==1.53.0 pre-commit==4.7.0 && \
    for b in clang-format clang-tidy run-clang-tidy.py clang-tidy-diff.py ruff gersemi shellcheck typos pre-commit; do \
      ln -sf /opt/lint/bin/$b /usr/local/bin/$b; done && \
    clang-tidy --version && clang-format --version && typos --version && shellcheck --version
# sshd does not pass the image ENV to sessions; login shells (atv_devbox.py
# run uses bash -lc) read /etc/profile.d, so python is the benchmark env.
# Oracles on PATH by name only; the wise MPI stays out of the way of the system one.
RUN W=/opt/wise/envs/materials-cpu/bin && test -x $W/pw.x && ln -sf $W/pw.x /usr/local/bin/pw.x && \
    for b in cp2k.psmp cp2k.ssmp cp2k pp.x ph.x; do [ -e $W/$b ] && ln -sf $W/$b /usr/local/bin/$b || true; done
ENV ATV_CUDA_ARCHITECTURES="80;90;100;120" ATV_BENCH_PW_X=/usr/local/bin/pw.x \
    CCACHE_DIR=/root/.cache/ccache UV_INDEX_URL=http://pypi.will/simple/ \
    PIP_INDEX_URL=http://pypi.will/simple/ PIP_TRUSTED_HOST=pypi.will

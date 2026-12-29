# syntax=docker/dockerfile:1
# Images with Atomiverse in them, for CPU and, with CUDA_VERSION, for CPU and GPU in one image.
# docker.Makefile builds them and finds the GPUs of the machine. The image of the checks, without
# Atomiverse, is .ci/docker/ubuntu/Dockerfile.
#
#   official  the native package and the libraries it loads
#   dev       official's package, its source and the tools to build it again

ARG BASE_IMAGE=ubuntu:26.04

FROM ${BASE_IMAGE} AS dev-base
ENV DEBIAN_FRONTEND=noninteractive LANG=C.UTF-8 \
    UV_PYTHON_INSTALL_DIR=/opt/python RUSTUP_HOME=/opt/rustup CARGO_HOME=/opt/cargo \
    PATH=/opt/atomiverse-env/bin:/opt/cargo/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
ARG CUDA_VERSION=
ARG PYTHON_VERSION
ARG RUST_VERSION
COPY .ci/docker/common /opt/common
RUN bash /opt/common/install_base.sh
RUN bash /opt/common/install_cuda.sh
RUN bash /opt/common/install_python.sh
RUN bash /opt/common/install_rust.sh

# The molpy that this Atomiverse is checked against; the wheel and the C++ bridge come from it.
FROM dev-base AS molpy
ARG MOLPY_COMMIT
RUN git init --quiet /opt/molpy \
    && git -C /opt/molpy fetch --quiet --depth 1 https://github.com/MolCrafts/molpy "${MOLPY_COMMIT:?}" \
    && git -C /opt/molpy checkout --quiet FETCH_HEAD

FROM dev-base AS dev
ARG MODULES="md minimize mc evaluate vib path potentials neighbor hf pw gpw am1 kspace class2"
ARG CPU_ARCH=x86-64-v3
# Empty: every GPU generation that cmake/AtvCudaArchitectures.cmake lists. No GPU is visible here.
ARG CUDA_ARCHITECTURES=
ENV ATV_MOLPY_PATH=/opt/molpy RUSTUP_TOOLCHAIN=${RUST_VERSION}
COPY --from=molpy /opt/molpy /opt/molpy
WORKDIR /opt/atomiverse
COPY . .
RUN uv venv --python "${PYTHON_VERSION}" /opt/atomiverse-env \
    && uv pip install --python /opt/atomiverse-env/bin/python pip -r python/pyproject.toml \
        --extra native --extra dev --no-sources-package molcrafts-molpy \
    && export PYTHONPATH=python/src ATV_CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES}" \
    && python -m atomiverse config ${MODULES} ${CUDA_VERSION:+cuda} --src . -D ATV_CPU_ARCH="${CPU_ARCH}" -D BLA_VENDOR=OpenBLAS \
    && python -m atomiverse compile \
    && python -m atomiverse install \
    && python -m atomiverse status

FROM ${BASE_IMAGE} AS official
ENV DEBIAN_FRONTEND=noninteractive LANG=C.UTF-8 PATH=/opt/atomiverse-env/bin:$PATH
ARG CUDA_VERSION=
COPY .ci/docker/common/install_cuda.sh /tmp/install_cuda.sh
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl libfftw3-double3 libgomp1 \
        libopenblas0-pthread zlib1g \
    && rm -rf /var/lib/apt/lists/* \
    && CUDA_PACKAGE=libraries bash /tmp/install_cuda.sh \
    && rm /tmp/install_cuda.sh
COPY --from=dev /opt/python /opt/python
COPY --from=dev /opt/atomiverse-env /opt/atomiverse-env
# A library that the extension needs and the image lacks must fail here, not at the user.
RUN python -c "from atomiverse._binding import require_cpp; require_cpp()"
WORKDIR /workspace
CMD ["python"]

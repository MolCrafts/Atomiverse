# The image that builds and checks Atomiverse, for CPU and, with CUDA_VERSION, for CUDA.
# .ci/docker/build.sh sets the arguments. The context is .ci/docker: the image holds tools, no source.
ARG UBUNTU_VERSION
FROM ubuntu:${UBUNTU_VERSION}
ENV DEBIAN_FRONTEND=noninteractive LANG=C.UTF-8

COPY ./common/install_base.sh install_base.sh
RUN bash ./install_base.sh && rm install_base.sh

ARG GCC_VERSION
COPY ./common/install_gcc.sh install_gcc.sh
RUN bash ./install_gcc.sh && rm install_gcc.sh

ARG CLANG_VERSION
COPY ./common/install_clang.sh install_clang.sh
RUN bash ./install_clang.sh && rm install_clang.sh

ARG CUDA_VERSION
COPY ./common/install_cuda.sh install_cuda.sh
RUN bash ./install_cuda.sh && rm install_cuda.sh
ENV PATH=/opt/cargo/bin:/usr/local/cuda/bin:$PATH

ARG PYTHON_VERSION
ENV UV_PYTHON_INSTALL_DIR=/opt/python UV_TOOL_DIR=/opt/uv-tools UV_TOOL_BIN_DIR=/usr/local/bin
COPY ./common/install_python.sh install_python.sh
RUN bash ./install_python.sh && rm install_python.sh

ARG RUST_VERSION
ENV RUSTUP_HOME=/opt/rustup CARGO_HOME=/opt/cargo
COPY ./common/install_rust.sh install_rust.sh
RUN bash ./install_rust.sh && rm install_rust.sh

COPY ./common/install_linter.sh install_linter.sh
RUN bash ./install_linter.sh && rm install_linter.sh

COPY ./common/install_user.sh install_user.sh
RUN bash ./install_user.sh && rm install_user.sh

ARG BUILD_ENVIRONMENT
ENV BUILD_ENVIRONMENT=${BUILD_ENVIRONMENT}
USER ci
WORKDIR /home/ci
CMD ["bash"]

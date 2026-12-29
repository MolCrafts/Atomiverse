# Build the images of ./Dockerfile. A machine with an NVIDIA GPU gets CPU and CUDA code, the
# latter for the GPUs it has; another machine gets CPU code.
#
#   make -f docker.Makefile                 # runtime-image: run calculations
#   make -f docker.Makefile devel-image     # with source and tools: change and build again
#
# An image for other machines names what they have:
#
#   make -f docker.Makefile CUDA_VERSION=13.5 CUDA_ARCHITECTURES='80;90;120'
#   make -f docker.Makefile CUDA_VERSION=   # CPU only
#
# MODULES and CPU_ARCH (see Dockerfile) go in EXTRA_DOCKER_BUILD_FLAGS as --build-arg.

DOCKER_IMAGE             ?= atomiverse
BASE_IMAGE               ?= ubuntu:26.04
EXTRA_DOCKER_BUILD_FLAGS ?=

# "12.0" of an RTX 5090 becomes 120; nothing without a GPU or its driver.
CUDA_ARCHITECTURES       ?= $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null \
                                | grep -xE '[0-9]+\.[0-9]' | tr -d . | sort -nu | paste -sd ';')
CUDA_VERSION             ?= $(if $(strip $(CUDA_ARCHITECTURES)),13.5)

# The versions that the repository pins.
ATOMIVERSE_VERSION       := $(shell sed -n 's/^__version__ = "\(.*\)"/\1/p' python/src/atomiverse/__init__.py)
MOLPY_COMMIT             := $(shell sed -n 's/^MOLPY_COMMIT = "\(.*\)"/\1/p' .github/ci.toml)
PYTHON_VERSION           := $(shell cat python/.python-version)
RUST_VERSION             := $(shell sed -n 's/^channel = "\(.*\)"/\1/p' rust-toolchain.toml)

# The tag names the GPUs: the image does not run on older ones.
GPUS                      = $(subst ;,-sm,$(strip $(CUDA_ARCHITECTURES)))
TAG                       = $(ATOMIVERSE_VERSION)$(if $(CUDA_VERSION),-cuda$(CUDA_VERSION)$(if $(GPUS),-sm$(GPUS)),-cpu)
ARGS                      = BASE_IMAGE CUDA_VERSION CUDA_ARCHITECTURES MOLPY_COMMIT PYTHON_VERSION RUST_VERSION
DOCKER_BUILD              = docker build $(EXTRA_DOCKER_BUILD_FLAGS) $(foreach name,$(ARGS),--build-arg '$(name)=$($(name))')

.PHONY: runtime-image devel-image
runtime-image:
	$(DOCKER_BUILD) --target official -t $(DOCKER_IMAGE):$(TAG)-runtime .

devel-image:
	$(DOCKER_BUILD) --target dev -t $(DOCKER_IMAGE):$(TAG)-devel .

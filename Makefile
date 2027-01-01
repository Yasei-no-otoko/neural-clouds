PYTHON ?= python3
TRAIN_PYTHON ?= $(PYTHON)
NVCC ?= nvcc
CUDA_ARCH ?= native

.PHONY: volumes bake train reference

# Bake two static sun directions. The browser builds the dawn and sunset shadow maps.
volumes: BAKE_FLAGS := --volumes-only
volumes bake: data/bin/cloud
	$(PYTHON) offline/bake.py $(BAKE_FLAGS)
	$(PYTHON) offline/slice.py

data/bin/cloud: offline/cloud.cu offline/reference.cuh offline/gpu_backend.h offline/volume_texture.cuh offline/selftest.cuh
	mkdir -p data/bin
	$(NVCC) -O3 --use_fast_math -std=c++17 -arch=$(CUDA_ARCH) $< -o $@

train:
	$(TRAIN_PYTHON) offline/train.py

reference: data/bin/cloud
	node offline/reference.mjs
HIPCC ?= hipcc
HIP_ARCH ?= gfx1151
.PHONY: hip
hip: data/bin/cloud-hip

data/bin/cloud-hip: offline/cloud.cu offline/reference.cuh offline/gpu_backend.h offline/volume_texture.cuh offline/selftest.cuh
	mkdir -p data/bin
	$(HIPCC) -x hip -O3 -ffast-math -std=c++17 --offload-arch=$(HIP_ARCH) $< -o $@

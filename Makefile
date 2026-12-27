PYTHON ?= python3
TRAIN_PYTHON ?= $(PYTHON)
.PHONY: bake train
bake: data/bin/cloud
	$(PYTHON) tools/bake.py
data/bin/cloud: tools/cloud.cu
	mkdir -p data/bin
	nvcc -O3 --use_fast_math -std=c++17 -arch=native $< -o $@
train:
	$(TRAIN_PYTHON) tools/train.py

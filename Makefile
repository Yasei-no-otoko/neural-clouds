PYTHON ?= python3
TRAIN_PYTHON ?= $(PYTHON)
.PHONY: bake train
bake: data/bin/cloud
	test -L site/volumes || ln -s ../data/volumes site/volumes
	$(PYTHON) tools/bake.py
	$(PYTHON) tools/slice.py
	pigz -n -9 -kf data/volumes/slice.bin
data/bin/cloud: tools/cloud.cu tools/reference.cuh
	mkdir -p data/bin
	nvcc -O3 --use_fast_math -std=c++17 -arch=native $< -o $@
train:
	$(TRAIN_PYTHON) tools/train.py

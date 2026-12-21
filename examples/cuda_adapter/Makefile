NVCC ?= nvcc
ARCH ?= sm_89

all: build/reference_runner

build/reference_runner: reference_runner.cu
	mkdir -p build
	$(NVCC) -O3 -arch=$(ARCH) reference_runner.cu -o build/reference_runner

clean:
	rm -rf build

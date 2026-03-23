.PHONY: all clean run

CORES ?= $(shell nproc)

all:
	@mkdir -p build && cd build && cmake .. && make -j$(CORES)

run: all
	@./build/example_cfd

clean:
	@rm -rf build

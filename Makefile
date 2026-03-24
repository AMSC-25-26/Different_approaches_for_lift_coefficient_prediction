.PHONY: all build rebuild clean run run-serial run-mpi run-mpi4 run-mpi28

CORES ?= $(shell nproc)
NPROC ?= $(CORES)
BUILD_DIR ?= build

all: build

build:
	@mkdir -p $(BUILD_DIR) && cd $(BUILD_DIR) && cmake .. && $(MAKE) -j$(CORES)

rebuild:
	@rm -rf $(BUILD_DIR) && $(MAKE) build CORES=$(CORES)

run: run-serial

run-serial: build
	@./$(BUILD_DIR)/example_cfd

run-mpi: build
	@mpirun -np $(NPROC) ./$(BUILD_DIR)/example_cfd

run-mpi4: build
	@mpirun -np 4 ./$(BUILD_DIR)/example_cfd

run-mpi28: build
	@mpirun -np 28 ./$(BUILD_DIR)/example_cfd

clean:
	@rm -rf $(BUILD_DIR)

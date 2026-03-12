# ==============================================================
# Makefile – run directly on the lifex server
# ==============================================================
# Usage (from inside the server):
#   make run     – git pull + cmake + build + execute
#   make build   – git pull + cmake + build (no execute)
#   make clean   – remove build/
# ==============================================================

BUILD_DIR    := build
EXECUTABLE   := $(BUILD_DIR)/example_cfd
CMAKE_FLAGS  := -DMPIEXEC_PREFLAGS="--allow-run-as-root"
JOBS         := 4

.PHONY: run build pull configure compile execute clean help

## run: pull + configure + compile + execute
run: pull configure compile execute

## build: pull + configure + compile (no execute)
build: pull configure compile

## help: show targets
help:
	@echo "  make run     – pull + cmake + build + run"
	@echo "  make build   – pull + cmake + build"
	@echo "  make clean   – remove build/"

pull:
	@echo "──── git pull ────"
	git pull

configure:
	@mkdir -p $(BUILD_DIR)
	@echo "──── cmake ────"
	cd $(BUILD_DIR) && cmake .. $(CMAKE_FLAGS)

compile:
	@echo "──── make -j$(JOBS) ────"
	cd $(BUILD_DIR) && make -j$(JOBS)

execute:
	@echo "──── Running example_cfd ────"
	mpirun -np 1 --allow-run-as-root ./$(EXECUTABLE) 2>&1 | tee run.log
	@echo "──── Done ────"

clean:
	rm -rf $(BUILD_DIR) run.log

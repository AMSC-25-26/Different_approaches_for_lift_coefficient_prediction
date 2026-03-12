# ==============================================================
# Makefile – automate build & run on remote lifex server via SSH
# ==============================================================
# Workflow:
#   1. Edit code locally, commit & push to GitHub
#   2. make deploy   – pull on server + configure + build + run
#   3. make fetch    – download output/ results to local machine
#
# Other targets:
#   make push        – git add + commit + push (from local)
#   make pull        – git pull on remote server
#   make configure   – run cmake on remote server
#   make build       – compile on remote server
#   make run         – execute example_cfd on remote server
#   make fetch       – download output/ results locally
#   make clean       – remove remote build directory
#   make ssh         – open interactive SSH session
# ==============================================================

# ── Remote server settings ──
SSH_HOST     := lifex
REMOTE_DIR   := ~/workspace/Ice_acceleration_model_on_airplane_wing
BUILD_DIR    := $(REMOTE_DIR)/build
EXECUTABLE   := $(BUILD_DIR)/example_cfd
CMAKE_FLAGS  := -DMPIEXEC_PREFLAGS="--allow-run-as-root"
JOBS         := 4

# ── Local settings ──
LOCAL_DIR    := $(shell pwd)
OUTPUT_DIR   := output

# ==============================================================
# Targets
# ==============================================================

.PHONY: all deploy push pull configure build run fetch clean ssh log help

## deploy: pull on server + configure + build + run (main workflow)
deploy: pull configure build run

## all: alias for deploy
all: deploy

## help: show available targets
help:
	@echo "Available targets:"
	@echo "  make deploy      – pull + cmake + build + run on server"
	@echo "  make push        – git add, commit, push (local)"
	@echo "  make pull        – git pull on remote server"
	@echo "  make configure   – run cmake on remote"
	@echo "  make build       – compile on remote (make -j$(JOBS))"
	@echo "  make run         – execute example_cfd on remote"
	@echo "  make fetch       – download output/ results locally"
	@echo "  make clean       – remove remote build/"
	@echo "  make ssh         – open interactive SSH session"
	@echo "  make log         – show last run output from remote"

## push: stage, commit and push from local machine
push:
	@echo "──── Pushing to GitHub ────"
	git add -A
	@read -p "Commit message: " msg; \
	git commit -m "$$msg"
	git push
	@echo "──── Push complete ────"

## pull: git pull on remote server
pull:
	@echo "──── Pulling on $(SSH_HOST) ────"
	ssh $(SSH_HOST) "\
		cd $(REMOTE_DIR) && \
		git pull"
	@echo "──── Pull complete ────"

## configure: run cmake on remote
configure:
	@echo "──── Configuring (cmake) on $(SSH_HOST) ────"
	ssh $(SSH_HOST) "\
		mkdir -p $(BUILD_DIR) && \
		cd $(BUILD_DIR) && \
		cmake .. $(CMAKE_FLAGS)"
	@echo "──── Configure complete ────"

## build: compile on remote
build:
	@echo "──── Building on $(SSH_HOST) (-j$(JOBS)) ────"
	ssh $(SSH_HOST) "\
		cd $(BUILD_DIR) && \
		make -j$(JOBS)"
	@echo "──── Build complete ────"

## run: execute the solver on remote
run:
	@echo "──── Running example_cfd on $(SSH_HOST) ────"
	ssh $(SSH_HOST) "\
		cd $(REMOTE_DIR) && \
		$(EXECUTABLE) 2>&1 | tee run.log"
	@echo "──── Run complete ────"

## fetch: download results from remote
fetch:
	@echo "──── Fetching output/ from $(SSH_HOST) ────"
	mkdir -p $(OUTPUT_DIR)
	rsync -avz $(SSH_HOST):$(REMOTE_DIR)/output/ $(OUTPUT_DIR)/
	@echo "──── Fetch complete ────"

## log: show the last run log from remote
log:
	@ssh $(SSH_HOST) "cat $(REMOTE_DIR)/run.log 2>/dev/null || echo 'No run.log found'"

## clean: remove remote build directory
clean:
	@echo "──── Cleaning remote build/ ────"
	ssh $(SSH_HOST) "rm -rf $(BUILD_DIR) $(REMOTE_DIR)/run.log"
	@echo "──── Clean complete ────"

## ssh: open interactive session
ssh:
	@ssh $(SSH_HOST)

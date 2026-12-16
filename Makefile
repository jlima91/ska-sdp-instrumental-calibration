# Run sphinx in the uv managed environment
DOCS_PYTHON_RUNNER ?= uv run --group docs python3

# Include core make support
-include .make/base.mk

-include .make/python-uv.mk

-include .make/oci.mk

MAKE_GIT_HOOKS_DIR := .githooks/

PROJECT_NAME = ska-sdp-instrumental-calibration

BASE_YQ_INSTALL_DIR := ~/.local/bin

# python-lint only runs "ruff check", so check the formatting as well
python-post-lint:
	uv run ruff format --check $(PYTHON_LINT_TARGET)

docs-pre-build: docs/src
ifeq ("$(DOCS_TARGET_ARGS)", "clean")
	@echo "Cleaning api files..."
	rm -rf docs/src/api
else
	@echo "Generating api files..."
	make -C docs/ create-doc
endif

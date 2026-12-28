FROM artefact.skao.int/ska-build-python-ubuntu24:1.1.2 AS builder

# Use the system python, which is at the same path in the runner. The uv
# managed pythons of the builder image do not exist there.
ENV UV_PYTHON=/usr/bin/python3
ENV UV_PYTHON_DOWNLOADS=never
ENV UV_LINK_MODE=copy
ENV UV_NO_CACHE=1

# Use /app so the virtual environment path matches the runner
WORKDIR /app

COPY pyproject.toml uv.lock README.md LICENSE ./

# Install dependencies first to cache the layer
RUN uv sync --frozen --no-dev --no-install-project

# Install the package itself (non-editable) into the virtual environment
COPY src ./src
RUN uv sync --frozen --no-dev --no-editable


FROM artefact.skao.int/ska-python-ubuntu24:1.1.2 AS runner

ENV VIRTUAL_ENV=/app/.venv
ENV PATH="$VIRTUAL_ENV/bin:$PATH"
ENV PYTHONUNBUFFERED=1
ENV TZ=Etc/UTC

WORKDIR /app

# Copy virtual environment (with the installed package) from the builder
COPY --chown=1000:1000 --from=builder ${VIRTUAL_ENV} ${VIRTUAL_ENV}

# Switch to the pre-existing UID 1000 non root user
RUN chown 1000:1000 /app
USER 1000

ENTRYPOINT ["ska-sdp-instrumental-calibration"]

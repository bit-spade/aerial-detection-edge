#!/usr/bin/env bash
# Runs the simulated edge benchmark under cgroup-constrained Docker (2 CPUs, 2GB RAM).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

IMAGE_NAME="${IMAGE_NAME:-aerial-edge:latest}"
DOCKERFILE="${PROJECT_ROOT}/docker/Dockerfile.inference"

# Build runtime image if missing
if ! docker image inspect "${IMAGE_NAME}" > /dev/null 2>&1; then
    echo "==> Building ${IMAGE_NAME}..."
    docker build -t "${IMAGE_NAME}" -f "${DOCKERFILE}" "${PROJECT_ROOT}"
fi

echo "==> Executing benchmark in container (limits: 2 CPUs, 2GB RAM)..."
docker run --rm \
    --cpus="2.0" \
    --memory="2g" \
    -v "${PROJECT_ROOT}/models:/app/models:ro" \
    -v "${PROJECT_ROOT}/configs:/app/configs:ro" \
    -v "${PROJECT_ROOT}/results:/app/results" \
    "${IMAGE_NAME}" \
    --config /app/configs/benchmark.yaml \
    --models-dir /app/models \
    --output-csv /app/results/benchmark.csv \
    --simulated-edge

echo "==> Results saved to ${PROJECT_ROOT}/results/benchmark.csv"

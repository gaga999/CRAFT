#!/usr/bin/env bash
set -euo pipefail

variant="${1:-}"
case "$variant" in
    baseline)
        overrides=(agent.guidance=reencoded agent.bc_weighting=none)
        ;;
    bc_only)
        overrides=(agent.guidance=none agent.bc_weighting=none)
        ;;
    latent)
        overrides=(agent.guidance=latent agent.bc_weighting=none)
        ;;
    latent_awr)
        overrides=(
            agent.guidance=none
            agent.bc_weighting=advantage
            agent.advantage_baseline=expectile
            agent.advantage_expectile=0.7
            agent.advantage_beta=3
            agent.advantage_max_weight=10
        )
        ;;
    *)
        echo "Usage: $0 {baseline|bc_only|latent|latent_awr} [--dry-run | --steps N]" >&2
        exit 2
        ;;
esac
shift

puzzle_size="${PUZZLE_SIZE:-3x3}"
case "$puzzle_size" in
    3x3|4x4) ;;
    *)
        echo "PUZZLE_SIZE must be 3x3 or 4x4" >&2
        exit 2
        ;;
esac

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
revision="$(git rev-parse --short=4 HEAD)"
export JAX_PLATFORMS=cuda

exec uv run --locked --extra cuda craft \
    --config "configs/experiment/puzzle_${puzzle_size}_noisy.yaml" \
    --name "puzzle-${puzzle_size}-noisy-v0-${variant}-${revision}" \
    "$@" "${overrides[@]}"

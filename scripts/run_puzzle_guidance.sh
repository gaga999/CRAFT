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

environment="${CRAFT_ENV:-puzzle-${PUZZLE_SIZE:-3x3}-noisy-v0}"
case "$environment" in
    puzzle-3x3-noisy-v0|puzzle-4x4-noisy-v0|puzzle-3x3-play-v0|puzzle-4x4-play-v0|cube-double-noisy-v0) ;;
    *)
        echo "Unsupported guidance experiment environment: $environment" >&2
        exit 2
        ;;
esac
config="${environment%-v0}"
config="${config//-/_}"

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
revision="$(git rev-parse --short=4 HEAD)"
export JAX_PLATFORMS=cuda

exec uv run --locked --extra cuda craft \
    --config "configs/experiment/${config}.yaml" \
    --name "${environment}-${variant}-${revision}" \
    "$@" "${overrides[@]}"

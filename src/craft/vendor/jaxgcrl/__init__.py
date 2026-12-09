"""JaxGCRL modules vendored at `UPSTREAM_COMMIT` (Apache-2.0, `LICENSE`).

The `jaxgcrl` distribution cannot be installed next to CRAFT (it pins
jax 0.4.25, numpy<2 and mujoco 3.2.7) and its package import needs `brax.v1`,
which brax 0.14 removed. These files keep the upstream layout and bytes except
the import lines in `PATCHES`; `tests/test_online.py` reverses the patches and
checks every file against `UPSTREAM_SHA256`. Do not edit them; CRAFT adapters
live in `craft.envs.jaxgcrl` and `craft.baselines.crl`. Upstream package
`__init__` files are not vendored (they import every agent and env).
"""

UPSTREAM_REPOSITORY = "https://github.com/MichalBortkiewicz/JaxGCRL"
UPSTREAM_COMMIT = "06e01a9f68edc738a72f34e35895184387ef1c66"

# Path under upstream `jaxgcrl/` -> SHA-256 of the upstream file.
UPSTREAM_SHA256 = {
    "envs/ant.py": "5438e2a5dc11906857d1b3e91c8d73c3e2fb278987cdf630f148b6a4522e3378",
    "envs/wrappers.py": "7063b6a5751e9917d18377990d2f2de4933760373cd35eda0966c64b9d7f666c",
    "envs/assets/ant.xml": "3e8b1d97d0e426fdd3cbcc11ce4ebfcb04d168d35bb9d51dd7b8164ace42fbba",
    "agents/crl/crl.py": "3751920146bbee5e6cef8fc4585d22889010175921d093e701ad2edb9772e97a",
    "agents/crl/losses.py": "d5b59daa7071d3939c89921609abde69aa27ecf70a492a271c96f2ca5fff5dbc",
    "agents/crl/networks.py": "ebc74695378d3d9c7fd1f1b60a5e2e3eacfae163e454f56bf8d55e186bbce4db",
    "utils/replay_buffer.py": "d3953395a48736c61c728657e2da1fca872a33138200c3794f4ad119b7e783ef",
    "utils/evaluator.py": "e7f86b643e4f0bab0f8d4cb72630ada0001bd2b6c544e998771d57b54a6f3e85",
}

# (upstream line, vendored line); import paths only, no algorithmic change.
PATCHES = {
    "agents/crl/crl.py": (
        (
            "from brax.v1 import envs as envs_v1\n",
            "from brax import envs as envs_v1  # CRAFT patch: brax 0.14 removed brax.v1; used only in type hints\n",
        ),
        (
            "from jaxgcrl.envs.wrappers import TrajectoryIdWrapper\n",
            "from craft.vendor.jaxgcrl.envs.wrappers import TrajectoryIdWrapper\n",
        ),
        (
            "from jaxgcrl.utils.evaluator import ActorEvaluator\n",
            "from craft.vendor.jaxgcrl.utils.evaluator import ActorEvaluator\n",
        ),
        (
            "from jaxgcrl.utils.replay_buffer import TrajectoryUniformSamplingQueue\n",
            "from craft.vendor.jaxgcrl.utils.replay_buffer import TrajectoryUniformSamplingQueue\n",
        ),
    ),
}

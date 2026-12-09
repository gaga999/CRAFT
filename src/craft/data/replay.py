"""Online replay: JaxGCRL's per-env FIFO storage with CRAFT chunk sampling.

Storage follows JaxGCRL `TrajectoryUniformSamplingQueue`: rows are time and
columns are parallel envs; an insert appends `unroll_length` rows and, when
full, rolls the oldest rows out. A row holds (obs_t, a_t, traj_id_t) exactly
as JaxGCRL's `Transition` does (pre-step observation, executed action,
post-step trajectory id), so equal ids in one column form one episode.

Sampling gives the CRAFT batch contract (docs/interfaces.md) with goals in
the JaxGCRL goal space `obs[goal_indices]`:

- anchors: rows t whose action chunk a_t..a_{t+H-1} lies in one trajectory
  and that have a later stored state of it, uniform over the split's columns;
- value goals: offset k in [1, R] with P(k) proportional to discount**k, i.e.
  JaxGCRL `flatten_batch`'s same-trajectory discounted future, drawn in
  closed form over the whole stored trajectory instead of a sampled window;
- actor goals: k uniform in [1, R] (CRAFT offline);

where R is the number of later stored states in the anchor's trajectory.
The last `validation_envs` columns are a held-out split.
"""

import jax
import jax.numpy as jnp
from flax import struct


@struct.dataclass
class ReplayState:
    observations: jax.Array  # [T, E, O] float32
    actions: jax.Array  # [T, E, A] float32
    traj_id: jax.Array  # [T, E] float32 (TrajectoryIdWrapper counter)
    size: jax.Array  # () int32 filled rows (JaxGCRL insert_position)
    # Derived after each insert:
    segment_end: jax.Array  # [T, E] int32 last stored row of the row's trajectory
    train_cdf: jax.Array  # [T * E] int32 running count of training anchors
    validation_cdf: jax.Array  # [T * E] int32 running count of validation anchors


def truncated_geometric(key, limit, discount):
    """k in [1, limit] with P(k) proportional to discount**k (inverse CDF)."""
    u = jax.random.uniform(key, limit.shape)
    mass = 1 - discount ** limit.astype(jnp.float32)
    k = 1 + jnp.floor(jnp.log1p(-u * mass) / jnp.log(discount))
    return jnp.clip(k.astype(jnp.int32), 1, limit)


class ChunkReplay:
    def __init__(
        self,
        *,
        capacity,
        num_envs,
        validation_envs,
        chunk_length,
        discount,
        state_dim,
        goal_indices,
    ):
        if not 0 <= validation_envs < num_envs or capacity < 2 or chunk_length < 1:
            raise ValueError("Invalid replay geometry")
        if not 0 < discount < 1:
            raise ValueError("discount must be in (0, 1)")
        self.capacity, self.num_envs = capacity, num_envs
        self.validation_envs = validation_envs
        self.chunk_length, self.discount = chunk_length, discount
        self.state_dim = state_dim
        self.goal_indices = jnp.asarray(goal_indices, jnp.int32)
        # A chunk inside the trajectory and at least one later state.
        self._min_future = max(chunk_length - 1, 1)

    def init(self, observation_dim, action_dim):
        t, e = self.capacity, self.num_envs
        empty = jnp.zeros((t * e,), jnp.int32)
        return ReplayState(
            observations=jnp.zeros((t, e, observation_dim), jnp.float32),
            actions=jnp.zeros((t, e, action_dim), jnp.float32),
            traj_id=jnp.zeros((t, e), jnp.float32),
            size=jnp.zeros((), jnp.int32),
            segment_end=jnp.zeros((t, e), jnp.int32),
            train_cdf=empty,
            validation_cdf=empty,
        )

    # Insertion ----------------------------------------------------------------

    def insert(self, state, observations, actions, traj_id):
        """Append [U, E, ...] rows; JaxGCRL `insert_internal` roll semantics."""
        rows = observations.shape[0]
        if rows > self.capacity or observations.shape[1] != self.num_envs:
            raise ValueError("Insert must be [U<=capacity, num_envs, ...]")
        position = state.size
        roll = jnp.minimum(0, self.capacity - position - rows)

        def put(data, update):
            data = jax.lax.cond(
                roll < 0, lambda d: jnp.roll(d, roll, axis=0), lambda d: d, data
            )
            return jax.lax.dynamic_update_slice_in_dim(
                data, update.astype(data.dtype), position + roll, axis=0
            )

        state = state.replace(
            observations=put(state.observations, observations),
            actions=put(state.actions, actions),
            traj_id=put(state.traj_id, traj_id),
            size=position + roll + rows,
        )
        return self._derive(state)

    def _derive(self, state):
        t, e = self.capacity, self.num_envs
        rows = jnp.arange(t, dtype=jnp.int32)[:, None]
        changes = state.traj_id[1:] != state.traj_id[:-1]
        boundary = jnp.concatenate([changes, jnp.ones((1, e), bool)]) | (
            rows >= state.size - 1
        )
        # Last row of each trajectory: nearest boundary at or after the row.
        end = jax.lax.cummin(jnp.where(boundary, rows, t), axis=0, reverse=True)
        state = state.replace(segment_end=end)
        valid = self.anchor_mask(state)
        columns = jnp.arange(e)[None, :]
        held_out = columns >= e - self.validation_envs

        def cdf(mask):
            return jnp.cumsum(mask.reshape(-1).astype(jnp.int32))

        return state.replace(
            train_cdf=cdf(valid & ~held_out), validation_cdf=cdf(valid & held_out)
        )

    def anchor_mask(self, state, min_future=None):
        """Rows with a chunk inside their trajectory and enough later states."""
        rows = jnp.arange(self.capacity, dtype=jnp.int32)[:, None]
        need = self._min_future if min_future is None else min_future
        return (rows < state.size) & (state.segment_end - rows >= need)

    # Sampling -------------------------------------------------------------------

    @staticmethod
    def counts(state):
        """(training anchors, validation anchors); sampling needs a positive count."""
        return state.train_cdf[-1], state.validation_cdf[-1]

    def _anchors(self, cdf, key, batch_size):
        u = jax.random.randint(key, (batch_size,), 0, jnp.maximum(cdf[-1], 1))
        flat = jnp.searchsorted(cdf, u, side="right").astype(jnp.int32)
        return flat // self.num_envs, flat % self.num_envs

    def _gather(self, state, t, e, goal_rows):
        offsets = jnp.arange(self.chunk_length, dtype=jnp.int32)
        goals = {
            name: state.observations[rows, e][:, self.goal_indices]
            for name, rows in goal_rows.items()
        }
        return {
            "observations": state.observations[t, e, : self.state_dim],
            "action_chunks": state.actions[t[:, None] + offsets, e[:, None]],
            **goals,
        }

    def sample(self, state, key, batch_size, split="train"):
        """CRAFT training batch from `split` ("train" or "validation")."""
        if split not in ("train", "validation"):
            raise ValueError(f"Unknown replay split: {split}")
        cdf = state.train_cdf if split == "train" else state.validation_cdf
        anchor_key, value_key, actor_key = jax.random.split(key, 3)
        t, e = self._anchors(cdf, anchor_key, batch_size)
        remaining = state.segment_end[t, e] - t
        value = truncated_geometric(value_key, remaining, self.discount)
        actor = jax.random.randint(actor_key, (batch_size,), 1, remaining + 1)
        return self._gather(
            state, t, e, {"value_goals": t + value, "actor_goals": t + actor}
        )

    def sample_at_offset(self, state, key, batch_size, offset, split="validation"):
        """Chunks whose value goal is the state exactly `offset` rows later.

        Returns (batch, count); the batch is meaningless when count == 0.
        Used for horizon-resolved critic diagnostics only.
        """
        if type(offset) is not int or offset < 1:
            raise ValueError("offset must be a positive integer")
        columns = jnp.arange(self.num_envs)[None, :]
        held_out = columns >= self.num_envs - self.validation_envs
        split_mask = held_out if split == "validation" else ~held_out
        mask = self.anchor_mask(state, max(self._min_future, offset)) & split_mask
        cdf = jnp.cumsum(mask.reshape(-1).astype(jnp.int32))
        t, e = self._anchors(cdf, key, batch_size)
        return self._gather(state, t, e, {"value_goals": t + offset}), cdf[-1]

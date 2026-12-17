"""Small NNX MLP with explicit dimensions and eager initialization."""

from itertools import pairwise

from flax import nnx


class MLP(nnx.Module):
    """Linear layers with GELU; optional LayerNorm after each hidden activation.

    `output_kernel_init` overrides only the last layer's kernel initializer.
    `dtype` is the computation type (None: that of the inputs); parameters are float32.
    """

    def __init__(
        self,
        input_dim,
        hidden_dims,
        output_dim,
        *,
        layer_norm=False,
        output_kernel_init=None,
        dtype=None,
        rngs,
    ):
        dims = (input_dim, *hidden_dims, output_dim)
        if any(type(dim) is not int or dim <= 0 for dim in dims):
            raise ValueError("MLP dimensions must be positive integers")
        pairs = list(pairwise(dims))
        last = {} if output_kernel_init is None else {"kernel_init": output_kernel_init}
        self.layers = nnx.List(
            [nnx.Linear(a, b, dtype=dtype, rngs=rngs) for a, b in pairs[:-1]]
            + [nnx.Linear(*pairs[-1], **last, dtype=dtype, rngs=rngs)]
        )
        self.norms = nnx.List(
            [nnx.LayerNorm(d, dtype=dtype, rngs=rngs) for d in hidden_dims]
            if layer_norm
            else []
        )

    def __call__(self, inputs):
        for i, layer in enumerate(self.layers[:-1]):
            inputs = nnx.gelu(layer(inputs))
            if len(self.norms):
                inputs = self.norms[i](inputs)
        return self.layers[-1](inputs)

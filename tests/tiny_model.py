"""One tiny model for tests that train for real: p=17 keeps a CPU step in milliseconds."""

from cgeval.core.spec import ModelSpec

TINY_MODEL = ModelSpec(p=17, d_model=32, n_heads=4, d_mlp=64)

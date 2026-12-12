"""Draw one uniform rotation axis per matched placement; angles are in world coordinates."""
import numpy as np

DEGREES = [0, 1, 2]
NAMES = ['nominal', 'tilt1', 'tilt2']

def quaternions(seed, n):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 7429]))
    axes = rng.normal(size=(n, 3))
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    output = []
    for degrees in DEGREES:
        half = np.deg2rad(degrees) / 2
        output.append(np.column_stack([axes * np.sin(half), np.full(n, np.cos(half))]))
    return np.array(output)

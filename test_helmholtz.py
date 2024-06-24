import numpy as np
from helmholtz_pml import solve_helmholtz_2d_pml


def test_pml_absorbs_outgoing_wave_at_boundaries():
    xs, ys, u = solve_helmholtz_2d_pml(nx=65, ny=65, L=2.0, k0=10.0)
    center_amp = abs(u[32, 32])
    near_edge_amp = max(np.max(np.abs(u[2, :])), np.max(np.abs(u[-3, :])))
    assert center_amp > 0.1
    assert near_edge_amp < 0.08 * center_amp
    assert np.allclose(np.abs(u), np.abs(u.T), atol=1e-10)

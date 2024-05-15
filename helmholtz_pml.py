import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve


def solve_helmholtz_2d_pml(
    nx: int = 81,
    ny: int = 81,
    L: float = 2.0,
    k0: float = 12.0,
    pml_width: float = 0.35,
    sigma_max: float = 25.0,
):
    xs = np.linspace(0.0, L, nx)
    ys = np.linspace(0.0, L, ny)
    h = xs[1] - xs[0]

    def pml_sigma(coord):
        s = np.zeros_like(coord)
        left = coord < pml_width
        right = coord > (L - pml_width)
        s[left] = sigma_max * ((pml_width - coord[left]) / pml_width) ** 2
        s[right] = sigma_max * ((coord[right] - (L - pml_width)) / pml_width) ** 2
        return s

    sx = 1.0 + 1j * pml_sigma(xs) / k0
    sy = 1.0 + 1j * pml_sigma(ys) / k0

    # Assemble anisotropic stretched 2D operator: d/dx(sy/sx du/dx) + d/dy(sx/sy du/dy) + k0^2 sx sy u = f
    N = nx * ny
    rows, cols, vals = [], [], []
    rhs = np.zeros(N, dtype=np.complex128)

    def idx(i, j):
        return i * ny + j

    for i in range(nx):
        for j in range(ny):
            p = idx(i, j)
            if i == 0 or i == nx - 1 or j == 0 or j == ny - 1:
                rows.append(p); cols.append(p); vals.append(1.0 + 0j)
                continue
            ax_p = 0.5 * (sy[j] / sx[i] + sy[j] / sx[min(nx - 1, i + 1)]) / (h * h)
            ax_m = 0.5 * (sy[j] / sx[i] + sy[j] / sx[max(0, i - 1)]) / (h * h)
            ay_p = 0.5 * (sx[i] / sy[j] + sx[i] / sy[min(ny - 1, j + 1)]) / (h * h)
            ay_m = 0.5 * (sx[i] / sy[j] + sx[i] / sy[max(0, j - 1)]) / (h * h)
            diag = -(ax_p + ax_m + ay_p + ay_m) + (k0 ** 2) * sx[i] * sy[j]
            rows.extend([p, p, p, p, p])
            cols.extend([p, idx(i + 1, j), idx(i - 1, j), idx(i, j + 1), idx(i, j - 1)])
            vals.extend([diag, ax_p, ax_m, ay_p, ay_m])

    src_i, src_j = nx // 2, ny // 2
    rhs[idx(src_i, src_j)] = -1.0 / (h * h)
    A = sparse.coo_matrix((vals, (rows, cols)), shape=(N, N)).tocsc()
    u = spsolve(A, rhs).reshape((nx, ny))
    return xs, ys, u

import numpy as np
def Q2_2d_shapefun_sym_grad(psi, eta, C):
    N1p = 0.5 * psi * (psi - 1)
    N2p = (1 - psi) * (1 + psi)
    N3p = 0.5 * psi * (psi + 1)
    N1e = 0.5 * eta * (eta - 1)
    N2e = (1 - eta) * (1 + eta)
    N3e = 0.5 * eta * (eta + 1)
    Np1p = psi - 0.5
    Np2p = -2 * psi
    Np3p = psi + 0.5
    Np1e = eta - 0.5
    Np2e = -2 * eta
    Np3e = eta + 0.5
    N1_dp = Np1p * N1e
    N2_dp = Np3p * N1e
    N3_dp = Np3p * N3e
    N4_dp = Np1p * N3e
    N5_dp = Np2p * N1e
    N6_dp = Np3p * N2e
    N7_dp = Np2p * N3e
    N8_dp = Np1p * N2e
    N9_dp = Np2p * N2e
    N1_de = N1p * Np1e
    N2_de = N3p * Np1e
    N3_de = N3p * Np3e
    N4_de = N1p * Np3e
    N5_de = N2p * Np1e
    N6_de = N3p * Np2e
    N7_de = N2p * Np3e
    N8_de = N1p * Np2e
    N9_de = N2p * Np2e
    GN = np.array([
        [N1_dp, N2_dp, N3_dp, N4_dp, N5_dp, N6_dp, N7_dp, N8_dp, N9_dp],
        [N1_de, N2_de, N3_de, N4_de, N5_de, N6_de, N7_de, N8_de, N9_de]
    ])
    J = GN @ C
    detJ = np.linalg.det(J)
    BB = np.linalg.solve(J, GN)
    Bx, By = BB[0, :], BB[1, :]
    B = np.zeros((3, 18))
    for i in range(9):
        B[0, 2*i]   = Bx[i]
        B[1, 2*i+1] = By[i]
        B[2, 2*i]   = By[i]
        B[2, 2*i+1] = Bx[i]
    return B, detJ
import numpy as np
def Q1_2d_shapefun_sym_grad(psi, eta, C):
    GN = 0.25 * np.array([
        [eta - 1, 1 - eta, 1 + eta, -eta - 1],
        [psi - 1, -psi - 1, 1 + psi, 1 - psi]
    ])  # shape (2, 4)
    J = GN @ C
    detJ = np.linalg.det(J)
    BB = np.linalg.solve(J, GN)
    B = np.zeros((3, 8))
    for i in range(4):
        B[0, 2*i]     = BB[0, i]
        B[1, 2*i+1]   = BB[1, i]
        B[2, 2*i]     = BB[1, i]
        B[2, 2*i+1]   = BB[0, i]
    return B, detJ

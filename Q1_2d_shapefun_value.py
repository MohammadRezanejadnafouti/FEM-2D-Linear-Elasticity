import numpy as np

def Q1_2d_shapefun_value(psi, eta, dofs_per_node=1):
    N = np.zeros(4)
    N[0] = 0.25 * (1 - psi) * (1 - eta)
    N[1] = 0.25 * (1 + psi) * (1 - eta)
    N[2] = 0.25 * (1 + psi) * (1 + eta)
    N[3] = 0.25 * (1 - psi) * (1 + eta)
    return N

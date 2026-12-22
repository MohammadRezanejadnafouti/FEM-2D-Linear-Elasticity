
import numpy as np
# --- Q2 SHAPE FUNCTION VALUE --- #
def Q2_2d_shapefun_value(psi, eta, dofs_per_node=1):
    N1p = 0.5*psi*(psi-1)
    N2p = (1-psi)*(1+psi)
    N3p = 0.5*psi*(psi+1)
    N1e = 0.5*eta*(eta-1)
    N2e = (1-eta)*(1+eta)
    N3e = 0.5*eta*(eta+1)
    N = np.array([
        N1p*N1e, N3p*N1e, N3p*N3e, N1p*N3e,
        N2p*N1e, N3p*N2e, N2p*N3e, N1p*N2e, N2p*N2e
    ])
    return N

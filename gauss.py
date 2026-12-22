
import numpy as np
def gauss(num_gauss_points):
    if num_gauss_points == 1:
        gp = np.array([0.0])
        w = np.array([2.0])
    elif num_gauss_points == 2:
        gp = np.array([-0.5773502692, 0.5773502692])
        w = np.array([1.0, 1.0])
    elif num_gauss_points == 3:
        gp = np.array([-0.7745966692, 0.0, 0.7745966692])
        w = np.array([0.5555555556, 0.8888888889, 0.5555555556])
    else:
        raise ValueError("Quadrature rule not implemented for num_gauss_points > 3")
    return w, gp
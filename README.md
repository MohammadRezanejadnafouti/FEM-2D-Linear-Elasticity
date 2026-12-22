# FEM-2D-Linear-Elasticity
Python implementation of the finite element method (FEM) for 2D linear elasticity under plane stress conditions using Q1 and Q2 quadrilateral elements, including displacement, stress, and von Mises stress analysis, based on Fish and Belytschko (2007), Examples 9.2 and 9.3.
# 2D Linear Elasticity Using FEM

## Overview

This repository provides a modular Python implementation of
the finite element method (FEM) for two-dimensional linear
elasticity under plane stress conditions in a trapezoidal domain.

The implementation is based on Examples 9.2 and 9.3
from Fish and Belytschko (2007).

## Numerical Features

- Four-node bilinear quadrilateral elements (Q1)
- Nine-node biquadratic quadrilateral element formulation (Q2)
- Isoparametric finite element formulation
- Gaussian quadrature
- Plane stress constitutive matrix
- Global stiffness matrix and force vector assembly
- Dirichlet and Neumann boundary conditions
- Nodal displacement computation
- Undeformed and deformed mesh visualization
- Nodal stress calculation
- Stress components and von Mises stress contours

## Problem Configuration

- Domain length: 2 m
- Young's modulus: 30 MPa
- Poisson's ratio: 0.3
- Boundary condition: Fixed left edge
- Applied vertical traction: -20 N/m
- Body forces: Zero
- Deformation scaling factor: 9221

## Benchmark Examples

| Example | Number of elements | Analysis |
| --- | --- | --- |
| 9.2 | 1 | Single-element linear elasticity |
| 9.3 | 16 | Deformed and undeformed mesh |
| 9.3 | 64 | Stress distribution |

The default configuration uses one Q1 element.
The mesh density can be modified through the Nel parameter.

## Requirements

- Python
- NumPy
- Matplotlib

## How to Run

Keep all Python modules in the same directory.

```bash
pip install numpy matplotlib
python fem_2d_linear_elasticity.py
```

## Reference

Fish, J., & Belytschko, T. (2007).
*A First Course in Finite Elements*. John Wiley & Sons.
Chapter 9, Examples 9.2 and 9.3, Figures 9.11–9.14.

DOI: https://doi.org/10.1002/9780470510858

## Author

Mohammad Rezanejadnafouti  
Department of Civil Engineering  
Case Western Reserve University  
Email: mxr861@case.edu

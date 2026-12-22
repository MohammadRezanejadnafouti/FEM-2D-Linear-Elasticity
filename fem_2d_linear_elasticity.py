# -------------------------------------------------------------------- #
# Mohammad Rezanejadnafouti (mxr861@case.edu)                          #
# Dept. of Civil Engineering                                           #
# Case Western Reserve University                                      #
# -------------------------------------------------------------------- #

# -------------------------------------------------------------------- #
# FEM for 2D linear elasticity under plane stress conditions           #
# Q1 and Q2 quadrilateral elements with mixed boundary conditions     #
# Displacement, stress and von Mises stress analysis                  #
# See Fish and Belytschko (2007), Examples 9.2 and 9.3                 #
# -------------------------------------------------------------------- #

import numpy as np
import matplotlib.pyplot as plt

from generate_Q1_2d_mesh import generate_Q1_2d_mesh
from generate_Q2_2d_mesh import generate_Q2_2d_mesh
from gauss import gauss
from Q1_2d_shapefun_value import Q1_2d_shapefun_value
from Q1_2d_shapefun_sym_grad import Q1_2d_shapefun_sym_grad
from Q2_2d_shapefun_value import Q2_2d_shapefun_value
from Q2_2d_shapefun_sym_grad import Q2_2d_shapefun_sym_grad
from solve_system import solve_system

L   = 2.0                # Length [m]
Nel = 1                 # Number of elements (must be a perfect square: 4, 9, 16,...)
el  = 'Q1'               # 'Q1' or 'Q2'

dofs_per_node = 2        # DOFs per node
Ngp = 2                  # Gauss points

E  = 3e7                 # Young's modulus [Pa]
nu = 0.3                 # Poisson's ratio
b = np.array([0, 0])     # Body force vector

Ddx  = [0]               # x displacement
Ddy  = [0]               # y displacement
Did  = ['W']             # Dirichlet BC type (can be multiple)

Ntx  = [0, 0, 0]         # x traction for N/S/E
Nty  = [-20, 0, 0]       # y traction for N/S/E
Nid  = ['N', 'S', 'E']   # Neumann BC type

# [1] Mesh generation
if el == 'Q1':
    dofs_per_cell, node_position, elemental_node_idx, boundary_node_idx, boundary_element_idx = generate_Q1_2d_mesh(L, Nel)
    dofs_per_cell = dofs_per_cell * dofs_per_node
elif el == 'Q2':
    dofs_per_cell, node_position, elemental_node_idx, boundary_node_idx, boundary_element_idx = generate_Q2_2d_mesh(L, Nel)
    dofs_per_cell = dofs_per_cell * dofs_per_node
else:
    raise ValueError('Unknown element type')

Nnode = node_position.shape[0] #The total number of nodes in the mesh is calculated based on the number of rows in the node_position matrix

# Problem-specific mesh adjustment / These settings cause the nodes to move from their initial positions, but only for visualization or applying geometric modifications
node_position[:, 1] = 0.5 * node_position[:, 1] #This line reduces the y-coordinate values (vertical dimension) of all nodes to half of their original values. In other words, this modification compresses the mesh in the vertical direction
node_position[:, 1] = ((L / 4) + (L - node_position[:, 0]) / 4) * node_position[:, 1] + node_position[:, 0] / 4

# Quadrature rule
w, gp = gauss(Ngp)

# [2] Setup boundary conditions
Dbc       = np.zeros(Nnode * dofs_per_node) #It stores the displacements in two dimensions (x and y) for all nodes
Dbc_flags = np.zeros(Nnode * dofs_per_node)
for i, did in enumerate(Did):
    idx = boundary_node_idx[did]
    Dbc[2*idx]   = Ddx[i]      # x-disp. / The displacement in the x-direction is for the nodes that have Dirichlet boundary conditions
    Dbc[2*idx+1] = Ddy[i]      # y-disp. / Similarly, the displacement in the y-direction is set for the nodes.
    Dbc_flags[2*idx]   = 1
    Dbc_flags[2*idx+1] = 1

# Elasticity tensor (Voigt notation)
D = E / (1 - nu**2) * np.array([
    [1,   nu,  0],
    [nu,  1,   0],
    [0,   0,   (1 - nu) / 2]
])

# [3] Assemble system
K = np.zeros((Nnode*dofs_per_node, Nnode*dofs_per_node))
f = np.zeros(Nnode*dofs_per_node)

for cell in range(Nel):
    if el == 'Q1':
        nloc = 4
        cell_matrix = np.zeros((8, 8))
        cell_rhs    = np.zeros(8)
        C = node_position[elemental_node_idx[cell], :] #It takes the positions of the nodes of each element
    else:
        nloc = 9
        cell_matrix = np.zeros((18, 18))
        cell_rhs    = np.zeros(18)
        C = node_position[elemental_node_idx[cell], :]

    for q1 in range(Ngp):
        for q2 in range(Ngp):
            if el == 'Q1':
                N = Q1_2d_shapefun_value(gp[q1], gp[q2])
                B, detJ = Q1_2d_shapefun_sym_grad(gp[q1], gp[q2], C)
            else:
                N = Q2_2d_shapefun_value(gp[q1], gp[q2])
                B, detJ = Q2_2d_shapefun_sym_grad(gp[q1], gp[q2], C)
            JxW = detJ * w[q1] * w[q2]
            # Body force
            for node in range(nloc):
                cell_rhs[2 * node]     += JxW * N[node] * b[0]
                cell_rhs[2 * node + 1] += JxW * N[node] * b[1]
            # Stiffness
            for node_i in range(nloc):
                for node_j in range(nloc):
                    Bi = B[:, 2 * node_i : 2 * node_i + 2]
                    Bj = B[:, 2 * node_j : 2 * node_j + 2]
                    k_local = JxW * (Bi.T @ D @ Bj)
                    cell_matrix[2*node_i:2*node_i+2, 2*node_j:2*node_j+2] += k_local
    # Assembly into global system
    x_idx = 2 * elemental_node_idx[cell]
    y_idx = 2 * elemental_node_idx[cell] + 1
    aidx = np.empty(nloc * dofs_per_node, dtype=int)
    for ii in range(nloc):
        aidx[2 * ii]     = x_idx[ii]
        aidx[2 * ii + 1] = y_idx[ii]
    K[np.ix_(aidx, aidx)] += cell_matrix
    f[aidx] += cell_rhs

# [4] Neumann BC assembly
Nbc = np.zeros(Nnode * dofs_per_node)
for i, nid in enumerate(Nid):
    Nt_face = np.array([Ntx[i], Nty[i]])
    Nbc_node = boundary_node_idx[nid]
    belem_idx = boundary_element_idx[nid]
    for face in range(len(belem_idx)):
        current_element = belem_idx[face]
        current_elemental_node_idx = elemental_node_idx[current_element]
        C = node_position[current_elemental_node_idx, :]
        mask = np.isin(current_elemental_node_idx, Nbc_node)
        current_face_node_idx = current_elemental_node_idx[mask]
        C_face = node_position[current_face_node_idx, :]
        # 1D coordinate for integration
        if nid in ['N', 'S']:
            C_face_1d = C_face[:, 0]
        else:
            C_face_1d = C_face[:, 1]
        Nnodes = len(current_face_node_idx)
        face_rhs = np.zeros(Nnodes * dofs_per_node)
        for q in range(Ngp):
            if el == 'Q1':
                if nid == 'N': gpy = 1
                elif nid == 'S': gpy = -1
                elif nid == 'W': gpx = -1
                elif nid == 'E': gpx = 1
                if nid in ['N', 'S']:
                    N = Q1_2d_shapefun_value(gp[q], gpy)
                else:
                    N = Q1_2d_shapefun_value(gpx, gp[q])
                N_local = N[mask]
            else:
                if nid == 'N': gpy = 1
                elif nid == 'S': gpy = -1
                elif nid == 'W': gpx = -1
                elif nid == 'E': gpx = 1
                if nid in ['N', 'S']:
                    N = Q2_2d_shapefun_value(gp[q], gpy)
                else:
                    N = Q2_2d_shapefun_value(gpx, gp[q])
                N_local = N[mask]
            JxW = np.abs((C_face_1d[-1] - C_face_1d[0]) / 2) * w[q]
            for node in range(Nnodes):
                face_rhs[2*node]     += JxW * N_local[node] * Nt_face[0]
                face_rhs[2*node + 1] += JxW * N_local[node] * Nt_face[1]
        # Global DOF indices for face nodes
        x_idx = 2 * current_face_node_idx
        y_idx = 2 * current_face_node_idx + 1
        aidx = np.empty(Nnodes * dofs_per_node, dtype=int)
        for ii in range(Nnodes):
            aidx[2 * ii]     = x_idx[ii]
            aidx[2 * ii + 1] = y_idx[ii]
        Nbc[aidx] += face_rhs
f += Nbc

# [5] Solve
d = solve_system(K, f, Dbc, Dbc_flags)

# [6] Plot
scaling_factor = 9221
plt.figure(figsize=(6, 4))
for i in range(Nel):
    if el == 'Q1':
        nloc = 4
    else:
        nloc = 9
    idx = elemental_node_idx[i]
    node_x = node_position[idx, 0]
    node_y = node_position[idx, 1]
    node_dx = d[2 * idx]
    node_dy = d[2 * idx + 1]
    node_x_deformed = node_x + scaling_factor * node_dx
    node_y_deformed = node_y + scaling_factor * node_dy
    xx = np.concatenate((node_x, [node_x[0]])) #The coordinates of the nodes in the initial configuration
    yy = np.concatenate((node_y, [node_y[0]])) 
    xx_def = np.concatenate((node_x_deformed, [node_x_deformed[0]])) # The coordinates of the nodes in the deformed configuration
    yy_def = np.concatenate((node_y_deformed, [node_y_deformed[0]]))
    plt.plot(xx, yy, 'k-', linewidth=0.8)
    plt.plot(xx_def, yy_def, 'r-', linewidth=1.5)
plt.xlabel(r'$x$ [m]', fontsize=15)
plt.ylabel(r'$y$ [m]', fontsize=15)
plt.tight_layout()
plt.show()

# [7] Nodal Stress Calculation & Plot 


#Interpolate stress from Gauss points to nodes
stress_node = np.zeros((Nnode, 3))  # sigma_xx, sigma_yy, sigma_xy
node_contributions = np.zeros(Nnode)

for cell in range(Nel):
    if el == 'Q1':
        nloc = 4
        cell_nodes = elemental_node_idx[cell]
        C = node_position[cell_nodes, :]
        cell_dof_idx = np.zeros(nloc * dofs_per_node, dtype=int)
        for i in range(nloc):
            cell_dof_idx[2*i]     = 2 * cell_nodes[i]
            cell_dof_idx[2*i+1]   = 2 * cell_nodes[i] + 1
    else:
        nloc = 9
        cell_nodes = elemental_node_idx[cell]
        C = node_position[cell_nodes, :]
        cell_dof_idx = np.zeros(nloc * dofs_per_node, dtype=int)
        for i in range(nloc):
            cell_dof_idx[2*i]     = 2 * cell_nodes[i]
            cell_dof_idx[2*i+1]   = 2 * cell_nodes[i] + 1
    u_cell = d[cell_dof_idx] 
    for q1 in range(Ngp):
        for q2 in range(Ngp):
            if el == 'Q1':
                B, detJ = Q1_2d_shapefun_sym_grad(gp[q1], gp[q2], C)
                N = Q1_2d_shapefun_value(gp[q1], gp[q2])
            else:
                B, detJ = Q2_2d_shapefun_sym_grad(gp[q1], gp[q2], C)
                N = Q2_2d_shapefun_value(gp[q1], gp[q2])
            eps = B @ u_cell
            sigma = D @ eps  # [sigma_xx, sigma_yy, sigma_xy]
            # Interpolate stress to nodes with shape fn
            for a, global_a in enumerate(cell_nodes):
                stress_node[global_a] += N[a] * sigma
                node_contributions[global_a] += N[a]

# Normalize
for n in range(Nnode):
    if node_contributions[n] > 0:
        stress_node[n] /= node_contributions[n]

# Print nodal stresses
print("Nodal Stresses (sigma_xx, sigma_yy, sigma_xy):")
for i in range(Nnode):
    print(f"Node {i}: {stress_node[i]}")

# Von Mises stress
von_mises_stress = np.sqrt(stress_node[:, 0]**2 + stress_node[:, 1]**2 -
                           stress_node[:, 0] * stress_node[:, 1] + 3 * stress_node[:, 2]**2)

# Structured grid for contour plot 
n = int(np.sqrt(Nel))
try:
    X = node_position[:, 0].reshape(n+1, n+1)
    Y = node_position[:, 1].reshape(n+1, n+1)
    Sxx = stress_node[:, 0].reshape(n+1, n+1)
    Syy = stress_node[:, 1].reshape(n+1, n+1)
    Sxy = stress_node[:, 2].reshape(n+1, n+1)
    VM = von_mises_stress.reshape(n+1, n+1)
except Exception as e:
    print("Warning: Could not reshape stress array for contourf. Fallback to scattered plot.")
    X = node_position[:, 0]
    Y = node_position[:, 1]
    Sxx = stress_node[:, 0]
    Syy = stress_node[:, 1]
    Sxy = stress_node[:, 2]
    VM = von_mises_stress

# Plot nodal stresses and Von Mises
fig, axes = plt.subplots(1, 4, figsize=(20, 5))
titles = [r"$\sigma_{xx}$", r"$\sigma_{yy}$", r"$\sigma_{xy}$", r"Von Mises"]

for ax, data, title in zip(axes, [Sxx, Syy, Sxy, VM], titles):
    ax.set_title(f"Nodal Stress: {title}")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")

    # Plotting a graph
    if isinstance(data, np.ndarray) and data.ndim == 2:
        contour = ax.contourf(X, Y, data, levels=50, cmap='jet')
    else:
        contour = ax.tricontourf(X, Y, data, levels=50, cmap='jet')

    # Adding mesh lines
    for i in range(n + 1):
        ax.plot(X[i, :], Y[i, :], 'k-', lw=0.5) # Horizontal lines
        ax.plot(X[:, i], Y[:, i], 'k-', lw=0.5) # Vertical lines

    fig.colorbar(contour, ax=ax)

plt.tight_layout()
plt.show()
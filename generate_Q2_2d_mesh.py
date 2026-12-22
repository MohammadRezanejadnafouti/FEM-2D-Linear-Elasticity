import numpy as np
def generate_Q2_2d_mesh(L, Nel):
    n = int(np.sqrt(Nel))
    x_spacing = np.linspace(0, L, n*2+1)
    y_spacing = np.linspace(0, L, n*2+1)
    xx, yy = np.meshgrid(x_spacing, y_spacing)
    yy = np.flipud(yy)
    node_idx = np.arange(0, xx.size).reshape(xx.shape)
    elemental_node_idx = np.zeros((Nel, 9), dtype=int)
    kk = 0
    for j in range(n):
        for i in range(n):
            tmp_node_idx = node_idx[2*i:2*i+3, 2*j:2*j+3]
            idx = [tmp_node_idx[2,0], tmp_node_idx[2,2], tmp_node_idx[0,2], tmp_node_idx[0,0],
                   tmp_node_idx[2,1], tmp_node_idx[1,2], tmp_node_idx[0,1], tmp_node_idx[1,0], tmp_node_idx[1,1]]
            elemental_node_idx[kk,:] = idx
            kk += 1
    node_position = np.zeros((node_idx.size, 2))
    for i in range(node_position.shape[0]):
        node_position[i, 0] = xx.ravel()[i]
        node_position[i, 1] = yy.ravel()[i]
    tol = 1e-12
    boundary_node_idx = {
        'W': np.where(np.isclose(node_position[:,0], 0, atol=tol))[0],
        'E': np.where(np.isclose(node_position[:,0], L, atol=tol))[0],
        'S': np.where(np.isclose(node_position[:,1], 0, atol=tol))[0],
        'N': np.where(np.isclose(node_position[:,1], L, atol=tol))[0]
    }
    boundary_element_idx = {k: [] for k in ['W', 'E', 'S', 'N']}
    for i in range(Nel):
        elem_nodes = elemental_node_idx[i, :]
        for b in ['W','E','S','N']:
            if np.any(np.isin(elem_nodes, boundary_node_idx[b])):
                boundary_element_idx[b].append(i)
    for k in boundary_element_idx:
        boundary_element_idx[k] = np.unique(boundary_element_idx[k])
    dofs_per_cell = 9
    return dofs_per_cell, node_position, elemental_node_idx, boundary_node_idx, boundary_element_idx

import pygmsh
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import factorial


basis_order = 1

### POLYNOMIAL COEFFICIENTS
poly_coeff = np.zeros([basis_order+1, basis_order+1])

poly_coeff[:,0] = 1

for i in range(basis_order+1):

    for j in range(i):
        times_x = poly_coeff[i,0:-1] * basis_order

        poly_coeff[i,:] *= -j

        poly_coeff[i,1:] += times_x


    poly_coeff[i,:] /= (factorial(i))


triangle_elements = int((basis_order + 1) * (basis_order+2) / 2)


# GENERATE INDEXING
I = np.zeros(triangle_elements, dtype="i")
J = np.zeros(triangle_elements, dtype="i")
K = np.zeros(triangle_elements, dtype="i")


i = basis_order
k = 0
j = 0
for itr in range(triangle_elements):

    I[itr] = i
    J[itr] = basis_order - i - k
    K[itr] = k



    if i == 0:
        k += 1
        i = basis_order - k
    else:
        i -= 1




### INTEGRAL SOLVING


diffed = [[0,0] ,[1,1], [1,2], [1,3], [2,2], [2,3], [3,3]]
ITRS = range(len(I))

precomputed_integrals = np.zeros((len(diffed), triangle_elements, triangle_elements))
# very luca-esque bit here
for diff_itr in range(len(diffed)):
    d1, d2 = diffed[diff_itr]
    for i1,j1,k1,element1 in zip(I,J,K,ITRS): # i j k represent the order of each polynomial 
        for i2,j2,k2,element2 in zip(I,J,K,ITRS): # i j k represent the order of each polynomial 
            for L1_1 in range(i1 + 1):
                for L2_1 in range(j1 + 1):
                    for L3_1 in range(k1 + 1):
                        for L1_2 in range(i2 + 1):
                            for L2_2 in range(j2 + 1):
                                for L3_2 in range(k2 + 1):
                                    c = poly_coeff[i1,L1_1] * poly_coeff[j1,L2_1] * poly_coeff[k1,L3_1] * poly_coeff[i2,L1_2] * poly_coeff[j2,L2_2] * poly_coeff[k2,L3_2] * ((int(d1 == 1) * L1_1) + (int(d1 == 2) * L2_1) + (int(d1 == 3) * L3_1) + int(d1 == 0)) * ((int(d2 == 1) * L1_2) + (int(d2 == 2) * L2_2) + (int(d2 == 3) * L3_2) + int(d2 == 0))
                                    precomputed_integrals[diff_itr,element1,element2] += c * factorial(L1_1 + L1_2 - int(d1 == 1) - int(d2 == 1)) * factorial(L2_1 + L2_2 - int(d1 == 2) - int(d2 == 2)) * factorial(L3_1 + L3_2 - int(d1 == 3) - int(d2 == 3)) / factorial(L1_1 + L2_1 + L3_1 + L1_2 + L2_2 + L3_2 + int(d1 == 0) + int(d2 == 0))
                                    if element1 != element2 and d1 != d2:
                                        precomputed_integrals[diff_itr,element2,element1] += c * factorial(L1_1 + L1_2 - int(d1 == 1) - int(d2 == 1)) * factorial(L2_1 + L2_2 - int(d1 == 2) - int(d2 == 2)) * factorial(L3_1 + L3_2 - int(d1 == 3) - int(d2 == 3)) / factorial(L1_1 + L2_1 + L3_1 + L1_2 + L2_2 + L3_2)

precomputed_line_integrals = np.zeros((basis_order+1, basis_order+1))
for i in range(basis_order+1):
    for j in range(basis_order+1):

        b1_L1_order = i
        b1_L2_order = basis_order - i

        b2_L1_order = j
        b2_L2_order = basis_order - j

        for l1_1 in range(b1_L1_order + 1):
            for l2_1 in range(b1_L2_order + 1):
                for l1_2 in range(b2_L1_order + 1):
                    for l2_2 in range(b2_L2_order + 1):
                        precomputed_line_integrals[i,j] += poly_coeff[b1_L1_order, l1_1] * poly_coeff[b1_L2_order, l2_1] * poly_coeff[b2_L1_order, l1_2] * poly_coeff[b2_L2_order, l2_2] * factorial(l1_1 + l1_2) * factorial(l2_1 + l2_2) / factorial(l1_1 + l1_2 + l2_1 + l2_2 + 1)



#### MESHING
scatterer = ["Dielectric", "PEC"][0]
with pygmsh.occ.Geometry() as geom:
    R = 0.1
    a = 0.015
    tol = 1e-5
    c0 = 299792458
    f = 10e9
    k0 = 2 * np.pi * f / c0
    gamma = 1j * k0 + 1 / (2 * R)

    # resolution l_0= 0.03m
    geom.characteristic_length_min = 5
    geom.characteristic_length_max = 5

    
    disk1 = geom.add_disk([0, 0.0, 0.0], R)
    # disk2 = geom.add_disk([0, 0.0, 0.0], a)

    # if scatterer == "Dielectric":
    #     flat = geom.boolean_fragments(disk1, disk2)
    # else:
    #     flat = geom.boolean_difference(disk1, disk2)



    mesh = geom.generate_mesh()

    #----------------#
    # Identify outer ABC edges
    #----------------#

    outer_edges = []

    for block in mesh.cells:
        if block.type != "line":
            continue

        for edge in block.data:
            i, j = edge

            ri = np.linalg.norm(mesh.points[i, :2])
            rj = np.linalg.norm(mesh.points[j, :2])

            if abs(ri - R) < tol and abs(rj - R) < tol:
                outer_edges.append((i, j))



#### MESH REPROCESSING
interior_elements = {} # node : [up to 3 points], [I J K] type
edge_elements = {} # [min point, max node, n between] : node
node_elements = {} # point : node
element_keys = {}

element_id = 0

#### IMPORTANT NOTE: point numbers for I J K should always be I < J < K. This isn't real I'm just deciding a convention to use here.

for block in mesh.cells:
    if block.type == "triangle":
        for triangle in block.data:
            # print(i)
            # plt.plot([mesh.points[triangle[0],0], mesh.points[triangle[1],0]], [mesh.points[triangle[0],1], mesh.points[triangle[1],1]], color="black")
            # plt.plot([mesh.points[triangle[1],0], mesh.points[triangle[2],0]], [mesh.points[triangle[1],1], mesh.points[triangle[2],1]], color="black")
            # plt.plot([mesh.points[triangle[2],0], mesh.points[triangle[0],0]], [mesh.points[triangle[2],1], mesh.points[triangle[0],1]], color="black")

            
            t = np.sort(triangle).tolist()

            I_node = t[0]
            J_node = t[1]
            K_node = t[2]
            for i in range(triangle_elements):
                

                if I[i] != 0 and J[i] != 0 and K[i] != 0:
                    interior_elements[f"{t} {[I[i], J[i], K[i]]}"] = element_id
                    element_keys[element_id] = f"{t} {[I[i], J[i], K[i]]}"

                    element_id += 1

                elif (int(I[i] != 0) + int(J[i] != 0) + int(K[i] != 0)) == 1:

                    node = np.sort(triangle)[np.array([I[i], J[i], K[i]]) > 0][0]
                    
                    if node not in node_elements:

                        node_elements[node] = element_id
                        element_keys[element_id] = node

                        element_id += 1


                else:
                    
                    if(I[i] == 0):
                        sub_node = basis_order - K[i]
                        low_point = J_node
                        high_point = K_node

                    elif(J[i] == 0):
                        sub_node = basis_order - K[i]
                        low_point = I_node
                        high_point = K_node

                    elif(K[i] == 0):
                        sub_node = basis_order - J[i]
                        low_point = I_node
                        high_point = J_node

                    if f"{low_point}, {high_point}, {sub_node}" not in edge_elements:

                        edge_elements[f"{[low_point, high_point]}, {sub_node}"] = element_id
                        element_keys[element_id] = f"{[low_point, high_point]}, {sub_node}"
                        
                        element_id += 1
num_elements = element_id

#### REMOVE DIRICHLET NODES




#### MATRIX ASSEMBLY

interaction_matrix = np.zeros([num_elements, num_elements])

# wave equation params TODO finish this
alpha = 1
beta = 0

# for i in interior_elements.keys():
#     print(i)

# for i in edge_elements.keys():
#     print(i)

# for i in :
#     print(i)

for block in mesh.cells:
    if block.type == "triangle":
        for triangle in block.data:
            IJK = np.sort(triangle)
            for i1,j1,k1,itr1 in zip(I,J,K,range(triangle_elements)):
                
                node_list = IJK[(np.array([i1, j1, k1]) >0)]

                if len(node_list) == 1:
                    element1 = node_elements[int(node_list[0])]

                elif len(node_list) == 2:
                    element1 = edge_elements[f"{node_list.tolist()}, {basis_order - max([i1,j1,k1])}"]
                
                else:
                    element1 = interior_elements[f"{IJK.tolist()} {[i1,j1,k1]}"]

                for i2,j2,k2,itr2 in zip(I,J,K,range(triangle_elements)):
                    node_list = IJK[(np.array([i2, j2, k2]) >0)]

                    if len(node_list) == 1:
                        element2 = node_elements[int(node_list[0])]

                    elif len(node_list) == 2:
                        element2 = edge_elements[f"{node_list.tolist()}, {basis_order - max([i2,j2,k2])}"]
                    
                    else:
                        element2 = interior_elements[f"{IJK.tolist()} {[i2,j2,k2]}"]

                    

                    p1 = mesh.points[IJK[0]]
                    p2 = mesh.points[IJK[1]]
                    p3 = mesh.points[IJK[2]]
                
                    jacobian = ((p2[0] - p1[0]) * (p3[1] - p1[1]) - (p3[0] - p1[0]) * (p2[1] - p1[1]))


                    dN1dx = (p2[1] - p3[1]) / jacobian
                    dN2dx = (p3[1] - p1[1]) / jacobian
                    dN3dx = (p1[1] - p2[1]) / jacobian

                    dN1dy = (p3[0] - p2[0]) / jacobian
                    dN2dy = (p1[0] - p3[0]) / jacobian
                    dN3dy = (p2[0] - p1[0]) / jacobian


                    N1N1 = (dN1dx * dN1dx) + (dN1dy * dN1dy)
                    N1N2 = (dN1dx * dN2dx) + (dN1dy * dN2dy)
                    N1N3 = (dN1dx * dN3dx) + (dN1dy * dN3dy)

                    N2N2 = (dN2dx * dN2dx) + (dN2dy * dN2dy)
                    N2N3 = (dN2dx * dN3dx) + (dN2dy * dN3dy)

                    N3N3 = (dN3dx * dN3dx) + (dN3dy * dN3dy)

                    inner_product_coefficients = np.array([1, N1N1, N1N2, N1N3, N2N2, N2N3, N3N3]) 

                    integrals = precomputed_integrals[:,itr1,itr2] * inner_product_coefficients * np.abs(jacobian)


                    interaction_matrix[element1, element2] += np.sum(integrals[1:]) * alpha + beta * integrals[0] 
                    if(element2 !=element1):
                        interaction_matrix[element2, element1] += np.sum(integrals[1:]) * alpha + beta * integrals[0] 
                
            

np.set_printoptions(precision=3)
for i in interaction_matrix:
    print(i)
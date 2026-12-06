import pygmsh
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import factorial


class FEM:
    class __element:
        def __init__(self, points, IJK, subelement_index = 0, FEM_instance = None):
            self.FEM_instance = FEM_instance
            self.points = points
            self.coordinates = IJK

            self.used = self.coordinates != 0
            self.used_points = points[self.used]
            self.used_coordinates = IJK[self.used]

            self.position = self.coordinates @ FEM_instance.mesh.points[self.points] / FEM_instance.basis_order

            self.type = ["node", "edge", "interior"][np.size(self.used_points)-1]

        def __eq__(self, other):
            if(self.type != other.type):
                return False
            return ((self.used_coordinates == other.used_coordinates).all() and (self.used_points == other.used_points).all())

    def __init__(self, basis_order=1): 
        self.basis_order = basis_order
        self.triangle_elements = int((self.basis_order + 1) * (self.basis_order+2) / 2) 

        self.dirichlet_edges = [-1]

        self.set_parameters()

        self.__generate_basis_polynomial_coefficients()
        self.__generate_indexing()
        self.__precompute_integrals()

    def set_parameters(self): # use this to set wave equation parameters, TODO give these real values
        # wave eq: - alpha * del^2 E + beta * E = poisson forcing
        # neuman BCs: alpha * grad E + gamma * E = kappa on boundary (actually it's neumann when gamma is zero, robin otherwise)
        # dirichlet BC: E = E_D on boundary
        self.alpha = 1
        self.beta = 1
        self.gamma = 1
        self.kappa = 1

    def __generate_basis_polynomial_coefficients(self):
        self.poly_coeff = np.zeros([self.basis_order+1, self.basis_order+1])

        self.poly_coeff[:,0] = 1

        for i in range(self.basis_order+1):

            for j in range(i):
                times_x = self.poly_coeff[i,0:-1] * self.basis_order

                self.poly_coeff[i,:] *= -j

                self.poly_coeff[i,1:] += times_x


            self.poly_coeff[i,:] /= (factorial(i))
        
    def __generate_indexing(self):
        self.IJK = np.zeros([self.triangle_elements, 3], dtype="i")


        i = self.basis_order
        k = 0
        j = 0
        for itr in range(self.triangle_elements):

            self.IJK[itr,:] = [i, self.basis_order - i - k, k]


            if i == 0:
                k += 1
                i = self.basis_order - k
            else:
                i -= 1
        
    def __precompute_integrals(self):

        diffed = [[0,0] ,[1,1], [1,2], [1,3], [2,2], [2,3], [3,3]]

        self.precomputed_inner_product = np.zeros((len(diffed), self.triangle_elements, self.triangle_elements))
        # very luca-esque bit here
        for diff_itr in range(len(diffed)):
            d1, d2 = diffed[diff_itr]
            for element1 in range(self.triangle_elements): # i j k represent the order of each polynomial 
                i1 = self.IJK[element1, 0]
                j1 = self.IJK[element1, 1]
                k1 = self.IJK[element1, 2]
                for element2 in range(self.triangle_elements): # i j k represent the order of each polynomial 
                    i2 = self.IJK[element2, 0]
                    j2 = self.IJK[element2, 1]
                    k2 = self.IJK[element2, 2]
                    for L1_1 in range(i1 + 1):
                        for L2_1 in range(j1 + 1):
                            for L3_1 in range(k1 + 1):
                                for L1_2 in range(i2 + 1):
                                    for L2_2 in range(j2 + 1):
                                        for L3_2 in range(k2 + 1):
                                            c = self.poly_coeff[i1,L1_1] * self.poly_coeff[j1,L2_1] * self.poly_coeff[k1,L3_1] * self.poly_coeff[i2,L1_2] * self.poly_coeff[j2,L2_2] * self.poly_coeff[k2,L3_2] * ((int(d1 == 1) * L1_1) + (int(d1 == 2) * L2_1) + (int(d1 == 3) * L3_1) + int(d1 == 0)) * ((int(d2 == 1) * L1_2) + (int(d2 == 2) * L2_2) + (int(d2 == 3) * L3_2) + int(d2 == 0))
                                            self.precomputed_inner_product[diff_itr,element1,element2] += c * factorial(L1_1 + L1_2 - int(d1 == 1) - int(d2 == 1)) * factorial(L2_1 + L2_2 - int(d1 == 2) - int(d2 == 2)) * factorial(L3_1 + L3_2 - int(d1 == 3) - int(d2 == 3)) / factorial(L1_1 + L2_1 + L3_1 + L1_2 + L2_2 + L3_2 + int(d1 == 0) + int(d2 == 0))
                                            if element1 != element2 and d1 != d2:
                                                self.precomputed_inner_product[diff_itr,element2,element1] += c * factorial(L1_1 + L1_2 - int(d1 == 1) - int(d2 == 1)) * factorial(L2_1 + L2_2 - int(d1 == 2) - int(d2 == 2)) * factorial(L3_1 + L3_2 - int(d1 == 3) - int(d2 == 3)) / factorial(L1_1 + L2_1 + L3_1 + L1_2 + L2_2 + L3_2)

        self.precomputed_line_inner_product = np.zeros((self.basis_order+1, self.basis_order+1))
        for i in range(self.basis_order+1):
            for j in range(self.basis_order+1):

                b1_L1_order = i
                b1_L2_order = self.basis_order - i

                b2_L1_order = j
                b2_L2_order = self.basis_order - j

                for l1_1 in range(b1_L1_order + 1):
                    for l2_1 in range(b1_L2_order + 1):
                        for l1_2 in range(b2_L1_order + 1):
                            for l2_2 in range(b2_L2_order + 1):
                                self.precomputed_line_inner_product[i,j] += self.poly_coeff[b1_L1_order, l1_1] * self.poly_coeff[b1_L2_order, l2_1] * self.poly_coeff[b2_L1_order, l1_2] * self.poly_coeff[b2_L2_order, l2_2] * factorial(l1_1 + l1_2) * factorial(l2_1 + l2_2) / factorial(l1_1 + l1_2 + l2_1 + l2_2 + 1)
    
        self.precomputed_integrals = np.zeros(self.triangle_elements)
        for i in range(self.triangle_elements):
            total = 0
            for I in range(self.IJK[i,0]+1):
                for J in range(self.IJK[i,1]+1):
                    for K in range(self.IJK[i,2]+1):
                        self.precomputed_integrals[i] += self.poly_coeff[self.IJK[i,0], I] * self.poly_coeff[self.IJK[i,1], J] * self.poly_coeff[self.IJK[i,2], K] * factorial(I) * factorial(J) * factorial(K) / factorial(I + J + K + 2)

        self.precomputed_line_integrals = np.zeros(self.basis_order+1)
        for i in range(self.basis_order + 1):
            for I in range(i+1):
                for J in range(self.basis_order - i + 1):
                    self.precomputed_line_integrals[i] += self.poly_coeff[i, I] * self.poly_coeff[self.basis_order - i, J] * factorial(I) * factorial(J) / factorial(I + J + 1)

    def compute_mesh(self):
                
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



            self.mesh = geom.generate_mesh()

            #----------------#
            # Identify outer ABC edges
            #----------------#

            outer_edges = []

            for block in self.mesh.cells:
                if block.type != "line":
                    continue

                for edge in block.data:
                    i, j = edge

                    ri = np.linalg.norm(self.mesh.points[i, :2])
                    rj = np.linalg.norm(self.mesh.points[j, :2])

                    if abs(ri - R) < tol and abs(rj - R) < tol:
                        outer_edges.append((i, j))

        self.__order_elements()
        self.__find_dirichlet_elements()



        #### MESH REPROCESSING

    def __find_boundary_nodes(self):
        self.all_edge_nodes = []
        for block in self.mesh.cells:
            if(block.type == "vertex"):
                num_edges = len(block.data)
        edges = [[]]
        for block in self.mesh.cells:
            edge = 0
            if(block.type == "line"):
                for point in block.data:
                    
                    edges[edge].append(point[0])
                    self.all_edge_nodes.append(point[0])
                    if point[1] == edge:
                        edge += 1
                        edges.append([])

        self.edges = edges

    def __order_elements(self):
        self.elements = []

        triangle_num = 0

        for block in self.mesh.cells:
            if block.type == "triangle":
                self.sub_element_map = np.zeros((np.size(block.data[:,0]), self.triangle_elements)) # subelement map [triangle, sub_element] -> element number
                for t in block.data:
                    triangle = np.sort(t)
                    for sub_element in range(self.triangle_elements):
                        s = self.__element(triangle, self.IJK[sub_element,:], sub_element, FEM_instance=self)
                        if s.type != "interior" and s in self.elements:
                            idx = self.elements.index(s)
                            
                        else:
                            self.elements.append(s)
                            idx = len(self.elements) - 1

                            

                        self.sub_element_map[triangle_num, sub_element] = idx

                    triangle_num += 1
                            
        self.num_elements = len(self.elements)
    
    def __find_dirichlet_elements(self):
        self.dirichlet_elements = []
        self.neumann_elements = []
        self.element_map = np.zeros(self.num_elements) # element map [element number] -> entry in matrix
        self.dirichlet_map = np.zeros(self.num_elements) # dirichlet mam [element number] -> entry in dirichlet matrix & vector


        self.__find_boundary_nodes()
        interaction_idx = 0
        dirichlet_idx = 0
        for i in range(self.num_elements):
            is_edge = False
            for edge in range(len(self.edges)):
                if self.elements[i].type != "interior" and self.elements[i].used_points[0] in self.edges[edge] and (self.elements[i].type == "node" or self.elements[i].used_points[1] in self.edges[edge]):
                    if edge in self.dirichlet_edges:

                        self.dirichlet_elements.append(i)
                        self.element_map[i] = -1
                        self.dirichlet_map[i] = dirichlet_idx
                        dirichlet_idx += 1

                    else:
                        self.neumann_elements.append(i)
                        self.element_map[i] = interaction_idx
                        self.dirichlet_map[i] = -1
                        interaction_idx += 1

                    is_edge = True

            if not is_edge:
                self.element_map[i] = interaction_idx
                self.dirichlet_map[i] = -1
                interaction_idx += 1

        self.num_dirichlet_elements = len(self.dirichlet_elements)
        self.num_neumann_elements = len(self.neumann_elements)
        
    def assemble_matrix(self):
        itr = 0
        value_inner_product_matrix = np.zeros([self.num_elements - self.num_dirichlet_elements, self.num_elements - self.num_dirichlet_elements])
        grad_inner_product_matrix = np.zeros([self.num_elements - self.num_dirichlet_elements, self.num_elements - self.num_dirichlet_elements])
        neumann_inner_product_matrix = np.zeros([self.num_elements - self.num_dirichlet_elements, self.num_elements - self.num_dirichlet_elements])

        self.dirichlet_interaction_matrix = np.zeros([self.num_elements - self.num_dirichlet_elements, self.num_dirichlet_elements])
 
        self.poisson_forcing_interaction = np.zeros(self.num_elements - self.num_dirichlet_elements)
        self.neumann_forcing_interaction = np.zeros(self.num_elements - self.num_dirichlet_elements)

        for block in self.mesh.cells:
            if block.type == "triangle":
                for t in block.data:
                    triangle = np.sort(t)
                    points = self.mesh.points[triangle]

                    jacobian = np.cross(points[1,:] - points[0,:], points[2,:] - points[0,:])[2] # cross product returns a vector, probably useful for doing this in 3d but not here

                    dN1dx = (points[1][1] - points[2][1]) / jacobian
                    dN2dx = (points[2][1] - points[0][1]) / jacobian
                    dN3dx = (points[0][1] - points[1][1]) / jacobian

                    dN1dy = (points[2][0] - points[1][0]) / jacobian
                    dN2dy = (points[0][0] - points[2][0]) / jacobian
                    dN3dy = (points[1][0] - points[0][0]) / jacobian


                    N1N1 = (dN1dx * dN1dx) + (dN1dy * dN1dy)
                    N1N2 = (dN1dx * dN2dx) + (dN1dy * dN2dy)
                    N1N3 = (dN1dx * dN3dx) + (dN1dy * dN3dy)

                    N2N2 = (dN2dx * dN2dx) + (dN2dy * dN2dy)
                    N2N3 = (dN2dx * dN3dx) + (dN2dy * dN3dy)

                    N3N3 = (dN3dx * dN3dx) + (dN3dy * dN3dy)

                    on_edge = False
                    if np.size(np.intersect1d(triangle, self.all_edge_nodes)) == 2:
                        on_edge = True
                        edge_points=np.intersect1d(triangle, self.all_edge_nodes)
                        edge_len = np.linalg.norm(self.mesh.points[int(edge_points[0])] - self.mesh.points[int(edge_points[1])])


                    for sub_element1 in range(self.triangle_elements):

                        element1 = int(self.sub_element_map[itr, sub_element1])
                        entry1 = int(self.element_map[element1])

                        for sub_element2 in range(self.triangle_elements):
                            element2 = int(self.sub_element_map[itr, sub_element2])
                            entry2 = int(self.element_map[element2])

                            if entry2 != -1:
                                

                                inner_product_coefficients = np.array([1, N1N1, N1N2, N1N3, N2N2, N2N3, N3N3]) 

                                integrals = self.precomputed_inner_product[:,sub_element1,sub_element2] * inner_product_coefficients * np.abs(jacobian)

                            if entry1 != -1 and entry2 != -1:

                                value_inner_product_matrix[entry1, entry2] += integrals[0]

                                grad_inner_product_matrix[entry1, entry2] += np.sum(integrals[1:])

                                if on_edge and element1 in self.neumann_elements and element2 in self.neumann_elements: #TODO fix whatever is here
                                    mask = np.logical_or(self.IJK[sub_element1] != 0,  self.IJK[sub_element2] != 0)
                                    edge_nodes = triangle[mask]

                                    neumann_inner_product_matrix[entry1, entry2] += self.precomputed_line_inner_product[self.IJK[sub_element1, mask][0], self.IJK[sub_element2, mask][0]] * edge_len
                                    

                            elif entry1 != -1 and self.dirichlet_map[element2] != -1:
                                self.dirichlet_interaction_matrix[entry1, int(self.dirichlet_map[element2])] += np.sum(integrals[1:]) #interaction between dirichlet boundary elements and boundary interior elements

                        if element1 in self.neumann_elements and on_edge:
                            
                            self.neumann_forcing_interaction[entry1] += self.precomputed_line_integrals[max(self.elements[element1].coordinates)] * edge_len
                            
                        self.poisson_forcing_interaction[element1] += self.precomputed_integrals[sub_element1] * np.abs(jacobian)

                    itr += 1
        print(self.precomputed_line_inner_product)     
        print(neumann_inner_product_matrix)
        self.interaction_matrix = self.alpha * value_inner_product_matrix + self.beta * grad_inner_product_matrix + self.gamma * neumann_inner_product_matrix

    def get_boundary_conditions(self):
        # TODO figure out what these are meant to be
        poisson_forcing = np.zeros(self.num_elements - self.num_dirichlet_elements) # charge density at each point
        neumann_forcing = np.zeros(self.num_elements - self.num_dirichlet_elements)
        dirichlet_forcing = np.zeros(self.num_dirichlet_elements) # edges of boundary

        self.BC_vector = self.poisson_forcing_interaction * poisson_forcing_values + self.kappa * self.neumann_interaction * self.neumann_forcing_interaction - self.alpha * self.dirichlet_interaction_matrix @ dirichlet_forcing

                        
                    



np.set_printoptions(3)
fem = FEM(1)
fem.compute_mesh()
fem.assemble_matrix()
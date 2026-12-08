import pygmsh
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import factorial, jv, jvp, hankel2, h2vp
from matplotlib.patches import Circle
import time
from matplotlib.tri import Triangulation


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

        self.set_parameters()

        self.__generate_basis_polynomial_coefficients()
        self.__generate_indexing()
        self.__precompute_integrals()

    def set_parameters(self):

        self.scatterer = "PEC"  # "PEC", "Dielectric", or "None"

        self.c0 = 299792458
        self.f = 10e9
        self.k0 = 2 * np.pi * self.f / self.c0

        # Outer domain radius, cylinder radius, relative permittivity and mesh size (m).
        self.R = 0.1
        self.a = 0.015
        self.eps_r = 9
        self.h = 0.005

        self.alpha = 1
        self.beta = -self.k0**2

        # Homogeneous first-order absorbing boundary condition for the scattered field.
        self.kappa = 0
        self.gamma = 1j * self.k0 + 1 / (2 * self.R)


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
                                            # Include both mixed derivative terms, even for the same basis function.
                                            if d1 != d2:
                                                self.precomputed_inner_product[diff_itr,element2,element1] += c * factorial(L1_1 + L1_2 - int(d1 == 1) - int(d2 == 1)) * factorial(L2_1 + L2_2 - int(d1 == 2) - int(d2 == 2)) * factorial(L3_1 + L3_2 - int(d1 == 3) - int(d2 == 3)) / factorial(L1_1 + L2_1 + L3_1 + L1_2 + L2_2 + L3_2)

        # Reference-edge integrals of products of two basis functions.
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
    
        # Single basis function integrals, retained for general forcing terms.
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
        tol = 1e-5
        mesh_start = time.perf_counter()
        with pygmsh.occ.Geometry() as geom:

            # resolution l_0= 0.03m
            # h sets the actual mesh size, rather than the free-space wavelength.
            geom.characteristic_length_min = self.h
            geom.characteristic_length_max = self.h

            disk1 = geom.add_disk([0, 0, 0], self.R)

            if self.scatterer != "None":

                disk2 = geom.add_disk([0, 0, 0], self.a)

                # Keep both material regions for dielectric; remove the PEC interior.
                if self.scatterer == "Dielectric":
                    geom.boolean_fragments([disk1], [disk2])

                elif self.scatterer == "PEC":
                    geom.boolean_difference([disk1], [disk2])

            self.mesh = geom.generate_mesh()

        print("Gmsh generation time:",
        time.perf_counter() - mesh_start)
        #----------------#
        # Identify outer ABC edges
        #----------------#
        self.outer_edges = []
        self.inner_edges = []

        for block in self.mesh.cells:

            if block.type != "line":
                continue

            for edge in block.data:

                i, j = edge

                ri = np.linalg.norm(self.mesh.points[i, :2])
                rj = np.linalg.norm(self.mesh.points[j, :2])

                # Outer absorbing boundary
                if abs(ri - self.R) < tol and abs(rj - self.R) < tol:
                    self.outer_edges.append((i, j))

                # Inner cylinder boundary
                elif abs(ri - self.a) < tol and abs(rj - self.a) < tol:
                    self.inner_edges.append((i, j))

        #### MESH REPROCESSING

        start = time.perf_counter()
        self.__order_elements()
        print("DOF ordering time:", time.perf_counter() - start)

        start = time.perf_counter()
        self.__find_dirichlet_elements()
        print("Boundary identification time:", time.perf_counter() - start)


    def __order_elements(self):
        self.elements = []

        triangle_num = 0
        n_tri = sum(len(block.data) for block in self.mesh.cells if block.type == "triangle")
        self.sub_element_map = np.zeros((n_tri, self.triangle_elements), dtype=int) # subelement map [triangle, sub_element] -> element number

        used_edges = - np.ones([len(self.mesh.points),len(self.mesh.points), self.basis_order+1])
        used_nodes = - np.ones([len(self.mesh.points)])

        for block in self.mesh.cells:
            if block.type == "triangle":
                for t in block.data:
                    triangle = np.sort(t)
                    for sub_element in range(self.triangle_elements):
                        s = self.__element(triangle, self.IJK[sub_element,:], sub_element, FEM_instance=self)

                        if s.type == "edge" and (used_edges[s.used_points[0], s.used_points[1], s.used_coordinates[0]] != -1):
                            idx = used_edges[s.used_points[0], s.used_points[1], s.used_coordinates[0]]
                        elif s.type == "node" and (used_nodes[s.used_points[0]] != -1):
                            idx = used_nodes[s.used_points[0]]
                        else:
                            idx = len(self.elements)
                            if s.type == "edge":

                                used_edges[s.used_points[0], s.used_points[1], s.used_coordinates[0]] = idx
                            elif s.type == "node": 
                                used_nodes[s.used_points[0]] = idx

                            self.elements.append(s)

                        self.sub_element_map[triangle_num, sub_element] = int(idx)
                    triangle_num += 1
                            
        self.num_elements = len(self.elements)
    
    def __find_dirichlet_elements(self):

        self.dirichlet_elements = []
        self.neumann_elements = []

        self.element_map = np.full(self.num_elements, -1, dtype=int) # element map [element number] -> entry in matrix

        self.dirichlet_map = np.full(self.num_elements, -1, dtype=int) # dirichlet mam [element number] -> entry in dirichlet matrix & vector

        # A map entry of -1 means the DOF is not included in that set.
        self.dirichlet_values = np.zeros(self.num_elements, dtype=complex)

        # Store the incident field at every DOF
        self.incident_field = np.array([np.exp(-1j * self.k0 * e.position[0]) for e in self.elements])

        inner_edges = [set(edge) for edge in self.inner_edges]
        outer_edges = [set(edge) for edge in self.outer_edges]

        itr = 0

        for i, element in enumerate(self.elements):

            support = set(element.used_points) 

            #checks that the DOF actually lies on a particular boundary edge
            on_inner = any(support.issubset(edge)for edge in inner_edges)

            on_outer = any(support.issubset(edge) for edge in outer_edges)

            # PEC Dirichlet condition
            if self.scatterer == "PEC" and on_inner:

                self.dirichlet_map[i] = len(self.dirichlet_elements)
                self.dirichlet_elements.append(i)

                # E_total = E_inc + E_sc = 0 on the PEC surface.
                self.dirichlet_values[i] = -self.incident_field[i]

            else:

                self.element_map[i] = itr
                itr += 1

                if on_outer:
                    self.neumann_elements.append(i)

        self.num_dirichlet_elements = len(self.dirichlet_elements)
        self.num_neumann_elements = len(self.neumann_elements)


    ### assemble the boundary matrix
    def assemble_ABC(self):
        n = self.num_elements - self.num_dirichlet_elements
        # Assemble only the outer-edge inner products; gamma is applied later.
        B = np.zeros((n, n))

        lookup = {
            tuple(zip(e.used_points, e.used_coordinates)): i
            for i, e in enumerate(self.elements)
        }

        p = self.basis_order

        for edge in self.outer_edges:

            a, b = sorted(edge)

            # Physical edge length
            L = np.linalg.norm(
                self.mesh.points[a] - self.mesh.points[b]
            )

            # Identify all higher-order DOFs on edge
            dofs = []

            for q in range(p + 1):

                key = tuple(
                    (v, w) for v, w in
                    [(a, q), (b, p - q)] if w != 0
                )

                global_idx = lookup[key]
                dofs.append(int(self.element_map[global_idx]))

            # Assemble boundary integral
            for i in range(p + 1):
                for j in range(p + 1):

                    row = dofs[i]
                    col = dofs[j]

                    if row != -1 and col != -1:
                        B[row, col] += (
                            L *
                            self.precomputed_line_inner_product[i, j]
                        )

        return B                   

        
    def assemble_matrix(self):
        itr = 0
        value_inner_product_matrix = np.zeros([self.num_elements - self.num_dirichlet_elements, self.num_elements - self.num_dirichlet_elements])
        grad_inner_product_matrix = np.zeros([self.num_elements - self.num_dirichlet_elements, self.num_elements - self.num_dirichlet_elements])

        self.dirichlet_interaction_matrix = np.zeros([self.num_elements - self.num_dirichlet_elements, self.num_dirichlet_elements])
 
        self.poisson_forcing_interaction = np.zeros(self.num_elements - self.num_dirichlet_elements, dtype=complex)

        for block in self.mesh.cells:
            if block.type == "triangle":
                for t in block.data:
                    triangle = np.sort(t)
                    points = self.mesh.points[triangle]
                    # Free space by default; assign dielectric permittivity inside the cylinder.
                    eps_r = 1
                    if self.scatterer == "Dielectric":
                        radii = np.linalg.norm(points[:, :2], axis=1)
                        if np.all(radii <= self.a + 1e-5):
                            eps_r = self.eps_r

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

                    inner_product_coefficients = np.array([1, N1N1, N1N2, N1N3, N2N2, N2N3, N3N3])

                    for sub_element1 in range(self.triangle_elements):
                        element1 = int(self.sub_element_map[itr, sub_element1])
                        entry1 = int(self.element_map[element1])
                        if entry1 == -1:
                            continue

                        for sub_element2 in range(self.triangle_elements):
                            element2 = int(self.sub_element_map[itr, sub_element2])
                            entry2 = int(self.element_map[element2])

                            integrals = self.precomputed_inner_product[:, sub_element1, sub_element2] * inner_product_coefficients * np.abs(jacobian)
                            mass = integrals[0]
                            stiffness = np.sum(integrals[1:])
                            K_ij = self.alpha * stiffness + self.beta * eps_r * mass

                            # Dielectric contrast source, using the interpolated incident field.
                            # This is zero in free space and for the PEC case.
                            self.poisson_forcing_interaction[entry1] += (
                                self.k0**2 * (eps_r - 1) * mass * self.incident_field[element2]
                            )

                            if entry2 != -1:
                                value_inner_product_matrix[entry1, entry2] += eps_r * mass
                                grad_inner_product_matrix[entry1, entry2] += stiffness
                            else:
                                #interaction between dirichlet boundary elements and boundary interior elements
                                # Store the full stiffness + mass coupling to the prescribed DOF.
                                col = self.dirichlet_map[element2]
                                self.dirichlet_interaction_matrix[entry1, col] += K_ij

                    itr += 1

        # Combine stiffness, permittivity-weighted mass and outer ABC matrices.
        neumann_inner_product_matrix = self.assemble_ABC()
        self.interaction_matrix = (
            self.alpha * grad_inner_product_matrix
            + self.beta * value_inner_product_matrix
            + self.gamma * neumann_inner_product_matrix
        )

    def get_boundary_conditions(self):
        # Move known PEC values to the RHS: b = f - K_UD E_D.
        # The homogeneous outer ABC contributes no additional forcing.
        dirichlet_forcing = self.dirichlet_values[self.dirichlet_elements]
        self.BC_vector = (
            self.poisson_forcing_interaction
            - self.dirichlet_interaction_matrix @ dirichlet_forcing
        )
        self.rhs = self.BC_vector

    def solve(self):
        solution = np.linalg.solve(self.interaction_matrix, self.BC_vector)
        # Reconstruct the full solution, including known Dirichlet values.
        self.field_scattered = self.dirichlet_values.copy()
        unknown = self.element_map != -1
        self.field_scattered[unknown] = solution[self.element_map[unknown]]
        self.field_total = self.field_scattered + self.incident_field

    def analytical_PEC(self, x, y, n_max=30): #n_max is the cylindrical harmonic expansion can be changed

        # Convert Cartesian coordinates to cylindrical coordinates
        rho = np.sqrt(x**2 + y**2)
        phi = np.arctan2(y, x)

        E_sc = np.zeros_like(rho, dtype=complex)

        # Cylindrical harmonic expansion
        for n in range(-n_max, n_max + 1):

            A_n = -(-1j)**n * (jv(n, self.k0 * self.a)/ hankel2(n, self.k0 * self.a))

            E_sc += (A_n * hankel2(n, self.k0 * rho) * np.exp(1j * n * phi))

        E_inc = np.exp(-1j * self.k0 * x)

        E_total = E_inc + E_sc

        return E_sc, E_total

    def analytical_dielectric(self, x, y, n_max=30):

        # Convert to cylindrical coordinates
        rho = np.sqrt(x**2 + y**2)
        phi = np.arctan2(y, x)

        # Dielectric wavenumber
        m = np.sqrt(self.eps_r)
        kd = self.k0 * m

        # Separate the interior and exterior regions
        inside = rho < self.a
        outside = ~inside

        E_inc = np.exp(-1j * self.k0 * x)

        E_sc = np.zeros_like(rho, dtype=complex)
        E_total = np.zeros_like(rho, dtype=complex)

        for n in range(-n_max, n_max + 1):

            # Bessel and Hankel functions at cylinder boundary
            J0 = jv(n, self.k0 * self.a)
            J0_prime = jvp(n, self.k0 * self.a)

            Jd = jv(n, kd * self.a)
            Jd_prime = jvp(n, kd * self.a)

            H0 = hankel2(n, self.k0 * self.a)
            H0_prime = h2vp(n, self.k0 * self.a)

            denominator = (H0_prime * Jd - m * H0 * Jd_prime)

            # Scattering coefficient
            A_n = (-1j)**n * (m * J0 * Jd_prime - J0_prime * Jd) / denominator

            # Transmission coefficient
            B_n = (-1j)**n * (J0 * H0_prime - J0_prime * H0) / denominator

            # Scattered field outside the cylinder
            E_sc[outside] += (A_n* hankel2(n, self.k0 * rho[outside])* np.exp(1j * n * phi[outside]))

            # Total field inside the cylinder
            E_total[inside] += (B_n * jv(n, kd * rho[inside]) * np.exp(1j * n * phi[inside]))

        # Total field outside the cylinder
        E_total[outside] = E_inc[outside] + E_sc[outside]

        # Scattered field inside the cylinder
        E_sc[inside] = E_total[inside] - E_inc[inside]

        return E_sc, E_total
    def calculate_error(self):

        positions = np.array([e.position for e in self.elements])

        x = positions[:, 0]
        y = positions[:, 1]

        rho = np.sqrt(x**2 + y**2)

        if self.scatterer == "PEC":

            valid = rho >= self.a - 1e-12

            E_sc_exact, E_total_exact = self.analytical_PEC( x[valid], y[valid])

        elif self.scatterer == "Dielectric":

            # Include both interior and exterior DOFs
            valid = np.ones_like(rho, dtype=bool)

            E_sc_exact, E_total_exact = self.analytical_dielectric(x[valid], y[valid])

        else:
            return

        # FEM fields
        E_sc_FEM = self.field_scattered[valid]
        E_total_FEM = self.field_total[valid]

        # Normalized RMSE of scattered field
        rmse_sc = np.sqrt(
            np.sum(np.abs(E_sc_FEM - E_sc_exact)**2)
            / np.sum(np.abs(E_sc_exact)**2)
        )

        # Normalized RMSE of total field
        rmse_total = np.sqrt(
            np.sum(np.abs(E_total_FEM - E_total_exact)**2)
            / np.sum(np.abs(E_total_exact)**2)
        )

        print("\n--- RMSE Comparison ---")
        print(f"Scattered Field RMSE: {rmse_sc * 100:.4f}%")
        print(f"Total Field RMSE: {rmse_total * 100:.4f}%")

        return rmse_sc, rmse_total

    def sample_scattered_circle(self, radius, phi):

            # Obtain triangular mesh
            triangles = np.sort(np.vstack([
                block.data for block in self.mesh.cells
                if block.type == "triangle"
            ]), axis=1)

            xy = self.mesh.points[:, :2]

            mesh_tri = Triangulation(
                xy[:, 0], xy[:, 1], triangles
            )

            # Circular sampling contour
            normal = np.column_stack(
                (np.cos(phi), np.sin(phi))
            )

            points = radius * normal

            # Identify the triangle containing each sample
            ids = mesh_tri.get_trifinder()(
                points[:, 0], points[:, 1]
            )

            if np.any(ids < 0):
                raise ValueError(
                    "Echo-width contour is outside FEM mesh."
                )

            v = xy[triangles[ids]]

            # Calculate barycentric coordinates
            M = np.stack(
                (v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]),
                axis=-1
            )

            inv_M = np.linalg.inv(M)

            L23 = np.einsum(
                'nij,nj->ni', inv_M, points - v[:, 0]
            )

            L = np.column_stack(
                (1 - L23.sum(axis=1), L23)
            )

            # Radial derivatives of barycentric coordinates
            dL23 = np.einsum(
                'nij,nj->ni', inv_M, normal
            )

            dL = np.column_stack(
                (-dL23.sum(axis=1), dL23)
            )

            E = np.zeros(len(phi), dtype=complex)
            dE = np.zeros_like(E)

            # Evaluate higher-order basis functions
            for q, (i, j, k) in enumerate(self.IJK):

                P = [
                    np.polynomial.polynomial.polyval(
                        L[:, t], self.poly_coeff[b]
                    )
                    for t, b in enumerate((i, j, k))
                ]

                dP = [
                    np.polynomial.polynomial.polyval(
                        L[:, t],
                        np.polynomial.polynomial.polyder(
                            self.poly_coeff[b]
                        )
                    ) * dL[:, t]
                    for t, b in enumerate((i, j, k))
                ]

                N = P[0] * P[1] * P[2]

                dN = (
                    dP[0] * P[1] * P[2]
                    + P[0] * dP[1] * P[2]
                    + P[0] * P[1] * dP[2]
                )

                values = self.field_scattered[
                    self.sub_element_map[ids, q]
                ]

                E += values * N
                dE += values * dN

            return E, dE

    def calculate_echo_width(self, n_angles=720, n_max=50):

        phi = np.linspace(
            0, 2*np.pi, n_angles, endpoint=False
        )

        n = np.arange(-n_max, n_max + 1)

        # Sampling radius between cylinder and ABC
        r = (self.a + self.R) / 2

        # FEM scattered field and radial derivative
        E, dE = self.sample_scattered_circle(r, phi)

        # Fourier decomposition of scattered field
        F = np.exp(-1j * n[:, None] * phi)

        E_n = F @ E / n_angles
        dE_n = F @ dE / n_angles

        # Numerical outgoing scattering coefficients
        A_FEM = 1j * np.pi * r / 2 * (
            jv(n, self.k0*r) * dE_n
            - self.k0 * jvp(n, self.k0*r) * E_n
        )

        # Analytical scattering coefficients
        ka = self.k0 * self.a

        if self.scatterer == "PEC":

            A_exact = (
                -(-1j)**n * jv(n, ka)
                / hankel2(n, ka)
            )

        elif self.scatterer == "Dielectric":

            m = np.sqrt(self.eps_r)

            J0 = jv(n, ka)
            J0p = jvp(n, ka)

            Jd = jv(n, m*ka)
            Jdp = jvp(n, m*ka)

            H0 = hankel2(n, ka)
            H0p = h2vp(n, ka)

            A_exact = (-1j)**n * (
                m*J0*Jdp - J0p*Jd
            ) / (
                H0p*Jd - m*H0*Jdp
            )

        else:
            return

        # Far-field cylindrical harmonic expansion
        far = np.exp(
            1j * n[:, None] * (phi + np.pi/2)
        )

        # Bistatic echo-width
        sigma_FEM = (
            4 / self.k0 * np.abs(A_FEM @ far)**2
        )

        sigma_exact = (
            4 / self.k0 * np.abs(A_exact @ far)**2
        )

        # Normalized RMSE
        rmse = np.sqrt(
            np.sum((sigma_FEM - sigma_exact)**2)
            / np.sum(sigma_exact**2)
        )

        print("\n--- Bistatic Echo-Width Comparison ---")
        print(f"RMSE: {rmse * 100:.4f}%")

        # Plot analytical and FEM echo-width
        plt.figure(figsize=(8, 5))

        plt.plot(
            np.degrees(phi), sigma_exact,
            label="Analytical"
        )

        plt.plot(
            np.degrees(phi), sigma_FEM,
            "--", label="FEM"
        )

        plt.xlabel("Scattering Angle (deg)")
        plt.ylabel("Bistatic Echo-Width (m)")

        plt.title(
            f"{self.scatterer} Bistatic Echo-Width | "
            f"Order = {self.basis_order} | "
            f"RMSE = {rmse*100:.2f}%"
        )

        plt.xlim(0, 360)
        plt.xticks(np.arange(0, 361, 45))
        plt.legend()
        plt.grid(True)
        plt.tight_layout()

        return phi, sigma_FEM, sigma_exact, rmse

    def plot_fields(self):

        # Number of subdivisions used for visualization
        n = max(8, 2 * self.basis_order)

        # Generate barycentric sampling coordinates
        bary = []

        for i in range(n + 1):
            for j in range(n + 1 - i):

                L1 = i / n
                L2 = j / n
                L3 = 1 - L1 - L2

                bary.append([L1, L2, L3])

        bary = np.array(bary)

        # Subdivide the reference triangle for plotting
        ref_tri = Triangulation(bary[:, 0], bary[:, 1]).triangles

        # Evaluate Grant's higher-order basis functions
        N = np.zeros((len(bary), self.triangle_elements))

        for q, (i, j, k) in enumerate(self.IJK):

            P1 = np.polynomial.polynomial.polyval(
                bary[:, 0], self.poly_coeff[i]
            )

            P2 = np.polynomial.polynomial.polyval(
                bary[:, 1], self.poly_coeff[j]
            )

            P3 = np.polynomial.polynomial.polyval(
                bary[:, 2], self.poly_coeff[k]
            )

            N[:, q] = P1 * P2 * P3

        # Obtain the original triangular mesh
        triangles = np.vstack([
            block.data for block in self.mesh.cells
            if block.type == "triangle"
        ])

        triangles = np.sort(triangles, axis=1)

        vertices = self.mesh.points[triangles, :2]

        # Convert barycentric coordinates to physical coordinates
        positions = bary @ vertices

        x = positions[:, :, 0].flatten()
        y = positions[:, :, 1].flatten()

        # Connectivity of the subdivided plotting triangles
        plot_triangles = (ref_tri[None, :, :] + np.arange(len(triangles))[:, None, None]* len(bary)).reshape(-1, 3)

        fields = [self.incident_field, self.field_scattered, self.field_total
        ]

        titles = [ "Incident Electric Field", "Scattered Electric Field","Total Electric Field"]

        fig, axes = plt.subplots(1, 3, figsize=(16, 5))

        for ax, field, title in zip(axes, fields, titles):

            # Evaluate the field using the higher-order basis functions
            field_values = field[self.sub_element_map] @ N.T

            plot = ax.tripcolor(
                x, y, plot_triangles,
                np.real(field_values.flatten()),
                shading="gouraud",
                cmap="RdBu_r"
            )

            ax.set_aspect("equal")
            ax.set_xlabel("x (m)")
            ax.set_ylabel("y (m)")
            ax.set_title(title)

            # Show the scatterer boundary
            if self.scatterer != "None":

                scatterer_circle = Circle(
                    (0, 0),
                    self.a,
                    fill=False,
                    edgecolor="black",
                    linewidth=1.5,
                    linestyle="--"
                )

                ax.add_patch(scatterer_circle)

            fig.colorbar(plot, ax=ax)

        fig.suptitle(
            f"{self.scatterer} | "
            f"Basis order = {self.basis_order} | "
            f"h = {self.h} m"
        )

        plt.tight_layout()
        # Compare the FEM and analytical PEC scattered fields
        if self.scatterer in ["PEC", "Dielectric"]:

            if self.scatterer == "PEC":
                E_exact, _ = self.analytical_PEC(x, y)

            else:
                E_exact, _ = self.analytical_dielectric(x, y)

            # Evaluate the higher-order FEM scattered field
            E_FEM = (
                self.field_scattered[self.sub_element_map] @ N.T
            ).flatten()

            error = np.abs(E_FEM - E_exact)

            # Exclude plotting triangles extending inside the exact PEC circle
            rho = np.sqrt(x**2 + y**2)

            comparison_tri = Triangulation(x, y, plot_triangles)

            # Only exclude the cylinder interior for PEC
            if self.scatterer == "PEC":

                comparison_tri.set_mask(
                    np.any(
                        rho[plot_triangles] < self.a - 1e-12,
                        axis=1
                    )
                )

            fig2, axes2 = plt.subplots(1, 3, figsize=(16, 5))

            comparison_fields = [
                np.real(E_exact),
                np.real(E_FEM),
                error
            ]

            comparison_titles = [
                "Analytical Scattered Field",
                "FEM Scattered Field",
                "Absolute Error"
            ]

            vmax = max(
                np.max(np.abs(np.real(E_exact))),
                np.max(np.abs(np.real(E_FEM)))
            )

            for i, ax in enumerate(axes2):

                if i == 2:
                    plot = ax.tripcolor(
                        comparison_tri,
                        comparison_fields[i],
                        shading="gouraud",
                        cmap="inferno"
                    )
                else:
                    plot = ax.tripcolor(
                        comparison_tri,
                        comparison_fields[i],
                        shading="gouraud",
                        cmap="RdBu_r",
                        vmin=-vmax,
                        vmax=vmax
                    )

                ax.add_patch(Circle(
                    (0, 0), self.a,
                    fill=False,
                    edgecolor="black",
                    linestyle="--"
                ))

                ax.set_aspect("equal")
                ax.set_xlabel("x (m)")
                ax.set_ylabel("y (m)")
                ax.set_title(comparison_titles[i])

                fig2.colorbar(plot, ax=ax)

            fig2.suptitle(
                f"{self.scatterer} Analytical Comparison | "
                f"Order = {self.basis_order} | h = {self.h} m"
            )

            fig2.tight_layout()
        plt.show()


if __name__ == "__main__":

    total_start = time.perf_counter()

    # Basis function generation and precomputation
    start = time.perf_counter()
    fem = FEM(3)
    precompute_time = time.perf_counter() - start

    # Mesh generation and DOF mapping
    start = time.perf_counter()
    fem.compute_mesh()
    mesh_time = time.perf_counter() - start

    # Matrix assembly and boundary conditions
    start = time.perf_counter()
    fem.assemble_matrix()
    fem.get_boundary_conditions()
    assembly_time = time.perf_counter() - start

    # Solve the linear system
    start = time.perf_counter()
    fem.solve()
    solve_time = time.perf_counter() - start

    total_time = time.perf_counter() - total_start

    # Simulation results
    print("DOFs:", fem.num_elements)
    print("Dirichlet DOFs:", fem.num_dirichlet_elements)
    print("RHS norm:", np.linalg.norm(fem.BC_vector))
    print("Maximum scattered field:", np.max(np.abs(fem.field_scattered)))

    if fem.dirichlet_elements:
        print("PEC boundary error:",
              np.max(np.abs(fem.field_total[fem.dirichlet_elements])))

    # Computational time results
    print("\n--- Computational Time ---")
    print(f"Basis order: {fem.basis_order}")
    print(f"Mesh size: {fem.h} m")
    print(f"Scatterer: {fem.scatterer}")
    print(f"Precomputation time: {precompute_time:.4f} s")
    print(f"Meshing time: {mesh_time:.4f} s")
    print(f"Assembly time: {assembly_time:.4f} s")
    print(f"Solve time: {solve_time:.4f} s")
    print(f"Total time: {total_time:.4f} s")

    if fem.scatterer in ["PEC", "Dielectric"]:
        fem.calculate_error()

        phi, sigma_FEM, sigma_exact, rmse_echo = (
            fem.calculate_echo_width()
        )

    fem.plot_fields()
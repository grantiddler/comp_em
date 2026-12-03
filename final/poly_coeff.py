import numpy as np
from scipy.special import factorial
N = 2

poly_coeff = np.zeros([N+1, N+1])

poly_coeff[:,0] = 1

for i in range(N+1):

    for j in range(i):
        times_x = poly_coeff[i,0:-1] * N

        poly_coeff[i,:] *= -j

        poly_coeff[i,1:] += times_x


    poly_coeff[i,:] /= (factorial(i))



# GENERATE INDEXING -- TODO I think that this indexing is kinda weird. fix it maybe
num_elements = int((N + 1) * (N+2) / 2)

I = np.zeros(num_elements, dtype="i")
J = np.zeros(num_elements, dtype="i")
K = np.zeros(num_elements, dtype="i")


i = N
k = 0
j = 0
for itr in range(num_elements):

    I[itr] = i
    J[itr] = N - i - k
    K[itr] = k



    if i == 0:
        k += 1
        i = N - k
    else:
        i -= 1

diffed = [[0,0] ,[1,1], [1,2], [1,3], [2,2], [2,3], [3,3]]
precomputed_integrals = np.zeros((len(diffed), num_elements, num_elements))
ITRS = range(len(I))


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



precomputed_line_integrals = np.zeros((N+1, N+1))
for i in range(N+1):
    for j in range(N+1):
    
        b1_L1_order = i
        b1_L2_order = N - i

        b2_L1_order = j
        b2_L2_order = N - j

        for l1_1 in range(b1_L1_order + 1):
            for l2_1 in range(b1_L2_order + 1):
                for l1_2 in range(b2_L1_order + 1):
                    for l2_2 in range(b2_L2_order + 1):
                        precomputed_line_integrals[i,j] += poly_coeff[b1_L1_order, l1_1] * poly_coeff[b1_L2_order, l2_1] * poly_coeff[b2_L1_order, l1_2] * poly_coeff[b2_L2_order, l2_2] * factorial(l1_1 + l1_2) * factorial(l2_1 + l2_2) / factorial(l1_1 + l1_2 + l2_1 + l2_2 + 1)



print(precomputed_line_integrals)
# for i in range(len(diffed)):
#     print(precomputed_integrals[i,:,:])

import numpy as np
import matplotlib.pyplot as plt

n = 3
a = np.zeros((n + 1, n + 1))
b = np.zeros((n + 1, n + 1))
c = np.zeros((n + 1, n + 1))
d = np.zeros((n + 1, n + 1))

num_elements = int((n + 1) * (n+2) / 2)
print(num_elements)
i = 0
j = 0

I = np.zeros(num_elements)
J = np.zeros(num_elements)
K = np.zeros(num_elements)


for k in range(num_elements):

    I[k] = i
    J[k] = j
    K[k] = n - i - j

    a[i, j] = i
    b[i, j] = j
    c[i, j] = n - i - j
    d[i, j] = k


    i += 1
    if i + j == n + 1:
        i = 0
        j += 1
    
print(I)
print(J)
print(K)

plt.plot(I, 'o')
plt.show()
plt.plot(J, 'o')
plt.show()


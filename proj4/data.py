import matplotlib.pyplot as plt
import numpy as np


plt.show()

## DIELECTRIC
# R= .012
length =            [0.015,    0.0075,   0.005,   0.0025, 0.001,  0.00075,  0.0005,  0.00025, 0.0001, 0.00005]
err_dielectric =    [153.0044, 38.4321, 20.1583,  7.4874, 2.2548,  1.7434,  1.2342,  0.6739,  0.2857, 0.1459]
err_PEC =           [87.7520,  76.2020, 66.4484, 44.2046, 21.5190, 17.1808, 12.2306, 6.7806,  3.1513, 1.7542]

plt.loglog(length, err_dielectric, label = "Dielectric")
plt.loglog(length, err_PEC, label = "PEC")
plt.legend()
plt.title("Mesh size vs. echo width error")
plt.xlabel("Mesh characteristic length (m)")
plt.ylabel("Bistatic echo width RMSE (%)")

plt.show()



time_FEM =  [1.35480, 5.3249, 9.2794, 23.304, 112.34]
error_FEM = [25.2266, 3.5160, 2.0104, 0.9718, 0.3643]

time_MOM =  [0.0046286, 0.006491184234619141, 0.02367, 0.1234920, 0.19789,  0.47542, 2.389910, 11.089244604110718, 38.57845115661621]
error_MOM = [38.4321, 20.1583,  7.4874, 2.2548,  1.7434,  1.2342,  0.6739,  0.2857, 0.1459, ]

time_FDTD = [1.326, 6.131, 34.422, 125.1]
error_FDTD= [12.03, 6.677, 2.6314, 1.9]

plt.loglog(error_FEM, time_FEM, label="FEM")
plt.loglog(error_FDTD, time_FDTD, label="FDTD")
plt.loglog(error_MOM, time_MOM, label="MOM")

plt.title("Time vs. accuracy")
plt.ylabel("Time")
plt.xlabel("Bistatic echo width RMSE (%)")
plt.legend()

plt.show()


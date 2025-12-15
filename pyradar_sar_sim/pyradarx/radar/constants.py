import numpy as np

c0 = 299_792_458.0  # speed of light [m/s]
k_B = 1.380649e-23  # Boltzmann constant [J/K]

def db(x):
    x = np.asarray(x)
    return 10*np.log10(np.maximum(x, 1e-300))

def db2lin(x_db):
    return 10**(x_db/10)

def lin2db(x_lin):
    return db(x_lin)

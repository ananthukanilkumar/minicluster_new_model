import numpy as np
import agama
agama.setUnits(length=1, velocity=1, mass=1)  # kpc, km/s, Solar mass
from scipy.stats import uniform_direction
from radius_and_energy import binding_energy, total_energy
from mass_loss_new import get_fej


def generate_mc_particles(M_f, R_f, N, pmass, M_i, R_i, delE, r_t):
    if N <= 0:
        return np.empty((0, 6)), np.empty(0)
    m_array  = np.full(N, pmass)
    coords   = r_t * uniform_direction(3).rvs(N).reshape(N, 3)
    vel_unit = uniform_direction(3).rvs(N).reshape(N, 3)

    Eb = binding_energy(M_i, R_i)
    e  = get_fej(abs(delE/Eb)) * delE / (N * pmass)     # (km/s)^2
    v  = np.sqrt(2 * e)
    return np.column_stack([coords, v * vel_unit]), m_array
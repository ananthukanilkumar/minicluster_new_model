import numpy as np
import agama

R10 = 5.5e-7   # kpc  (O'Hare et al. Eq. S7: 0.55 mpc)

class Minicluster:
    def __init__(self, mass, concentration=100, R10=R10):
        self.mass          = mass
        self.concentration = concentration
        c  = concentration
        fc = np.log(1 + c) - c / (1 + c)

        self.radius       = R10 * (mass / 1e-10)**(1/3)                          # R   (Eq. S7)
        self.radius_char  = self.radius / c                                      # r_s = R/c
        self.density_char = mass / (4*np.pi*self.radius_char**3 * fc)            # rho_s from M
        self.density      = 3*mass / (4*np.pi*self.radius**3)                    # mean density

    def mass_within_radius(self, r):
        c  = self.concentration
        fc = np.log(1 + c) - c / (1 + c)
        x  = np.minimum(r, self.radius) / self.radius_char
        return self.mass * (np.log(1 + x) - x/(1 + x)) / fc

    def potential(self, r):
        c  = self.concentration
        fc = np.log(1 + c) - c / (1 + c)
        rs, R, GM = self.radius_char, self.radius, agama.G*self.mass
        r = np.asarray(r, dtype=float)
        inside = -GM/fc * np.log(1 + r/rs)/r + GM/R * (np.log(1 + c)/fc - 1)
        return np.where(r <= R, inside, -GM/r)
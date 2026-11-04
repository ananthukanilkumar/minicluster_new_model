import numpy as np
import agama

RHO_EQ = 7.56e11   # Msun/kpc^3  (Kavanagh code: rho_eq/2 = 1512/2 Msun/pc^3)

class Minicluster:
    def __init__(self, mass, delta, concentration=100):
        self.mass          = mass
        self.delta         = delta
        self.concentration = concentration

        self.density_char = self._density_char()   # rho_s = rho_AMC(delta)
        self.radius_char  = self._radius_char()    # r_s
        self.radius       = self._radius()         # R = c * r_s
        self.density      = self._density()        # mean density inside R
# logic: delta -> rho_s (Eq. 2); rho_s and M -> r_s (Eq. 11); R = c r_s (Eq. 12)

    def _fc(self):
        c = self.concentration
        return np.log(1 + c) - c / (1 + c)

    def _density_char(self):
        return 140 * (1 + self.delta) * self.delta**3 * RHO_EQ          # Msun/kpc^3

    def _radius_char(self):
        return (self.mass / (4 * np.pi * self.density_char * self._fc())) ** (1/3)

    def _radius(self):
        return self.concentration * self.radius_char

    def _density(self):
        return 3 * self.mass / (4 * np.pi * self.radius**3)             # = 3 f(c)/c^3 * rho_s

    def mass_within_radius(self, r):
        x = np.minimum(r, self.radius) / self.radius_char
        return 4 * np.pi * self.density_char * self.radius_char**3 * (np.log(1 + x) - x / (1 + x))

    def potential(self, r):
        rs, R = self.radius_char, self.radius
        A = 4 * np.pi * agama.G * self.density_char * rs**3
        r = np.asarray(r, dtype=float)
        inside  = -A * np.log(1 + r / rs) / r
        shift   = -agama.G * self.mass / R + A * np.log(1 + R / rs) / R   # makes it continuous at R
        outside = -agama.G * self.mass / r
        return np.where(r <= R, inside + shift, outside)
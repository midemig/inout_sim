"""Data-driven GNSS receiver model (no ROS): the URJC receiver as recorded in the two_floors and
2026-11-13 bags, driven by the surroundings of the antenna read from the 3D map of the campus.

Inputs per epoch: roof (structure 7 m or less over the antenna at > 70 deg in >= 6 of 8 sectors) and
sky (fraction of the sky over 15 deg hidden by the map within 60 m), both from an environment grid
(GnssEnvGrid, built by datasets/i2nav_tools/analysis/gnss_env_grid.py with the same definitions as
gnss_predict.py, where the model was fitted: gnss_model_fit.py).

Model (parameters in config/gnss_profiles.yaml, profiles of type "data"):
  reported sigma (the receiver's hAcc, isotropic):
    under a roof    s_roof(t_in) = s_entry + (s_in_max - s_entry) (1 - exp(-max(0, t_in - in_onset) / in_tau)),
                    s_entry the sigma when it went under (a short covered passage changes nothing);
                    a run that starts under a roof has been there t_in0 s (the receiver was on)
    outside         s_out(sky) = s_open exp(sky_gain sky), and after leaving a roof it decays from
                    its value at the exit: s = s_out + (s_exit - s_out) exp(-t_out / out_tau)
    times exp(r), r an AR(1) of correlation time log_tau and deviation log_sigma;
  error = session bias + local error:
    session bias    b ~ N(0, bias_sigma^2) per axis at the start, then Gauss-Markov around it
                    (bias_drift_sigma, bias_drift_tau): it changes over tens of minutes;
    local error     k sigma u, u a 2D AR(1) of unit deviation and correlation time tau_roof /
                    tau_out (its direction persists; its size follows sigma: it shrinks as soon as
                    the receiver's sigma does after leaving a roof, as recorded), with
                    k = k_roof(t_in) under a roof (from its value when it went under, rising to k_in_max
                    with t_in as sigma), k_exit
                    decaying to k_out(sky) = k_open + k_sky sky after leaving (out_tau).
  The receiver never loses the fix (as the URJC u-blox): status FIX, covariance diag(sigma^2).
"""

import math

import numpy as np


class GnssEnvGrid:
    """roof/sky at the antenna: a 1 m grid with up to L ground levels per cell (npz: lo (2), cell,
    z (nx, ny, L) ground heights, NaN: none, roof (nx, ny, L) bool, sky (nx, ny, L))."""

    def __init__(self, path):
        d = np.load(path)
        self.lo, self.cell = d['lo'], float(d['cell'])
        self.z, self.roof, self.sky = d['z'], d['roof'], d['sky']

    def at(self, x, y, z_ground):
        i = int((x - self.lo[0]) // self.cell)
        j = int((y - self.lo[1]) // self.cell)
        if not (0 <= i < self.z.shape[0] and 0 <= j < self.z.shape[1]):
            return False, 0.0
        zs = self.z[i, j]
        ok = np.isfinite(zs)
        if not ok.any():
            return False, 0.0
        k = int(np.nanargmin(np.where(ok, np.abs(zs - z_ground), np.inf)))
        return bool(self.roof[i, j, k]), float(self.sky[i, j, k])


class DataDrivenGnss:
    def __init__(self, P, rng, t_in0=300.0):
        self.P = P
        self.rng = rng
        self.t_in0 = t_in0
        self.first = True
        self.s_entry, self.k_entry = P['s_open'], P['k_open']
        self.b0 = rng.normal(0.0, P['bias_sigma'], 2)
        self.bd = np.zeros(2)
        self.u = self.rng.normal(0.0, 1.0, 2)
        self.r = 0.0
        self.t_in = 0.0
        self.t_out = 1e9
        self.was_roof = False
        self.s_exit = None

    def _ar(self, x, dt, tau, sigma, dims):
        a = math.exp(-dt / tau)
        return x * a + math.sqrt(1.0 - a * a) * sigma * self.rng.normal(0.0, 1.0, dims)

    def roof_sigma_k(self, t_in):
        P = self.P
        g = 1.0 - math.exp(-max(0.0, t_in - P['in_onset']) / P['in_tau'])
        return (self.s_entry + (P['s_in_max'] - self.s_entry) * g,
                self.k_entry + (P['k_in_max'] - self.k_entry) * g)

    def targets(self, dt, roof, sky):
        """The deterministic part of an epoch dt s after the last: (sigma before its perturbation,
        k, the local error's correlation time). Advances the roof timers."""
        P = self.P
        if roof:
            self.t_in = self.t_in + dt if self.was_roof else (self.t_in0 if self.first else 0.0)
            s, k = self.roof_sigma_k(self.t_in)
            tau = P['tau_roof']
        else:
            if self.was_roof:                 # just left: the transient starts from the roof's values
                self.s_exit = self.roof_sigma_k(self.t_in)[0]
                self.t_out = 0.0
            else:
                self.t_out += dt
            s_out = P['s_open'] * math.exp(P['sky_gain'] * sky)
            k_out = P['k_open'] + P['k_sky'] * sky
            if self.s_exit is not None:
                w = math.exp(-self.t_out / P['out_tau'])
                s = s_out + max(self.s_exit - s_out, 0.0) * w
                k = k_out + (P['k_exit'] - k_out) * w
            else:
                s, k = s_out, k_out
            tau = P['tau_out']
            self.s_entry, self.k_entry = s, k        # where a roof's curve starts
        self.was_roof = roof
        self.first = False
        return s, k, tau

    def step(self, dt, roof, sky):
        """One epoch dt s after the last. Returns (error (2), reported sigma, session bias (2),
        local error (2))."""
        P = self.P
        s, k, tau = self.targets(dt, roof, sky)
        self.r = float(self._ar(self.r, dt, P['log_tau'], P['log_sigma'], 1)[0])
        sigma = s * math.exp(self.r)
        self.u = self._ar(self.u, dt, tau, 1.0, 2)
        e = k * sigma * self.u
        self.bd = self._ar(self.bd, dt, P['bias_drift_tau'], P['bias_drift_sigma'], 2)
        b = self.b0 + self.bd
        return b + e, sigma, b, e

from __future__ import annotations

import numpy as np

from .config import OdometryConfig


def _normal_logpdf(value: float, mean: float, sigma: float) -> float:
    return -0.5 * ((value - mean) / sigma) ** 2 - np.log(sigma)


class KinematicContactEstimator:
    def __init__(self, config: OdometryConfig):
        self.config = config
        self.probability = np.full(2, 0.95)
        self.contact = np.ones(2, dtype=bool)
        self.recovery = np.zeros(2, dtype=bool)
        self.since_contact = np.zeros(2)
        self.since_transition = np.zeros(2)
        self.since_any_contact = 0.0

    def reset(self, contact=None) -> None:
        self.since_contact.fill(0.0)
        self.since_transition.fill(0.0)
        self.since_any_contact = 0.0
        self.recovery.fill(False)
        if contact is None:
            self.probability[:] = 0.95
            self.contact[:] = True
        else:
            self.probability[:] = np.asarray(contact, dtype=float)
            self.contact[:] = self.probability >= self.config.contact_on_probability

    def update(self, dt: float, height: np.ndarray, speed: np.ndarray, external=None):
        c = self.config
        self.since_contact += dt
        self.since_transition += dt
        self.since_any_contact += dt
        self.recovery.fill(False)
        if external is not None:
            values = np.asarray(external, dtype=float)
            if values.shape != (2,) or not np.all(np.isfinite(values)) or np.any((values < 0) | (values > 1)):
                raise ValueError("contact 必须是左右脚 [0, 1] 接触概率或布尔值")
            self.probability[:] = values
        else:
            leave = 1.0 - np.exp(-dt / c.contact_stance_time)
            arrive = 1.0 - np.exp(-dt / c.contact_swing_time)
            prior = self.probability * (1.0 - leave) + (1.0 - self.probability) * arrive
            prior = np.clip(prior, 1e-9, 1.0 - 1e-9)
            evidence_scale = min(1.0, dt * c.contact_evidence_hz)
            for i in range(2):
                log_c = _normal_logpdf(height[i], 0.0, c.contact_height_sigma)
                log_c += c.contact_speed_evidence * _normal_logpdf(speed[i], 0.0, c.contact_speed_sigma)
                log_s = _normal_logpdf(height[i], c.contact_swing_height, c.contact_swing_height_sigma)
                log_s += c.contact_speed_evidence * _normal_logpdf(speed[i], c.contact_swing_speed, c.contact_swing_speed_sigma)
                log_odds = np.log(prior[i] / (1.0 - prior[i]))
                log_odds += evidence_scale * np.clip(log_c - log_s, -40.0, 40.0)
                self.probability[i] = 1.0 / (1.0 + np.exp(-np.clip(log_odds, -50.0, 50.0)))
            self.recovery |= self.since_contact >= c.max_swing_time
            if self.since_any_contact >= c.max_airborne_time:
                candidates = np.flatnonzero(~self.contact)
                if len(candidates):
                    best = candidates[np.argmin(height[candidates])]
                    self.recovery[best] = True
            self.probability[self.recovery] = 1.0
        rising = ((~self.contact) & (self.probability >= self.config.contact_on_probability)
                  & ((self.since_transition >= self.config.contact_min_swing_time) | self.recovery))
        falling = ((self.contact) & (self.probability <= self.config.contact_off_probability)
                   & (self.since_transition >= self.config.contact_min_stance_time))
        self.contact[rising] = True
        self.contact[falling] = False
        self.since_transition[rising | falling] = 0.0
        self.since_contact[self.contact] = 0.0
        if np.any(self.contact):
            self.since_any_contact = 0.0
        return self.probability.copy(), self.contact.copy(), rising, self.recovery.copy()

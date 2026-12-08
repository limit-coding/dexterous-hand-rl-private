"""Delay only a supporting finger's release when the incoming finger is still unloaded."""
from common import torch
from rhythm import Rhythm


class TactileHandoff(Rhythm):
    def __init__(self, params, device, threshold, lag_steps):
        super().__init__(params, device)
        self.threshold = threshold
        self.lag_steps = lag_steps
        self.adjusted = torch.zeros_like(self.phase)

    def finger_wave(self, phase, channel):
        sample = phase.remainder(1.) * len(self.wave)
        index = sample.long()
        return torch.lerp(self.wave[index, channel], self.wave[(index + 1) % len(self.wave), channel], sample - index)

    def reference(self, history):
        phase = self.phase.clone()
        time = self.t * .02
        desired = super().reference(history)
        step = .02 * self.p[:, 0]
        ring = self.finger_wave(phase, 2)
        thumb_phase = phase + self.p[:, 5]
        thumb = self.finger_wave(thumb_phase, 5)
        ring_closing = self.finger_wave(phase + step, 2) > ring
        thumb_closing = self.finger_wave(thumb_phase + step, 5) > thumb
        force = history[:, -1, -5:].expm1()
        enabled = (time >= self.p[:, 7] + .4) & torch.isfinite(force).all(1)
        correction = torch.zeros_like(phase)
        # Only apply the delayed release to the outgoing digit. The closing digit
        # follows the original gait, as do all seven encoder tracking corrections.
        for phase_i, wave, channel, incoming, exchange in (
            (phase, ring, 2, 0, ~ring_closing & thumb_closing),
            (thumb_phase, thumb, 5, 3, ~thumb_closing & ring_closing),
        ):
            deficit = (1. - force[:, incoming] / self.threshold).clamp(0., 1.)
            earlier = self.finger_wave(phase_i - step * self.lag_steps, channel)
            delay = ((earlier - wave) * self.p[:, 1]).clamp(0., .045)
            delay = torch.where(enabled & exchange, delay * deficit, 0.)
            desired[:, channel] = (desired[:, channel] + delay).clamp(0., 1.)
            correction += delay
        self.last_correction = correction > 1.e-5
        self.adjusted += self.last_correction.float()
        return desired

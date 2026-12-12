"""Use a received encoder frame and a completed write to time entry into periodic motion."""
import argparse
from common import np, torch
from train_grasp_transition import GraspTransition

MAX_WAIT = 5


def observed_events(reads, events):
    wrote = np.logical_or.reduce([dt > 0 for dt, _ in events])
    tick = np.arange(len(reads))[:, None]
    return wrote & (tick - reads <= 1)


class ClockHandoff(GraspTransition):
    def __init__(self, params, device, weights, layout, ready, rng):
        super().__init__(params, device, weights)
        self.onset = self.p[:, 7].clone()
        assert np.ptp(params[:, 7]) == 0
        self.first = int(np.ceil(params[0, 7] / .02))
        # A 0.60 s initial hold precedes the controller. Time below is local to its first call.
        conditions = ready[30 + self.first:30 + self.first + MAX_WAIT + 1].copy()
        conditions[-1] = True
        delays = conditions.argmax(axis=0)
        # A random cyclic shift after shuffling gives a derangement and exactly
        # preserves the wait histogram. Only the control arm gets assigned waits.
        order = rng.permutation(len(delays))
        donor = np.empty_like(order)
        donor[order] = np.roll(order, 1)
        assert np.all(donor != np.arange(len(donor)))
        self.donor = donor
        self.planned = delays
        self.ready = torch.as_tensor(conditions, device=device)
        self.aligned = torch.as_tensor(layout[1], device=device)
        self.wait = torch.zeros(len(self.aligned), dtype=torch.long, device=device)
        self.pending = torch.ones_like(self.wait, dtype=torch.bool)
        self.p[layout[2], 7] = self.onset[layout[2]] + torch.as_tensor(delays[donor] * .02, device=device, dtype=self.p.dtype)

    def reference(self, obs):
        elapsed = self.t - self.first
        if 0 <= elapsed <= MAX_WAIT:
            # At tick t only the arrived data for tick t can release this arm.
            self.pending &= ~self.ready[elapsed]
            self.wait += self.pending.long()
            self.p[self.aligned, 7] = self.onset[self.aligned] + .02 * self.wait
        return super().reference(obs)


class Experiment:
    names = ['fixed_entry', 'clock_aligned', 'shuffled_wait']
    video_name = 'clock_aligned'

    def __init__(self, seed):
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, 7306]))

    def observe_bus(self, reads, events):
        self.ready = observed_events(reads, events)

    def configure(self, sim, layout):
        pass

    def controller(self, params, device, weights, layout, entry):
        params[:, 7] += entry[0]
        params[:, 8] += entry[1]
        self.control = ClockHandoff(params, device, weights, layout, self.ready, self.rng)
        return self.control

    def summarize(self, result):
        ctrl = self.control
        actual = ctrl.wait.cpu().numpy()
        np.testing.assert_array_equal(actual, ctrl.planned)
        assert not ctrl.pending.any().item()
        for row, waits in zip(result['rows'], (np.zeros_like(actual), actual, actual[ctrl.donor])):
            row['wait_ticks'] = waits.tolist()
        result.update(trigger_step=30 + ctrl.first, max_wait_ticks=MAX_WAIT, shuffled_donor=ctrl.donor.tolist())


if __name__ == '__main__':
    from bus_feedback_trial import run
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', type=int, default=3000)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--n', type=int, required=True)
    parser.add_argument('--radius-mm', type=float, default=.5)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    run(args, experiment=Experiment(args.seed))

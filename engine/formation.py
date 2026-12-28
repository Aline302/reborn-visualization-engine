
import numpy as np


class FormationEngine:

    def __init__(self, seed=120):

        self.rng = np.random.default_rng(seed)

        self.objects = {}


    @staticmethod
    def smoothstep(value):

        value = np.clip(value, 0.0, 1.0)

        return value * value * (3.0 - 2.0 * value)


    def progress(self, time, start, end):

        return self.smoothstep(
            (time - start) / (end - start)
        )


    # ==========================
    # ETHEREAL FORMATION
    # ==========================

    def register(
        self,
        name,
        points,
        spread=1.0
    ):

        target = np.asarray(
            points, dtype="f4"
        ).copy()

        count = len(target)

        spread = min(spread, 0.8)

        scattered = target.copy()

        scattered[:, 0] += self.rng.normal(
            0, spread * 0.18, count
        )

        scattered[:, 1] += self.rng.uniform(
            0.05, spread * 0.85, count
        )

        scattered[:, 2] += self.rng.normal(
            0, spread * 0.12, count
        )

        delays = self.rng.uniform(
            0, 0.35, count
        )

        phases = self.rng.uniform(
            0, 2 * np.pi, count
        )

        self.objects[name] = {
            "target": target,
            "scattered": scattered,
            "delays": delays,
            "phases": phases
        }


    def get_points(
        self,
        name,
        time,
        start,
        end
    ):

        obj = self.objects[name]

        target = obj["target"]

        scattered = obj["scattered"]

        delays = obj["delays"]

        phases = obj["phases"]

        progress = np.clip(
            (time - start) / (end - start),
            0.0, 1.0
        )

        local_progress = np.clip(
            (progress - delays)
            / (1.0 - delays),
            0.0, 1.0
        )

        local_progress = self.smoothstep(
            local_progress
        )

        p = local_progress[:, None]

        points = (
            scattered * (1.0 - p)
            + target * p
        )

        envelope = np.sin(
            np.pi * local_progress
        )

        angle = time * 1.2 + phases

        points[:, 0] += (
            np.sin(angle)
            * envelope
            * 0.045
        )

        points[:, 2] += (
            np.cos(angle)
            * envelope
            * 0.035
        )

        points[:, 1] += (
            np.sin(angle * 0.7)
            * envelope
            * 0.025
        )

        return points.astype("f4")


    def get_opacity(
        self,
        time,
        start,
        duration=1.5
    ):

        return float(
            self.progress(
                time,
                start,
                start + duration
            )
        )


    def get_ascii_amount(
        self,
        time,
        start,
        end
    ):

        return float(
            1.0 - self.progress(
                time,
                start,
                end
            )
        )

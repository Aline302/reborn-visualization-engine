
import numpy as np


class MaterializationEngine:

    def __init__(self, seed=150):

        self.rng = np.random.default_rng(seed)

        self.objects = {}


    @staticmethod
    def smoothstep(value):

        value = np.clip(value, 0.0, 1.0)

        return value * value * (3.0 - 2.0 * value)


    # ==========================
    # REGISTER OBJECT
    # ==========================

    def register(self, name, points):

        target = np.asarray(
            points, dtype="f4"
        ).copy()

        count = len(target)

        angles = self.rng.uniform(
            0, 2 * np.pi, count
        )

        radii = self.rng.uniform(
            0.08, 0.32, count
        )

        heights = self.rng.uniform(
            0.05, 0.90, count
        )

        scattered = np.column_stack((

            radii * np.cos(angles),

            heights,

            radii * np.sin(angles)

        ))

        delays = self.rng.uniform(
            0.0, 0.25, count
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


    # ==========================
    # MATERIALIZATION
    # ==========================

    def get_points(
        self,
        name,
        time,
        start=40.0,
        end=43.0
    ):

        obj = self.objects[name]

        target = obj["target"]

        scattered = obj["scattered"]

        delays = obj["delays"]

        phases = obj["phases"]

        progress = np.clip(
            (time - start) / (end - start),
            0.0,
            1.0
        )

        local_progress = np.clip(

            (progress - delays)
            / (1.0 - delays),

            0.0,
            1.0

        )

        local_progress = self.smoothstep(
            local_progress
        )

        p = local_progress[:, None]

        # Particles converge toward the body

        points = (

            scattered * (1.0 - p)

            + target * p

        )

        # Soft spiral during formation

        envelope = np.sin(
            np.pi * local_progress
        )

        angle = time * 2.0 + phases

        points[:, 0] += (

            np.cos(angle)
            * envelope
            * 0.065

        )

        points[:, 2] += (

            np.sin(angle)
            * envelope
            * 0.065

        )

        points[:, 1] += (

            np.sin(angle * 0.7)
            * envelope
            * 0.035

        )

        return points.astype("f4")


    # ==========================
    # OPACITY
    # ==========================

    def get_opacity(self, time):

        return float(

            self.smoothstep(
                (time - 40.0) / 1.2
            )

        )


    # ==========================
    # ASCII TRANSITION
    # ==========================

    def get_ascii_amount(self, time):

        progress = self.smoothstep(
            (time - 40.5) / 2.5
        )

        return float(1.0 - progress)


    # ==========================
    # COLOR TRANSITION
    # ==========================

    def get_color(self, time):

        progress = self.smoothstep(
            (time - 40.0) / 3.0
        )

        gold = np.array([
            1.0, 0.72, 0.35
        ])

        ivory = np.array([
            1.0, 0.95, 0.87
        ])

        color = (

            gold * (1.0 - progress)

            + ivory * progress

        )

        return tuple(color)

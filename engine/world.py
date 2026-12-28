
import numpy as np


class WorldGenerator:

    def __init__(self, seed=42):

        self.rng = np.random.default_rng(seed)


    def generate_island(self, count=12000):

        x = self.rng.normal(0, 0.48, count)

        z = self.rng.normal(0.35, 0.32, count)

        y = (
            0.045 * np.sin(x * 5)
            + 0.035 * np.cos(z * 6)
        )

        y += self.rng.normal(
            0, 0.008, count
        )

        return np.column_stack(
            (x, y, z)
        ).astype("f4")


    def generate_base(self, count=1500):

        x = self.rng.normal(0, 0.40, count)

        z = self.rng.normal(0.35, 0.25, count)

        y = self.rng.uniform(
            -0.09, -0.015, count
        )

        return np.column_stack(
            (x, y, z)
        ).astype("f4")


    def generate_world(self):

        return np.concatenate((
            self.generate_island(),
            self.generate_base()
        )).astype("f4")

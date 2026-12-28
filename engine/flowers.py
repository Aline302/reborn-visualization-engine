
import numpy as np


class FlowerGenerator:

    def __init__(self, seed=18):

        self.rng = np.random.default_rng(seed)


    def create_flower(self, center, size=0.025):

        points = []

        center = np.asarray(center)

        for i in range(5):

            angle = i * 2 * np.pi / 5

            petal_center = center + np.array([
                np.cos(angle) * size,
                0,
                np.sin(angle) * size
            ])

            petal = petal_center + self.rng.normal(
                0,
                size * 0.30,
                (65, 3)
            )

            points.append(petal)

        points.append(
            center + self.rng.normal(
                0,
                size * 0.18,
                (50, 3)
            )
        )

        return np.concatenate(points)


    # ==========================
    # BLOOMING TREE
    # ==========================

    def generate_tree_flowers(
        self,
        tips,
        count_per_tip=180
    ):

        points = []

        for tip in tips:

            for i in range(3):

                center = np.asarray(tip) + (
                    self.rng.normal(0, 0.025, 3)
                )

                size = self.rng.uniform(
                    0.015, 0.028
                )

                points.append(
                    self.create_flower(center, size)
                )

        if not points:

            return np.empty((0, 3), dtype="f4")

        return np.concatenate(
            points
        ).astype("f4")


    # ==========================
    # GLOWING GARDEN
    # ==========================

    def generate_ground_flowers(self, count=120):

        points = []

        for i in range(count):

            x = self.rng.normal(0, 0.42)

            z = self.rng.normal(0.60, 0.25)

            if abs(x) < 0.20 and abs(z - 0.65) < 0.20:

                x += 0.28 if x >= 0 else -0.28

            ground_y = (
                0.045 * np.sin(x * 5)
                + 0.035 * np.cos(z * 6)
            )

            height = self.rng.uniform(
                0.035, 0.10
            )

            center = np.array([
                x,
                ground_y + height,
                z
            ])

            size = self.rng.uniform(
                0.015, 0.030
            )

            flower = self.create_flower(
                center, size
            )

            stem = np.column_stack((

                np.full(45, x),

                np.linspace(
                    ground_y,
                    ground_y + height,
                    45
                ),

                np.full(45, z)

            ))

            points.append(
                np.concatenate((stem, flower))
            )

        if not points:

            return np.empty((0, 3), dtype="f4")

        return np.concatenate(
            points
        ).astype("f4")

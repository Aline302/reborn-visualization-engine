
import numpy as np


class TreeGenerator:

    def __init__(self, seed=42):
        self.rng = np.random.default_rng(seed)
        self.points = []
        self.tips = []

    def create_branch(
        self, start, direction,
        length, thickness, depth
    ):

        direction = direction / np.linalg.norm(
            direction
        )

        end = start + direction * length

        # Generate particles along the branch
        count = max(80, int(length * 1800))

        for t in np.linspace(0, 1, count):

            position = start + direction * length * t

            noise = self.rng.normal(
                0, thickness * (1 - 0.5 * t), 3
            )

            self.points.append(position + noise)

        # Recursion stopping condition
        if depth == 0:
            self.tips.append(end)
            return

        # Generate smaller branches
        for _ in range(3):

            angle = self.rng.uniform(0, 2 * np.pi)

            spread = self.rng.uniform(0.3, 0.65)

            new_direction = direction + np.array([
                np.cos(angle) * spread,
                self.rng.uniform(0.05, 0.3),
                np.sin(angle) * spread
            ])

            self.create_branch(
                start=end,
                direction=new_direction,
                length=length * self.rng.uniform(
                    0.55, 0.72
                ),
                thickness=thickness * 0.6,
                depth=depth - 1
            )

    def generate_tree(self):

        self.points = []
        self.tips = []

        self.create_branch(
            start=np.array([0.0, 0.0, 0.0]),
            direction=np.array([0.0, 1.0, 0.0]),
            length=0.65,
            thickness=0.035,
            depth=4
        )

        return np.array(
            self.points, dtype="f4"
        )

import numpy as np


class Materials:

    TERRAIN = (0.32, 0.37, 0.44)
    BASE = (0.16, 0.19, 0.25)
    TREE = (0.82, 0.79, 0.75)
    FLOWERS = (0.88, 0.65, 0.74)
    CHARACTERS = (0.98, 0.97, 0.94)
    GOLD = (0.85, 0.73, 0.53)

    @staticmethod
    def apply(points, color):

        colors = np.tile(
            color, (len(points), 1)
        )

        return np.column_stack(
            (points, colors)
        ).astype("f4")
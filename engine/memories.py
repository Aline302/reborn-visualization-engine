import numpy as np


class MemoryEngine:

    def __init__(self, seed=72):

        self.rng = np.random.default_rng(seed)

        self.clusters = 6
        self.points_per_cluster = 48

        self.count = (
            self.clusters
            * self.points_per_cluster
        )

        angles = np.linspace(
            0,
            2 * np.pi,
            self.clusters,
            endpoint=False
        )

        self.directions = np.column_stack((

            np.cos(angles) * 0.28,

            self.rng.uniform(
                -0.12, 0.20, self.clusters
            ),

            np.sin(angles) * 0.18

        ))

        self.jitter = self.rng.normal(
            0,
            0.007,
            (
                self.clusters,
                self.points_per_cluster,
                3
            )
        )

        self.trail = np.linspace(
            0.0,
            0.15,
            self.points_per_cluster
        )


    @staticmethod
    def smoothstep(value):

        value = np.clip(value, 0.0, 1.0)

        return value * value * (3.0 - 2.0 * value)


    def get_particles(
        self,
        time,
        heart_position,
        hand_position
    ):

        if time < 19.0 or time >= 40.0:

            return np.empty(
                (0, 6),
                dtype="f4"
            )


        # ==========================
        # EMOTIONAL TIMELINE
        # ==========================

        if time < 24.0:

            start, end = 19.0, 24.0

            anchor = heart_position
            mode = "outward"

            color = np.array([
                0.45, 0.62, 0.95
            ])

        elif time < 28.0:

            start, end = 24.0, 28.0

            anchor = heart_position
            mode = "inward"

            color = np.array([
                0.68, 0.77, 1.0
            ])

        elif time < 32.0:

            start, end = 28.0, 32.0

            anchor = hand_position
            mode = "outward"

            color = np.array([
                0.83, 0.85, 1.0
            ])

        elif time < 36.0:

            start, end = 32.0, 36.0

            anchor = heart_position
            mode = "still"

            color = np.array([
                0.40, 0.48, 0.65
            ])

        else:

            start, end = 36.0, 40.0

            anchor = hand_position
            mode = "outward"

            color = np.array([
                0.85, 0.50, 0.69
            ])


        # ==========================
        # PROGRESSIVE MOVEMENT
        # ==========================

        progress = np.clip(
            (time - start) / (end - start),
            0.0,
            1.0
        )

        movement = self.smoothstep(
            progress
        )

        opacity = max(
            0.0,
            np.sin(np.pi * progress)
        ) ** 0.8

        if mode == "inward":

            movement = 1.0 - movement

        elif mode == "still":

            movement = 0.65


        # ==========================
        # MEMORY PARTICLES
        # ==========================

        particles = []

        anchor = np.asarray(
            anchor,
            dtype=float
        )

        for i in range(self.clusters):

            direction = self.directions[i]

            center = (

                anchor

                + direction * (
                    0.2 + movement
                )

            )

            center[1] += (

                np.sin(time * 1.5 + i)

                * 0.018

            )

            points = (

                center

                - self.trail[:, None] * direction

                + self.jitter[i]

            )

            colors = np.tile(

                color * opacity,

                (self.points_per_cluster, 1)

            )

            particles.append(

                np.column_stack((
                    points,
                    colors
                ))

            )

        return np.concatenate(
            particles
        ).astype("f4")
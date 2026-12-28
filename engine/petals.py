
import numpy as np


class PetalEngine:

    def __init__(self, seed=180, count=160):

        self.rng = np.random.default_rng(seed)

        self.count = count

        self.start = 45.0
        self.end = 70.0

        # Individual petal properties

        self.phases = self.rng.uniform(
            0, 2 * np.pi, count
        )

        self.radii = self.rng.uniform(
            0.22, 0.85, count
        )

        self.speeds = self.rng.uniform(
            0.10, 0.35, count
        )

        self.heights = self.rng.uniform(
            0.0, 1.0, count
        )

        self.sizes = self.rng.uniform(
            0.009, 0.018, count
        )

        self.delays = self.rng.uniform(
            0.0, 10.0, count
        )

        self.rotation_speeds = self.rng.uniform(
            -1.5, 1.5, count
        )

        # Pink color palette

        self.palette = np.array([

            [1.00, 0.30, 0.52],
            [0.95, 0.42, 0.65],
            [1.00, 0.55, 0.72],
            [0.88, 0.24, 0.46]

        ], dtype="f4")

        self.colors = self.palette[
            self.rng.integers(
                0, len(self.palette), count
            )
        ]

        # Generate a small petal shape

        self.points_per_petal = 24

        theta = np.linspace(
            0,
            2 * np.pi,
            self.points_per_petal,
            endpoint=False
        )

        self.shape = np.column_stack((

            np.cos(theta) * 0.65,

            np.sin(theta),

            0.20 * np.sin(theta) ** 2

        )).astype("f4")


    @staticmethod
    def smoothstep(value):

        value = np.clip(value, 0.0, 1.0)

        return value * value * (
            3.0 - 2.0 * value
        )


    # ==========================
    # PETAL ANIMATION
    # ==========================

    def get_particles(
        self,
        time,
        energy=0.0,
        bass=0.0,
        center=(0.0, 0.0, 0.65)
    ):

        if time < self.start or time >= self.end:

            return np.empty(
                (0, 6), dtype="f4"
            )

        elapsed = time - self.start

        energy = np.clip(
            energy, 0.0, 1.0
        )

        bass = np.clip(
            bass, 0.0, 1.0
        )

        center = np.asarray(
            center, dtype=float
        )

        particles = []

        # Gradual disappearance

        finale = 1.0 - self.smoothstep(
            (time - 62.0) / 8.0
        )


        for i in range(self.count):

            age = elapsed - self.delays[i]

            if age <= 0:
                continue

            # Smooth appearance

            appearance = self.smoothstep(
                age / 1.5
            )

            # Circular wind movement

            angle = (

                self.phases[i]

                + age * self.speeds[i]

                + np.sin(age * 0.8) * 0.15

            )

            radius = (

                self.radii[i]

                + np.sin(age * 0.7) * 0.06

            )

            # Music-reactive wind

            wind = (

                np.sin(
                    time * 1.8 + self.phases[i]
                )

                * (0.025 + energy * 0.045)

            )

            x = (

                center[0]

                + np.cos(angle) * radius

                + wind

            )

            z = (

                center[2]

                + np.sin(angle) * radius

            )


            # Floating and falling motion

            height = (

                self.heights[i]

                - age * 0.045

            ) % 1.0

            y = (

                center[1]

                + 0.04

                + height * 0.95

                + np.sin(
                    age * 1.4 + self.phases[i]
                ) * 0.025

                + bass * 0.025

            )

            # Fade near recycling boundaries

            vertical_fade = (

                self.smoothstep(height / 0.12)

                * self.smoothstep(
                    (1.0 - height) / 0.12
                )

            )


            # ======================
            # PETAL ROTATION
            # ======================

            rotation = (

                self.phases[i]

                + age * self.rotation_speeds[i]

            )

            points = (

                self.shape.copy()

                * self.sizes[i]

            )

            c = np.cos(rotation)
            s = np.sin(rotation)

            px = points[:, 0].copy()
            py = points[:, 1].copy()

            points[:, 0] = px * c - py * s
            points[:, 1] = px * s + py * c

            # Gentle 3D flutter

            tilt = np.sin(
                age * 1.7 + self.phases[i]
            )

            c = np.cos(tilt)
            s = np.sin(tilt)

            py = points[:, 1].copy()
            pz = points[:, 2].copy()

            points[:, 1] = py * c - pz * s
            points[:, 2] = py * s + pz * c

            points += np.array([x, y, z])


            # ======================
            # SOFT PINK LIGHT
            # ======================

            brightness = (

                appearance

                * vertical_fade

                * finale

                * (0.55 + energy * 0.15)

            )

            color = self.colors[i] * brightness

            colors = np.tile(

                color,

                (self.points_per_petal, 1)

            )

            petal = np.column_stack((

                points,

                colors

            ))

            particles.append(petal)


        if not particles:

            return np.empty(
                (0, 6), dtype="f4"
            )

        return np.concatenate(
            particles
        ).astype("f4")

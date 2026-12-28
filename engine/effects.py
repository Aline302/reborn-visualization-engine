
import numpy as np


class EffectsEngine:

    def __init__(self, seed=75):

        self.rng = np.random.default_rng(seed)
        self.count = 900

        self.directions = self.rng.normal(
            size=(self.count, 3)
        )

        lengths = np.linalg.norm(
            self.directions,
            axis=1,
            keepdims=True
        )

        self.directions /= np.maximum(
            lengths, 1e-8
        )

        self.radii = self.rng.uniform(
            0, 1, self.count
        ) ** (1 / 3)

        self.phases = self.rng.uniform(
            0, 2 * np.pi, self.count
        )

        self.SILVER = (0.85, 0.90, 1.0)
        self.GOLD = (1.0, 0.78, 0.42)
        self.PINK = (1.0, 0.52, 0.70)
        self.IVORY = (1.0, 0.95, 0.85)


    @staticmethod
    def smoothstep(value):

        value = np.clip(value, 0, 1)

        return value * value * (3 - 2 * value)


    def progress(self, time, start, end):

        return self.smoothstep(
            (time - start) / (end - start)
        )


    @staticmethod
    def apply_color(points, color):

        colors = np.tile(
            color, (len(points), 1)
        )

        return np.column_stack(
            (points, colors)
        ).astype("f4")


    @staticmethod
    def empty():

        return np.empty((0, 6), dtype="f4")


    # ==========================
    # LIGHT ORB
    # ==========================

    def light_orb(
        self, center, radius,
        time, color, intensity=1.0
    ):

        pulse = 1.0 + 0.12 * np.sin(
            time * 4 + self.phases
        )

        offsets = (
            self.directions
            * self.radii[:, None]
            * pulse[:, None]
            * radius
        )

        points = np.asarray(center) + offsets

        color = (
            np.array(color)
            * np.clip(intensity, 0, 1)
        )

        return self.apply_color(points, color)


    # ==========================
    # SWIRLING PARTICLES
    # ==========================

    def swirl(
        self, center, radius,
        time, color, intensity=1.0
    ):

        angles = self.phases + time * 2.0

        r = radius * (
            0.3 + 0.7 * self.radii
        )

        x = center[0] + r * np.cos(angles)
        z = center[2] + r * np.sin(angles)

        y = center[1] + (
            self.radii - 0.5
        ) * 0.45

        y += 0.03 * np.sin(
            angles * 3 + time
        )

        points = np.column_stack((x, y, z))

        color = (
            np.array(color)
            * np.clip(intensity, 0, 1)
        )

        return self.apply_color(points, color)


    # ==========================
    # CHORUS LIGHT WAVE
    # ==========================

    def light_wave(self, center, time):

        elapsed = time - 45.0

        if elapsed < 0 or elapsed > 3:

            return self.empty()

        radius = elapsed * 0.65

        angles = self.phases

        r = np.maximum(
            0,
            radius + (self.radii - 0.5) * 0.08
        )

        x = center[0] + r * np.cos(angles)
        z = center[2] + r * np.sin(angles)

        y = center[1] + 0.04 * np.sin(
            angles * 5 + elapsed * 4
        )

        points = np.column_stack((x, y, z))

        intensity = 1.0 - elapsed / 3.0

        color = np.array(self.GOLD) * intensity

        return self.apply_color(points, color)


    # ==========================
    # EMOTIONAL TIMELINE
    # ==========================

    def get_particles(
        self,
        time,
        hand,
        heart,
        flower,
        female,
        male,
        energy=0.0
    ):

        hand = np.asarray(hand)
        heart = np.asarray(heart)
        flower = np.asarray(flower)
        female = np.asarray(female)
        male = np.asarray(male)

        # 0:19 - Reaching for love

        if 19 <= time < 24:

            p = self.progress(time, 19, 24)

            center = hand + np.array([
                0.08 + p * 0.65,
                0.04 + p * 0.18,
                0.04
            ])

            intensity = (
                self.progress(time, 19, 20)
                * (1 - self.progress(time, 22, 24))
            )

            return self.light_orb(
                center,
                0.045 + p * 0.04,
                time,
                self.SILVER,
                intensity
            )


        # 0:24 - Unexpected feelings

        if 24 <= time < 28:

            p = self.progress(time, 24, 26)

            center = hand + np.array([
                0, 0.025, 0
            ])

            return self.light_orb(
                center,
                0.035 + energy * 0.025,
                time,
                self.GOLD,
                p
            )


        # 0:28 - Hand toward heart

        if 28 <= time < 32:

            p = self.progress(time, 28, 30)

            center = hand * (1 - p) + heart * p

            pulse = 0.5 + 0.5 * np.sin(
                time * 7
            )

            return self.light_orb(
                center,
                0.04 + pulse * 0.025,
                time,
                self.GOLD,
                0.65 + energy * 0.35
            )


        # 0:32 - Denial

        if 32 <= time < 36:

            p = self.progress(time, 32, 36)

            return self.light_orb(
                heart,
                0.065 + p * 0.08,
                time,
                self.SILVER,
                1 - p
            )


        # 0:36 - First flower

        if 36 <= time < 40:

            intensity = (
                self.progress(time, 36, 37)
                * (1 - self.progress(time, 39, 40))
            )

            return self.light_orb(
                flower,
                0.055 + energy * 0.025,
                time,
                self.PINK,
                intensity
            )


        # 0:40 - His arrival

        if 40 <= time < 45:

            p = self.progress(time, 40, 45)

            center = female * (1 - p) + male * p

            center = center + np.array([
                0, 0.35, 0
            ])

            intensity = (
                self.progress(time, 40, 41)
                * (1 - self.progress(time, 44, 45))
            )

            return self.swirl(
                center,
                0.30 - p * 0.18,
                time,
                self.IVORY,
                intensity
            )


        # 0:45 - Chorus

        if 45 <= time <= 48:

            center = (female + male) / 2

            return self.light_wave(
                center,
                time
            )

        return self.empty()

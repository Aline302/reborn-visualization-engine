
import numpy as np


class AnimationEngine:

    def __init__(self):

        self.walk_start = 15.0
        self.walk_end = 19.0

        self.hope_start = 36.0

        self.arrival_start = 40.0
        self.arrival_end = 43.0

        self.meeting_start = 41.0
        self.meeting_end = 45.0

        self.dance_start = 45.0

        self.tree_bloom_start = 45.0
        self.tree_bloom_end = 56.0

        self.garden_bloom_start = 45.0
        self.garden_bloom_end = 62.0

        self.finale_start = 62.0
        self.finale_end = 70.0


    @staticmethod
    def smoothstep(value):

        value = np.clip(value, 0.0, 1.0)

        return value * value * (3.0 - 2.0 * value)


    def progress(self, time, start, end):

        return self.smoothstep(
            (time - start) / (end - start)
        )


    @staticmethod
    def rotate_y(points, angle):

        result = points.copy()

        c = np.cos(angle)
        s = np.sin(angle)

        result[:, 0] = (
            points[:, 0] * c
            - points[:, 2] * s
        )

        result[:, 2] = (
            points[:, 0] * s
            + points[:, 2] * c
        )

        return result


    @staticmethod
    def ground_height(x, z):

        return (
            0.045 * np.sin(x * 5)
            + 0.035 * np.cos(z * 6)
        )


    # ==========================
    # WALKING ANIMATION
    # ==========================

    def get_walk_state(self, time):

        progress = self.progress(
            time,
            self.walk_start,
            self.walk_end
        )

        # Starting position

        start_x = -0.70
        start_z = 0.45

        # Final position

        end_x = -0.45
        end_z = 0.65

        x = start_x + (
            end_x - start_x
        ) * progress

        z = start_z + (
            end_z - start_z
        ) * progress

        walk_time = max(
            0.0,
            time - self.walk_start
        )

        phase = walk_time * 2 * np.pi * 0.9

        # Smooth acceleration and deceleration

        envelope = np.sin(
            np.pi * progress
        )

        bob = (
            abs(np.sin(phase))
            * 0.012
            * envelope
        )

        sway = (
            np.sin(phase)
            * 0.008
            * envelope
        )

        x += sway

        angle = (
            -0.65
            * (1.0 - progress)
        )

        return {

            "x": float(x),
            "z": float(z),

            "angle": float(angle),
            "bob": float(bob),

            "phase": float(phase),
            "envelope": float(envelope)

        }


    # ==========================
    # STORY STATE
    # ==========================

    def get_state(self, time):

        male_opacity = self.progress(
            time,
            self.arrival_start,
            self.arrival_end
        )

        meeting = self.progress(
            time,
            self.meeting_start,
            self.meeting_end
        )

        female_x = -0.45 + 0.32 * meeting

        male_x = 0.95 - 0.82 * meeting

        female_z = 0.65
        male_z = 0.65

        turning = self.progress(
            time, 40.0, 42.0
        )

        female_angle = (
            -np.pi / 2 * turning
        )

        male_angle = np.pi / 2

        envelope = np.sin(
            np.pi * meeting
        )

        female_bob = (
            abs(np.sin(time * 5.0))
            * 0.008
            * envelope
        )

        male_bob = (
            abs(np.sin(time * 5.0 + 1.5))
            * 0.010
            * envelope
        )


        # ==========================
        # FEMALE WALK
        # ==========================

        if time < self.walk_end:

            walk = self.get_walk_state(time)

            female_x = walk["x"]
            female_z = walk["z"]

            female_angle = walk["angle"]

            female_bob = walk["bob"]


        # ==========================
        # FLOWERS
        # ==========================

        first_flower = self.progress(
            time,
            self.hope_start,
            38.0
        )

        tree_bloom = self.progress(
            time,
            self.tree_bloom_start,
            self.tree_bloom_end
        )

        garden_bloom = self.progress(
            time,
            self.garden_bloom_start,
            self.garden_bloom_end
        )

        warmth = self.progress(
            time, 36.0, 56.0
        )


        # ==========================
        # ROMANTIC DANCE
        # ==========================

        if time >= self.dance_start:

            dance_time = (
                time - self.dance_start
            )

            dance_angle = dance_time * 0.32

            radius = 0.13

            female_x = (
                -radius * np.cos(dance_angle)
            )

            female_z = (
                0.65
                - radius * np.sin(dance_angle)
            )

            male_x = (
                radius * np.cos(dance_angle)
            )

            male_z = (
                0.65
                + radius * np.sin(dance_angle)
            )

            female_angle = (
                -np.pi / 2 + dance_angle
            )

            male_angle = (
                np.pi / 2 + dance_angle
            )

            sway = np.sin(
                dance_time * 2.0
            )

            female_bob = sway * 0.004
            male_bob = sway * 0.004


        # ==========================
        # FINAL FADE
        # ==========================

        fade = 1.0 - self.progress(
            time,
            self.finale_start,
            self.finale_end
        )

        return {

            "female_x": float(female_x),
            "female_z": float(female_z),

            "male_x": float(male_x),
            "male_z": float(male_z),

            "female_angle": float(female_angle),
            "male_angle": float(male_angle),

            "female_bob": float(female_bob),
            "male_bob": float(male_bob),

            "female_opacity": 1.0,
            "male_opacity": float(male_opacity),

            "first_flower": float(first_flower),

            "tree_bloom": float(tree_bloom),

            "garden_bloom": float(garden_bloom),

            "warmth": float(warmth),

            "fade": float(fade)

        }


    # ==========================
    # CHARACTER TRANSFORMATION
    # ==========================

    def transform_character(
        self,
        points,
        x,
        z,
        angle,
        bob=0.0
    ):

        result = self.rotate_y(
            points, angle
        )

        result[:, 0] += x

        result[:, 2] += z

        result[:, 1] += (
            self.ground_height(x, z)
            + bob
        )

        return result.astype("f4")

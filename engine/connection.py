
import numpy as np


class ConnectionEngine:

    def __init__(self):

        self.reach_start = 43.0
        self.meeting_time = 45.0


    @staticmethod
    def smoothstep(value):

        value = np.clip(value, 0.0, 1.0)

        return value * value * (3.0 - 2.0 * value)


    @staticmethod
    def normalize(vector):

        length = np.linalg.norm(vector)

        return vector / max(length, 1e-8)


    # ==========================
    # CONNECTION PROGRESS
    # ==========================

    def get_progress(self, time):

        progress = (
            (time - self.reach_start)
            / (self.meeting_time - self.reach_start)
        )

        return float(
            self.smoothstep(progress)
        )


    # ==========================
    # SHARED HAND TARGET
    # ==========================

    def get_target(self, female, male, time):

        female = np.asarray(female, dtype=float)
        male = np.asarray(male, dtype=float)

        target = (female + male) / 2.0

        target[1] += 0.47

        if time >= self.meeting_time:

            dance_time = time - self.meeting_time

            target[1] += (
                np.sin(dance_time * 2.0)
                * 0.008
            )

        return target.astype("f4")


    # ==========================
    # WORLD TO LOCAL SPACE
    # ==========================

    def world_to_local(
        self,
        point,
        origin,
        angle
    ):

        point = np.asarray(point, dtype=float)

        origin = np.asarray(origin, dtype=float)

        result = point - origin

        c = np.cos(angle)
        s = np.sin(angle)

        x = result[0]
        z = result[2]

        result[0] = x * c + z * s

        result[2] = -x * s + z * c

        return result.astype("f4")


    # ==========================
    # TWO-BONE INVERSE KINEMATICS
    # ==========================

    def solve_arm(
        self,
        shoulder,
        elbow,
        wrist,
        target,
        bend_direction=(0, -1, 0)
    ):

        shoulder = np.asarray(
            shoulder, dtype=float
        )

        elbow = np.asarray(
            elbow, dtype=float
        )

        wrist = np.asarray(
            wrist, dtype=float
        )

        target = np.asarray(
            target, dtype=float
        )

        upper_length = np.linalg.norm(
            elbow - shoulder
        )

        lower_length = np.linalg.norm(
            wrist - elbow
        )

        direction = target - shoulder

        raw_distance = np.linalg.norm(direction)

        if raw_distance < 1e-8:

            direction = self.normalize(
                wrist - shoulder
            )

        else:

            direction /= raw_distance

        # Keep the target physically reachable

        distance = np.clip(

            raw_distance,

            abs(upper_length - lower_length) + 1e-6,

            upper_length + lower_length - 1e-6

        )

        new_wrist = (
            shoulder + direction * distance
        )

        # Elbow position using triangle geometry

        along = (

            upper_length ** 2

            - lower_length ** 2

            + distance ** 2

        ) / (2.0 * distance)

        height = np.sqrt(

            max(
                upper_length ** 2 - along ** 2,
                0.0
            )

        )

        bend = np.asarray(
            bend_direction, dtype=float
        )

        bend -= (
            np.dot(bend, direction)
            * direction
        )

        if np.linalg.norm(bend) < 1e-6:

            axis = np.eye(3)[
                np.argmin(np.abs(direction))
            ]

            bend = axis - (
                np.dot(axis, direction)
                * direction
            )

        bend = self.normalize(bend)

        new_elbow = (

            shoulder

            + direction * along

            + bend * height

        )

        return (

            new_elbow.astype("f4"),

            new_wrist.astype("f4")

        )


    # ==========================
    # SMOOTH HAND TRANSITION
    # ==========================

    def blend_target(
        self,
        original,
        target,
        time
    ):

        progress = self.get_progress(time)

        original = np.asarray(original)

        target = np.asarray(target)

        return (

            original * (1.0 - progress)

            + target * progress

        ).astype("f4")


    # ==========================
    # PARTICLE SEGMENT TRANSFORM
    # ==========================

    def transform_segment(
        self,
        points,
        old_start,
        old_end,
        new_start,
        new_end
    ):

        old_start = np.asarray(old_start)
        old_end = np.asarray(old_end)

        new_start = np.asarray(new_start)
        new_end = np.asarray(new_end)

        a = self.normalize(
            old_end - old_start
        )

        b = self.normalize(
            new_end - new_start
        )

        cross = np.cross(a, b)

        sine = np.linalg.norm(cross)

        cosine = np.clip(
            np.dot(a, b), -1.0, 1.0
        )

        if sine < 1e-8:

            if cosine > 0:

                rotation = np.eye(3)

            else:

                axis = np.eye(3)[
                    np.argmin(np.abs(a))
                ]

                axis = self.normalize(
                    np.cross(a, axis)
                )

                rotation = (
                    2.0 * np.outer(axis, axis)
                    - np.eye(3)
                )

        else:

            x, y, z = cross

            K = np.array([

                [0, -z, y],

                [z, 0, -x],

                [-y, x, 0]

            ])

            rotation = (

                np.eye(3)

                + K

                + K @ K
                * ((1.0 - cosine) / sine ** 2)

            )

        result = (

            (points - old_start)
            @ rotation.T

            + new_start

        )

        return result.astype("f4")

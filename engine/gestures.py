
import numpy as np


class GestureEngine:

    def __init__(self):

        # Time, shoulder, elbow, head
        # Angles expressed in degrees

        self.keyframes = np.array([

            [0,   0,   0,   0],
            [19,  0,   0,   0],

            # Reaching for love
            [21, 65,  20,  -8],
            [23, 75,  10,  -5],

            # Unexpected feelings
            [24, 55,  45,   8],
            [27, 45,  75,  12],

            # Hand toward heart
            [28, 40,  80,   8],
            [30, 35, 110,   5],

            # Denial
            [32, 25,  85,  12],
            [34, 15,  65,  20],

            # First flower
            [36,  5,  15,  12],
            [38, 15,  10,  25],

            # His arrival
            [40,  0,   0,   5],
            [42, 20,  15,   0],

            # Meeting
            [45, 45,  35,   0],

            # Temporary dance pose
            [70, 45,  35,   0]

        ], dtype=np.float32)

    @staticmethod
    def smoothstep(value):

        value = np.clip(value, 0.0, 1.0)

        return value * value * (3.0 - 2.0 * value)

    def get_pose(self, time):

        frames = self.keyframes

        if time <= frames[0, 0]:

            values = frames[0, 1:]

        elif time >= frames[-1, 0]:

            values = frames[-1, 1:]

        else:

            index = np.searchsorted(
                frames[:, 0],
                time
            ) - 1

            start = frames[index]
            end = frames[index + 1]

            progress = (
                (time - start[0])
                / (end[0] - start[0])
            )

            progress = self.smoothstep(progress)

            values = (
                start[1:]
                + (end[1:] - start[1:])
                * progress
            )

        return {
            "shoulder": float(values[0]),
            "elbow": float(values[1]),
            "head": float(values[2])
        }

    @staticmethod
    def rotate_z(points, pivot, angle):

        angle = np.radians(angle)

        pivot = np.asarray(pivot)

        result = points.copy() - pivot

        c = np.cos(angle)
        s = np.sin(angle)

        x = result[:, 0].copy()
        y = result[:, 1].copy()

        result[:, 0] = x * c - y * s
        result[:, 1] = x * s + y * c

        return (result + pivot).astype("f4")

    @staticmethod
    def rotate_x(points, pivot, angle):

        angle = np.radians(angle)

        pivot = np.asarray(pivot)

        result = points.copy() - pivot

        c = np.cos(angle)
        s = np.sin(angle)

        y = result[:, 1].copy()
        z = result[:, 2].copy()

        result[:, 1] = y * c - z * s
        result[:, 2] = y * s + z * c

        return (result + pivot).astype("f4")

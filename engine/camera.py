import numpy as np


class CameraEngine:

    def __init__(self):

        # time, angle, zoom,
        # target_x, target_y, target_z

        self.keyframes = np.array([

            # WORLD FORMATION

            [0,  0.00, 4.8,  0.00, 0.45, 0.20],
            [5,  0.25, 5.5,  0.00, 0.50, 0.20],
            [8,  0.45, 5.5, -0.10, 0.50, 0.25],

            # FEMALE FORMATION

            [12, 0.30, 6.5, -0.20, 0.45, 0.35],
            [15, 0.15, 6.8, -0.25, 0.45, 0.35],

            # EMOTIONAL SCENES

            [19, 0.20, 7.8, -0.40, 0.38, 0.55],
            [24,-0.35, 8.5, -0.40, 0.42, 0.60],
            [28, 0.50, 7.2, -0.30, 0.45, 0.40],
            [32, 0.85, 8.5, -0.40, 0.40, 0.60],
            [35, 0.20, 7.5, -0.35, 0.35, 0.50],

            # FIRST FLOWER

            [37, 0.10,10.0, -0.25, 0.12, 0.85],
            [39, 0.00, 9.0, -0.25, 0.15, 0.80],

            # MALE ARRIVAL

            [42, 0.10, 6.5,  0.15, 0.45, 0.40],

            # HAND CONNECTION

            [45, 0.00,10.0,  0.00, 0.38, 0.65],
            [47, 0.05,11.5,  0.00, 0.43, 0.65],

            # ROMANTIC DANCE

            [49, 0.15,10.5,  0.00, 0.38, 0.65],
            [52, 0.25,10.0,  0.00, 0.38, 0.65],
            [55, 0.35,10.5,  0.00, 0.37, 0.65],

            # FEMALE TWIRL

            [56, 0.45, 9.8,  0.00, 0.36, 0.65],
            [57, 0.55, 9.5,  0.00, 0.36, 0.65],
            [59, 0.65,10.0,  0.00, 0.38, 0.65],

            # ======================
            # CINEMATIC FINALE
            # ======================

            [61, 0.75, 9.5, 0.00, 0.38, 0.65],

            # Smooth continuous zoom-out

            [68, 1.20, 4.2, 0.00, 0.58, 0.20],

            # Hold the final composition

            [70, 1.20, 4.2, 0.00, 0.58, 0.20]

        ], dtype=np.float32)

    @staticmethod
    def smoothstep(value):

        value = np.clip(value, 0.0, 1.0)

        return value * value * (3.0 - 2.0 * value)

    def get_state(self, time):

        frames = self.keyframes

        if time <= frames[0, 0]:

            values = frames[0, 1:]

        elif time >= frames[-1, 0]:

            values = frames[-1, 1:]

        else:

            index = np.searchsorted(
                frames[:, 0], time
            ) - 1

            start = frames[index]
            end = frames[index + 1]

            progress = self.smoothstep(
                (time - start[0])
                / (end[0] - start[0])
            )

            values = (
                start[1:]
                + (end[1:] - start[1:])
                * progress
            )

        return {

            "angle": float(values[0]),
            "zoom": float(values[1]),

            "target_x": float(values[2]),
            "target_y": float(values[3]),
            "target_z": float(values[4])
        }

import numpy as np

from engine.connection import ConnectionEngine


class CharacterGenerator:

    def __init__(self, seed=35):

        self.rng = np.random.default_rng(seed)

        self.female_parts = {}
        self.male_parts = {}

        self.connection = ConnectionEngine()

        self.shoulder = np.array([0.055, 0.54, 0.0])
        self.elbow = np.array([0.09, 0.45, 0.008])
        self.wrist = np.array([0.105, 0.37, 0.035])


    # ==========================
    # GEOMETRY
    # ==========================

    def ellipsoid(self, center, scale, count):

        points = self.rng.normal(size=(count, 3))

        lengths = np.linalg.norm(
            points, axis=1, keepdims=True
        )

        points /= np.maximum(lengths, 1e-8)

        return points * np.array(scale) + center


    def limb(self, start, end, radius, count):

        start = np.array(start, dtype=float)
        end = np.array(end, dtype=float)

        direction = end - start
        direction /= np.linalg.norm(direction)

        reference = np.array([0., 0., 1.])

        if abs(np.dot(direction, reference)) > 0.95:

            reference = np.array([1., 0., 0.])

        u = np.cross(direction, reference)
        u /= np.linalg.norm(u)

        v = np.cross(direction, u)

        t = self.rng.uniform(0, 1, (count, 1))

        angles = self.rng.uniform(
            0, 2 * np.pi, (count, 1)
        )

        centers = start + t * (end - start)

        offsets = radius * (
            np.cos(angles) * u
            + np.sin(angles) * v
        )

        return centers + offsets


    # ==========================
    # FEMALE DRESS
    # ==========================

    def dress(self, count=5000):

        t = self.rng.uniform(0, 1, count)

        angles = self.rng.uniform(
            0, 2 * np.pi, count
        )

        radius = 0.047 + 0.115 * t ** 1.6

        radius += (
            0.012
            * np.sin(angles * 9 + t * 2)
            * t
        )

        x = radius * np.cos(angles)
        z = radius * np.sin(angles) * 0.75
        y = 0.40 - t * 0.375

        return np.column_stack((x, y, z))


    # ==========================
    # ARM JOINTS
    # ==========================

    def get_arm_joints(self, character, side):

        if character == "female":

            shoulder = [side * 0.055, 0.54, 0]
            elbow = [side * 0.09, 0.45, 0.008]
            wrist = [side * 0.105, 0.37, 0.035]

        else:

            shoulder = [side * 0.075, 0.58, 0]
            elbow = [side * 0.105, 0.47, 0.005]
            wrist = [side * 0.115, 0.37, 0.025]

        return (
            np.array(shoulder, dtype=float),
            np.array(elbow, dtype=float),
            np.array(wrist, dtype=float)
        )


    # ==========================
    # FEMALE GENERATION
    # ==========================

    def generate_female(self):

        parts = {}

        parts["head"] = np.concatenate([

            self.ellipsoid(
                [0, 0.635, 0],
                [0.038, 0.050, 0.035],
                800
            ),

            self.ellipsoid(
                [0, 0.625, -0.022],
                [0.043, 0.060, 0.026],
                900
            ),

            self.ellipsoid(
                [0, 0.565, -0.035],
                [0.038, 0.075, 0.023],
                700
            )

        ])

        parts["neck"] = self.limb(
            [0, 0.55, 0],
            [0, 0.59, 0],
            0.016,
            250
        )

        parts["torso"] = np.concatenate([

            self.ellipsoid(
                [0, 0.49, 0],
                [0.060, 0.082, 0.035],
                1400
            ),

            self.ellipsoid(
                [0, 0.415, 0],
                [0.044, 0.045, 0.029],
                650
            )

        ])

        for side in [-1, 1]:

            name = "left" if side == -1 else "right"

            shoulder, elbow, wrist = (
                self.get_arm_joints("female", side)
            )

            parts[name + "_shoulder"] = self.ellipsoid(
                shoulder,
                [0.022, 0.025, 0.021],
                300
            )

            parts[name + "_upper_arm"] = self.limb(
                shoulder, elbow, 0.015, 500
            )

            parts[name + "_forearm"] = self.limb(
                elbow, wrist, 0.011, 500
            )

            parts[name + "_hand"] = self.ellipsoid(
                wrist,
                [0.012, 0.019, 0.010],
                200
            )

        parts["dress"] = self.dress()

        self.female_parts = {

            name: points.astype("f4")

            for name, points in parts.items()

        }

        return np.concatenate(
            list(self.female_parts.values())
        ).astype("f4")


    # ==========================
    # MALE GENERATION
    # ==========================

    def generate_male(self):

        parts = {}

        parts["head"] = np.concatenate([

            self.ellipsoid(
                [0, 0.69, 0],
                [0.043, 0.055, 0.040],
                900
            ),

            self.ellipsoid(
                [0, 0.72, -0.012],
                [0.044, 0.029, 0.037],
                500
            )

        ])

        parts["neck"] = self.limb(
            [0, 0.60, 0],
            [0, 0.645, 0],
            0.019,
            250
        )

        parts["torso"] = np.concatenate([

            self.ellipsoid(
                [0, 0.53, 0],
                [0.081, 0.095, 0.043],
                1600
            ),

            self.ellipsoid(
                [0, 0.43, 0],
                [0.058, 0.075, 0.035],
                900
            )

        ])

        for side in [-1, 1]:

            name = "left" if side == -1 else "right"

            shoulder, elbow, wrist = (
                self.get_arm_joints("male", side)
            )

            parts[name + "_shoulder"] = self.ellipsoid(
                shoulder,
                [0.027, 0.030, 0.026],
                350
            )

            parts[name + "_upper_arm"] = self.limb(
                shoulder, elbow, 0.021, 600
            )

            parts[name + "_forearm"] = self.limb(
                elbow, wrist, 0.016, 500
            )

            parts[name + "_hand"] = self.ellipsoid(
                wrist,
                [0.015, 0.023, 0.012],
                250
            )

            hip = [side * 0.034, 0.40, 0]

            knee = [side * 0.038, 0.22, 0.005]

            ankle = [side * 0.043, 0.045, 0]

            parts[name + "_thigh"] = self.limb(
                hip, knee, 0.029, 800
            )

            parts[name + "_shin"] = self.limb(
                knee, ankle, 0.022, 700
            )

            parts[name + "_foot"] = self.ellipsoid(
                [side * 0.043, 0.025, 0.023],
                [0.025, 0.022, 0.048],
                350
            )

        self.male_parts = {

            name: points.astype("f4")

            for name, points in parts.items()

        }

        return np.concatenate(
            list(self.male_parts.values())
        ).astype("f4")


    # ==========================
    # ROTATIONS
    # ==========================

    @staticmethod
    def rotate_z(points, pivot, degrees):

        angle = np.radians(degrees)

        result = points.copy() - pivot

        c = np.cos(angle)
        s = np.sin(angle)

        x = result[:, 0].copy()
        y = result[:, 1].copy()

        result[:, 0] = x * c - y * s
        result[:, 1] = x * s + y * c

        return result + pivot


    @staticmethod
    def rotate_x(points, pivot, degrees):

        angle = np.radians(degrees)

        result = points.copy() - pivot

        c = np.cos(angle)
        s = np.sin(angle)

        y = result[:, 1].copy()
        z = result[:, 2].copy()

        result[:, 1] = y * c - z * s
        result[:, 2] = y * s + z * c

        return result + pivot


    # ==========================
    # WALKING PARAMETERS
    # ==========================

    def get_walk_parameters(self, time):

        progress = np.clip(
            (time - 15.0) / 4.0,
            0.0,
            1.0
        )

        progress = (
            progress * progress
            * (3.0 - 2.0 * progress)
        )

        envelope = np.sin(np.pi * progress)

        phase = (
            max(0.0, time - 15.0)
            * 2 * np.pi * 0.9
        )

        if time < 15.0 or time >= 19.0:

            envelope = 0.0

        return phase, envelope


    # ==========================
    # NATURAL WALKING
    # ==========================

    def apply_walking(self, parts, time):

        phase, envelope = (
            self.get_walk_parameters(time)
        )

        if envelope <= 0:

            return parts

        swing = (
            np.sin(phase)
            * 22.0
            * envelope
        )

        for side in [-1, 1]:

            name = "left" if side == -1 else "right"

            shoulder, _, _ = self.get_arm_joints(
                "female", side
            )

            for suffix in [

                "_shoulder",
                "_upper_arm",
                "_forearm",
                "_hand"

            ]:

                key = name + suffix

                parts[key] = self.rotate_x(
                    parts[key],
                    shoulder,
                    swing * side
                )

        body_sway = (
            np.sin(phase)
            * 2.5
            * envelope
        )

        pivot = np.array([0, 0.40, 0])

        for name in parts:

            if name != "dress":

                parts[name] = self.rotate_z(
                    parts[name],
                    pivot,
                    body_sway
                )

        parts["head"] = self.rotate_x(

            parts["head"],

            np.array([0, 0.585, 0]),

            np.cos(phase) * 2.5 * envelope

        )

        dress = parts["dress"]

        weight = np.clip(
            (0.40 - dress[:, 1]) / 0.375,
            0.0,
            1.0
        )

        dress[:, 0] += (
            np.sin(phase - weight * 1.5)
            * 0.018
            * weight
            * envelope
        )

        dress[:, 2] += (
            np.cos(phase - weight * 2.0)
            * 0.025
            * weight
            * envelope
        )

        parts["dress"] = dress

        return parts


    # ==========================
    # INVERSE KINEMATICS ARM
    # ==========================

    def apply_arm_ik(
        self,
        parts,
        character,
        side,
        target,
        source_parts=None
    ):

        name = "left" if side == -1 else "right"

        shoulder, elbow, wrist = (
            self.get_arm_joints(character, side)
        )

        new_elbow, new_wrist = (
            self.connection.solve_arm(

                shoulder,
                elbow,
                wrist,
                target,

                bend_direction=(
                    side * 0.25,
                    -1.0,
                    0.0
                )

            )
        )

        source = (
            parts if source_parts is None
            else source_parts
        )

        # Upper arm

        key = name + "_upper_arm"

        parts[key] = (
            self.connection.transform_segment(

                source[key],

                shoulder,
                elbow,

                shoulder,
                new_elbow

            )
        )

        # Forearm

        key = name + "_forearm"

        parts[key] = (
            self.connection.transform_segment(

                source[key],

                elbow,
                wrist,

                new_elbow,
                new_wrist

            )
        )

        # Hand follows the forearm

        key = name + "_hand"

        parts[key] = (
            self.connection.transform_segment(

                source[key],

                elbow,
                wrist,

                new_elbow,
                new_wrist

            )
        )

        return parts, new_wrist


    # ==========================
    # FEMALE ANIMATION
    # ==========================

    def animate_female(
        self,
        pose,
        time=0.0,
        hand_target=None
    ):

        if not self.female_parts:

            self.generate_female()

        parts = {

            name: points.copy()

            for name, points
            in self.female_parts.items()

        }

        shoulder_angle = pose.get("shoulder", 0)
        elbow_angle = pose.get("elbow", 0)
        head_angle = pose.get("head", 0)

        for name in [

            "right_forearm",
            "right_hand"

        ]:

            parts[name] = self.rotate_z(

                parts[name],
                self.elbow,
                elbow_angle

            )

        for name in [

            "right_shoulder",
            "right_upper_arm",
            "right_forearm",
            "right_hand"

        ]:

            parts[name] = self.rotate_z(

                parts[name],
                self.shoulder,
                shoulder_angle

            )

        parts["head"] = self.rotate_x(

            parts["head"],

            np.array([0, 0.585, 0]),

            head_angle

        )

        # Ambient dress movement

        dress = parts["dress"]

        weight = np.clip(
            (0.40 - dress[:, 1]) / 0.375,
            0.0,
            1.0
        )

        dress[:, 0] += (

            np.sin(time * 1.8 + dress[:, 1] * 12)

            * 0.006
            * weight

        )

        dress[:, 2] += (

            np.cos(time * 1.5 + dress[:, 1] * 10)

            * 0.004
            * weight

        )

        parts["dress"] = dress

        parts = self.apply_walking(parts, time)

        # NEW: right hand connection

        if hand_target is not None and time >= 43.0:

            progress = self.connection.get_progress(
                time
            )

            connected_parts, _ = self.apply_arm_ik(

                parts.copy(),

                "female",

                1,

                hand_target,

                source_parts=self.female_parts

            )

            for key in [

                "right_shoulder",
                "right_upper_arm",
                "right_forearm",
                "right_hand"

            ]:

                target_points = connected_parts[key]

                if key == "right_shoulder":

                    target_points = self.female_parts[key]

                parts[key] = (

                    parts[key] * (1.0 - progress)

                    + target_points * progress

                )

        return np.concatenate(
            list(parts.values())
        ).astype("f4")


    # ==========================
    # MALE ANIMATION
    # ==========================

    def animate_male(
        self,
        time=0.0,
        hand_target=None
    ):

        if not self.male_parts:

            self.generate_male()

        parts = {

            name: points.copy()

            for name, points
            in self.male_parts.items()

        }

        # NEW: left hand connection

        if hand_target is not None and time >= 43.0:

            progress = self.connection.get_progress(
                time
            )

            connected_parts, _ = self.apply_arm_ik(

                parts.copy(),

                "male",

                -1,

                hand_target,

                source_parts=self.male_parts

            )

            for key in [

                "left_upper_arm",
                "left_forearm",
                "left_hand"

            ]:

                parts[key] = (

                    parts[key] * (1.0 - progress)

                    + connected_parts[key] * progress

                )

        return np.concatenate(
            list(parts.values())
        ).astype("f4")


    # ==========================
    # FEMALE HAND POSITION
    # ==========================

    def get_hand_position(
        self,
        pose,
        time=0.0,
        hand_target=None
    ):

        wrist = self.wrist.reshape(1, 3)

        wrist = self.rotate_z(

            wrist,

            self.elbow,

            pose.get("elbow", 0)

        )

        wrist = self.rotate_z(

            wrist,

            self.shoulder,

            pose.get("shoulder", 0)

        )

        wrist = wrist[0]

        if hand_target is not None and time >= 43.0:

            shoulder, elbow, original_wrist = (
                self.get_arm_joints("female", 1)
            )

            _, connected_wrist = (
                self.connection.solve_arm(

                    shoulder,
                    elbow,
                    original_wrist,
                    hand_target,

                    bend_direction=(0.25, -1.0, 0.0)

                )
            )

            wrist = self.connection.blend_target(

                wrist,

                connected_wrist,

                time

            )

        return wrist.astype("f4")


    # ==========================
    # MALE HAND POSITION
    # ==========================

    def get_male_hand_position(
        self,
        time=0.0,
        hand_target=None
    ):

        shoulder, elbow, wrist = (
            self.get_arm_joints("male", -1)
        )

        if hand_target is not None and time >= 43.0:

            _, connected_wrist = (
                self.connection.solve_arm(

                    shoulder,
                    elbow,
                    wrist,
                    hand_target,

                    bend_direction=(-0.25, -1.0, 0.0)

                )
            )

            wrist = self.connection.blend_target(

                wrist,

                connected_wrist,

                time

            )

        return wrist.astype("f4")

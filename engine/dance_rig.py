import numpy as np

from engine.characters import CharacterGenerator


class DanceRig(CharacterGenerator):

    def __init__(self, seed=35):

        super().__init__(seed)


    # ==========================
    # COPY CHARACTER PARTS
    # ==========================

    def copy_parts(self, character):

        if character == "female":

            if not self.female_parts:
                self.generate_female()

            source = self.female_parts

        else:

            if not self.male_parts:
                self.generate_male()

            source = self.male_parts

        return {
            name: points.copy()
            for name, points in source.items()
        }


    # ==========================
    # LEG ANIMATION
    # ==========================

    def animate_leg(
        self,
        parts,
        side,
        angle,
        side_motion=0.0
    ):

        name = "left" if side == -1 else "right"

        keys = [
            name + "_thigh",
            name + "_shin",
            name + "_foot"
        ]

        if not all(key in parts for key in keys):
            return parts

        hip = np.array([
            side * 0.034,
            0.40,
            0.0
        ])

        knee = np.array([
            side * 0.038,
            0.22,
            0.005
        ])

        knee_angle = max(0.0, -angle) * 0.9

        for suffix in ["_shin", "_foot"]:

            key = name + suffix

            parts[key] = self.rotate_x(
                parts[key],
                knee,
                knee_angle
            )

        for key in keys:

            parts[key] = self.rotate_x(
                parts[key],
                hip,
                angle
            )

            parts[key] = self.rotate_z(
                parts[key],
                hip,
                side_motion
            )

        return parts


    # ==========================
    # UPPER BODY TRANSFORM
    # ==========================

    def pose_upper_body(
        self,
        points,
        sway,
        pitch=0.0
    ):

        pivot = np.array([
            0.0, 0.40, 0.0
        ])

        points = self.rotate_z(
            points,
            pivot,
            sway
        )

        points = self.rotate_x(
            points,
            pivot,
            pitch
        )

        return points


    def apply_body_sway(
        self,
        parts,
        angle,
        pitch=0.0
    ):

        for name in ["head", "neck", "torso"]:

            parts[name] = self.pose_upper_body(
                parts[name],
                angle,
                pitch
            )

        return parts


    # ==========================
    # DRESS ANIMATION
    # ==========================

    def animate_dress(
        self,
        parts,
        dance_state,
        time
    ):

        dress = parts["dress"]

        phase = dance_state["phase"]
        sway = dance_state["dress_sway"]
        flare = dance_state["dress_flare"]

        weight = np.clip(
            (0.40 - dress[:, 1]) / 0.375,
            0.0,
            1.0
        )

        expansion = (
            1.0 + (flare - 1.0) * weight
        )

        dress[:, 0] *= expansion
        dress[:, 2] *= expansion

        dress[:, 0] += (
            np.sin(phase - weight * 2.0)
            * sway
            * weight
        )

        dress[:, 2] += (
            np.cos(phase - weight * 2.5)
            * sway
            * weight
        )

        twist = (
            np.sin(dance_state["spin"])
            * 0.45
            * weight
        )

        x = dress[:, 0].copy()
        z = dress[:, 2].copy()

        dress[:, 0] = (
            x * np.cos(twist)
            - z * np.sin(twist)
        )

        dress[:, 2] = (
            x * np.sin(twist)
            + z * np.cos(twist)
        )

        dress[:, 0] += (
            np.sin(time * 1.8 + weight * 4)
            * 0.004
            * weight
        )

        parts["dress"] = dress

        return parts


    # ==========================
    # FREE ARM CHOREOGRAPHY
    # ==========================

    def get_free_arm_target(
        self,
        character,
        side,
        partner_target,
        dance_state,
        body_sway,
        body_pitch
    ):

        shoulder, elbow, wrist = (
            self.get_arm_joints(character, side)
        )

        wrist = self.pose_upper_body(
            wrist.reshape(1, 3),
            body_sway,
            body_pitch
        )[0]

        lift = dance_state["hand_lift"]

        close = dance_state["close_hold"]

        free_target = wrist + np.array([
            side * 0.09,
            0.10,
            0.035
        ])

        free_weight = lift * 0.8

        if partner_target is None:
            close = 0.0

        total_weight = (
            close + free_weight * (1.0 - close)
        )

        if total_weight < 1e-6:

            return wrist, 0.0

        target = (
            free_target
            * free_weight
            * (1.0 - close)
        )

        if partner_target is not None:

            target += (
                np.asarray(partner_target) * close
            )

        target /= total_weight

        return target, total_weight


    # ==========================
    # ARM INVERSE KINEMATICS
    # ==========================

    def apply_dance_arm(
        self,
        parts,
        character,
        side,
        target,
        weight=1.0,
        body_sway=0.0,
        body_pitch=0.0
    ):

        name = "left" if side == -1 else "right"

        shoulder, elbow, wrist = (
            self.get_arm_joints(
                character, side
            )
        )

        joints = np.array([
            shoulder,
            elbow,
            wrist
        ])

        joints = self.pose_upper_body(
            joints,
            body_sway,
            body_pitch
        )

        shoulder, elbow, wrist = joints

        for suffix in [
            "_shoulder",
            "_upper_arm",
            "_forearm",
            "_hand"
        ]:

            key = name + suffix

            parts[key] = self.pose_upper_body(
                parts[key],
                body_sway,
                body_pitch
            )

        if target is None:

            return parts, wrist.astype("f4")

        weight = np.clip(
            weight, 0.0, 1.0
        )

        target = np.asarray(
            target, dtype=float
        )

        blended_target = (
            wrist * (1.0 - weight)
            + target * weight
        )

        new_elbow, new_wrist = (
            self.connection.solve_arm(
                shoulder,
                elbow,
                wrist,
                blended_target,
                bend_direction=(
                    side * 0.35,
                    -1.0,
                    0.0
                )
            )
        )

        key = name + "_upper_arm"

        parts[key] = (
            self.connection.transform_segment(
                parts[key],
                shoulder,
                elbow,
                shoulder,
                new_elbow
            )
        )

        for suffix in [
            "_forearm",
            "_hand"
        ]:

            key = name + suffix

            parts[key] = (
                self.connection.transform_segment(
                    parts[key],
                    elbow,
                    wrist,
                    new_elbow,
                    new_wrist
                )
            )

        return parts, new_wrist


    # ==========================
    # FEMALE DANCE
    # ==========================

    def dance_female(
        self,
        dance_state,
        time,
        right_target=None,
        left_target=None
    ):

        parts = self.copy_parts("female")

        body_sway = dance_state["female_sway"]

        body_pitch = dance_state.get(
            "female_pitch", 0.0
        )

        parts = self.apply_body_sway(
            parts,
            body_sway,
            body_pitch
        )

        head_pivot = self.pose_upper_body(
            np.array([[0.0, 0.585, 0.0]]),
            body_sway,
            body_pitch
        )[0]

        parts["head"] = self.rotate_x(
            parts["head"],
            head_pivot,
            dance_state["female_head"]
        )

        # Dance steps

        side_motion = (
            np.sin(dance_state["phase"] * 0.5)
            * 3.0
            * dance_state["strength"]
        )

        parts = self.animate_leg(
            parts,
            -1,
            -dance_state["right_leg"] * 0.75,
            side_motion
        )

        parts = self.animate_leg(
            parts,
            1,
            -dance_state["left_leg"] * 0.75,
            side_motion
        )

        # Flowing dress

        parts = self.animate_dress(
            parts,
            dance_state,
            time
        )

        # Connected right hand

        parts, right_hand = self.apply_dance_arm(
            parts,
            "female",
            1,
            right_target,
            weight=1.0,
            body_sway=body_sway,
            body_pitch=body_pitch
        )

        # Expressive left arm

        target, weight = self.get_free_arm_target(
            "female",
            -1,
            left_target,
            dance_state,
            body_sway,
            body_pitch
        )

        parts, left_hand = self.apply_dance_arm(
            parts,
            "female",
            -1,
            target,
            weight=weight,
            body_sway=body_sway,
            body_pitch=body_pitch
        )

        points = np.concatenate(
            list(parts.values())
        ).astype("f4")

        return points, {
            "right_hand": right_hand,
            "left_hand": left_hand
        }


    # ==========================
    # MALE DANCE
    # ==========================

    def dance_male(
        self,
        dance_state,
        time,
        left_target=None,
        right_target=None
    ):

        parts = self.copy_parts("male")

        body_sway = dance_state["male_sway"]

        body_pitch = dance_state.get(
            "male_pitch", 0.0
        )

        parts = self.apply_body_sway(
            parts,
            body_sway,
            body_pitch
        )

        head_pivot = self.pose_upper_body(
            np.array([[0.0, 0.645, 0.0]]),
            body_sway,
            body_pitch
        )[0]

        parts["head"] = self.rotate_x(
            parts["head"],
            head_pivot,
            dance_state["male_head"]
        )

        # Dynamic footwork

        side_motion = (
            -np.sin(dance_state["phase"] * 0.5)
            * 4.0
            * dance_state["strength"]
        )

        parts = self.animate_leg(
            parts,
            -1,
            dance_state["left_leg"],
            side_motion
        )

        parts = self.animate_leg(
            parts,
            1,
            dance_state["right_leg"],
            side_motion
        )

        # Connected left hand

        parts, left_hand = self.apply_dance_arm(
            parts,
            "male",
            -1,
            left_target,
            weight=1.0,
            body_sway=body_sway,
            body_pitch=body_pitch
        )

        # Supporting right arm

        target, weight = self.get_free_arm_target(
            "male",
            1,
            right_target,
            dance_state,
            body_sway,
            body_pitch
        )

        parts, right_hand = self.apply_dance_arm(
            parts,
            "male",
            1,
            target,
            weight=weight,
            body_sway=body_sway,
            body_pitch=body_pitch
        )

        points = np.concatenate(
            list(parts.values())
        ).astype("f4")

        return points, {
            "left_hand": left_hand,
            "right_hand": right_hand
        }
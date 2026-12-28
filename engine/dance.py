import numpy as np


class DanceEngine:

    def __init__(self):

        self.start = 45.0
        self.end = 62.0

        self.close_start = 45.5
        self.close_end = 48.5

        self.twirl_start = 53.0
        self.twirl_end = 56.2

        self.return_end = 57.5

        self.step_frequency = 0.78

    @staticmethod
    def smoothstep(value):

        value = np.clip(value, 0.0, 1.0)

        return value * value * (3.0 - 2.0 * value)

    def progress(self, time, start, end):

        return self.smoothstep(
            (time - start) / (end - start)
        )

    def envelope(self, time, start, peak, end):

        return (
            self.progress(time, start, peak)
            * (1.0 - self.progress(time, peak, end))
        )

    def get_state(
        self,
        time,
        energy=0.0,
        beat_phase=None
    ):

        elapsed = max(0.0, time - self.start)

        energy = np.clip(energy, 0.0, 1.0)

        entrance = self.progress(time, 45.0, 48.0)

        close = self.progress(
            time,
            self.close_start,
            self.close_end
        )

        ending = 1.0 - self.progress(
            time, 62.0, 69.0
        )

        strength = (
            entrance
            * ending
            * (0.85 + energy * 0.15)
        )

        # ==========================
        # MUSIC SYNCHRONIZATION
        # ==========================

        phase = (
            elapsed
            * 2.0
            * np.pi
            * self.step_frequency
        )

        if beat_phase is not None:
            phase = float(beat_phase)

        step = np.sin(phase)

        sway = np.sin(elapsed * 2.2)

        # ==========================
        # CHOREOGRAPHY PHASES
        # ==========================

        side_steps = self.envelope(
            time, 47.0, 49.5, 53.0
        )

        couple_turn = self.envelope(
            time, 49.0, 51.5, 53.0
        )

        reunion = self.envelope(
            time, 56.2, 57.8, 59.5
        )

        dip = self.envelope(
            time, 59.0, 60.0, 61.2
        )

        # ==========================
        # COUPLE ROTATION
        # ==========================

        orbit = (
            0.25 * self.progress(time, 45.0, 49.0)

            + 0.50 * self.progress(time, 49.0, 53.0)

            + 0.20 * self.progress(time, 57.0, 61.0)

            + sway * 0.08 * strength
        )

        # ==========================
        # ELEGANT TWIRL
        # ==========================

        twirl = self.progress(
            time,
            self.twirl_start,
            self.twirl_end
        )

        spin = 2.0 * np.pi * twirl

        spin_envelope = np.sin(np.pi * twirl)

        hand_lift = (
            self.progress(time, 52.2, 53.0)

            * (
                1.0 - self.progress(
                    time, 56.2, 57.5
                )
            )
        )

        # ==========================
        # COUPLE SPACING
        # ==========================

        radius = (
            0.13
            - 0.030 * close
            + 0.022 * hand_lift
            + 0.008 * couple_turn
        )

        # Compensate for main.py adjustment

        radius /= (
            1.0 - 0.28 * hand_lift
        )

        # ==========================
        # DYNAMIC SIDE STEPS
        # ==========================

        lateral = (
            0.018 * sway * strength

            + 0.045 * sway
            * side_steps * strength
        )

        forward = (
            np.cos(elapsed * 2.2)
            * 0.025
            * strength
            * (1.0 + reunion * 0.4)
        )

        center_x = (
            lateral * np.sin(orbit)
            + forward * np.cos(orbit)
        )

        center_z = (
            0.65
            - lateral * np.cos(orbit)
            + forward * np.sin(orbit)
        )

        female_x = (
            center_x - radius * np.cos(orbit)
        )

        female_z = (
            center_z - radius * np.sin(orbit)
        )

        male_x = (
            center_x + radius * np.cos(orbit)
        )

        male_z = (
            center_z + radius * np.sin(orbit)
        )

        # ==========================
        # CHARACTER ORIENTATION
        # ==========================

        female_angle = (
            -np.pi / 2
            - orbit
            + spin
        )

        male_angle = (
            np.pi / 2
            - orbit
        )

        # ==========================
        # EXPRESSIVE BODY MOTION
        # ==========================

        bob = (
            abs(step)
            * 0.004
            * strength
        )

        female_sway = (
            sway
            * (3.5 + side_steps * 2.5)
            * strength
        )

        male_sway = (
            -sway
            * (2.5 + side_steps * 1.5)
            * strength
        )

        female_head = (
            -2.0 + sway * 2.5 * strength
        ) * close

        male_head = (
            3.0 + sway * 2.0 * strength
        ) * close

        # ==========================
        # SOFT ROMANTIC DIP
        # ==========================

        female_pitch = -8.0 * dip

        male_pitch = 3.0 * dip

        # ==========================
        # FLOWING DRESS
        # ==========================

        dress_sway = (
            0.020 * strength
            + 0.025 * side_steps
            + 0.055 * spin_envelope
        )

        dress_flare = (
            1.0
            + 0.45 * spin_envelope
            + 0.08 * couple_turn
        )

        # ==========================
        # RHYTHMIC FOOTWORK
        # ==========================

        leg_amplitude = (
            6.0
            + 5.0 * side_steps
            + 2.0 * couple_turn
        )

        leg_amplitude *= (
            1.0
            - 0.55 * hand_lift
            - 0.30 * dip
        )

        left_leg = (
            step
            * leg_amplitude
            * strength
        )

        right_leg = (
            -step
            * leg_amplitude
            * strength
        )

        # ==========================
        # ROMANTIC CLOSE HOLD
        # ==========================

        close_hold = (
            close * (1.0 - hand_lift)
        )

        # ==========================
        # FINAL STATE
        # ==========================

        return {

            "female_x": float(female_x),
            "female_z": float(female_z),

            "male_x": float(male_x),
            "male_z": float(male_z),

            "female_angle": float(female_angle),
            "male_angle": float(male_angle),

            "female_bob": float(bob),
            "male_bob": float(bob),

            "female_sway": float(female_sway),
            "male_sway": float(male_sway),

            "female_head": float(female_head),
            "male_head": float(male_head),

            "female_pitch": float(female_pitch),
            "male_pitch": float(male_pitch),

            "left_leg": float(left_leg),
            "right_leg": float(right_leg),

            "dress_sway": float(dress_sway),
            "dress_flare": float(dress_flare),

            "hand_lift": float(hand_lift),
            "close_hold": float(close_hold),

            "spin": float(spin),
            "phase": float(phase),
            "orbit": float(orbit),

            "strength": float(strength)
        }
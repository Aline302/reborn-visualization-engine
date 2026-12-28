import numpy as np


class AdaptiveTimeline:

    def __init__(
        self,
        audio_engine,
        duration,
        story_end=70.0,
        demo=False
    ):

        self.audio_engine = audio_engine

        self.duration = min(
            float(duration),
            float(story_end)
        )

        if self.duration <= 0:

            raise ValueError(
                "Invalid audio duration"
            )

        self.story_end = float(story_end)

        self.demo = demo and self.duration >= story_end

        if self.demo:

            self.climax_time = 45.0

        else:

            self.climax_time = (
                self.detect_climax()
            )

        print("\n--- ADAPTIVE TIMELINE ---")

        print(
            f"Preview duration: {self.duration:.2f}s"
        )

        print(
            f"Meeting time: {self.climax_time:.2f}s"
        )

        print("------------------------")


    # ==========================
    # CLIMAX DETECTION
    # ==========================

    def detect_climax(self):

        if self.duration < 4.0:

            return self.duration * 0.65

        samples = np.linspace(
            0.0,
            self.duration * 0.99,
            max(3, int(self.duration * 4))
        )

        energies = np.array([

            self.audio_engine.get_features(
                float(time)
            )["energy"]

            for time in samples

        ], dtype=float)

        energies = np.nan_to_num(
            energies
        )

        if np.max(energies) < 1e-8:

            return self.duration * 0.65

        window = min(
            9, len(energies)
        )

        kernel = np.ones(window) / window

        smooth_energy = np.convolve(
            energies,
            kernel,
            mode="same"
        )

        rise = np.maximum(
            np.diff(
                smooth_energy,
                prepend=smooth_energy[0]
            ),
            0.0
        )

        score = (
            smooth_energy * 0.65
            + rise * 0.35
        )

        candidates = np.where(

            (samples >= self.duration * 0.48)

            &

            (samples <= self.duration * 0.75)

        )[0]

        if len(candidates) == 0:

            return self.duration * 0.65

        best_index = candidates[
            np.argmax(score[candidates])
        ]

        return float(
            samples[best_index]
        )


    # ==========================
    # MUSIC TIME TO STORY TIME
    # ==========================

    def get_story_time(self, music_time):

        if self.demo:

            return float(music_time)

        return float(

            np.interp(

                music_time,

                [
                    0.0,
                    self.climax_time,
                    self.duration
                ],

                [
                    0.0,
                    45.0,
                    self.story_end
                ]

            )

        )
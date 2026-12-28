import numpy as np
import librosa


class BeatSync:

    def __init__(
        self,
        music_path,
        beat_times=None
    ):

        self.fallback_frequency = 0.72

        if beat_times is None:
            beat_times = []

        self.beats = self.clean_beats(beat_times)

        # Analyze once if beats are not available

        if len(self.beats) < 2:

            print("Detecting dance beats...")

            y, sr = librosa.load(
                music_path,
                sr=22050,
                mono=True
            )

            _, beat_frames = librosa.beat.beat_track(
                y=y,
                sr=sr
            )

            self.beats = self.clean_beats(
                librosa.frames_to_time(
                    beat_frames,
                    sr=sr
                )
            )

        self.indices = np.arange(
            len(self.beats),
            dtype=float
        )

        self.beats_per_cycle = 4
        self.interval = 0.5

        if len(self.beats) >= 2:

            self.interval = float(
                np.median(np.diff(self.beats))
            )

            self.beats_per_cycle = min(
                [2, 4],
                key=lambda n: abs(
                    1.0 / (self.interval * n)
                    - self.fallback_frequency
                )
            )

            print("Beat synchronization ready!")

        else:

            print("Using fallback dance rhythm.")


    @staticmethod
    def clean_beats(values):

        beats = np.asarray(
            values, dtype=float
        ).reshape(-1)

        beats = beats[np.isfinite(beats)]

        return np.unique(beats[beats >= 0])


    def get_beat_position(self, time):

        if time < self.beats[0]:

            return (
                time - self.beats[0]
            ) / self.interval

        if time > self.beats[-1]:

            return (
                self.indices[-1]
                + (time - self.beats[-1])
                / self.interval
            )

        return np.interp(
            time,
            self.beats,
            self.indices
        )


    def get_phase(self, time, start=45.0):

        if len(self.beats) < 2:

            return (
                max(0.0, time - start)
                * 2.0
                * np.pi
                * self.fallback_frequency
            )

        position = self.get_beat_position(time)

        start_position = round(
            self.get_beat_position(start)
        )

        return (
            (position - start_position)
            * 2.0
            * np.pi
            / self.beats_per_cycle
        )
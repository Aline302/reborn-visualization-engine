import librosa
import numpy as np


class AudioEngine:

    def __init__(self, file_path):

        self.file_path = file_path
        self.hop_length = 512

        print("Loading audio...")

        self.audio, self.sr = librosa.load(
            file_path,
            sr=22050,
            mono=True
        )

        self.duration = librosa.get_duration(
            y=self.audio,
            sr=self.sr
        )

        print("Analyzing music...")

        self.analyze()

    @staticmethod
    def normalize(values):

        maximum = np.max(values)

        if maximum == 0:
            return values

        return values / maximum

    def analyze(self):

        tempo, beat_frames = librosa.beat.beat_track(
            y=self.audio,
            sr=self.sr,
            hop_length=self.hop_length
        )

        self.bpm = float(
            np.asarray(tempo).reshape(-1)[0]
        )

        self.beat_times = librosa.frames_to_time(
            beat_frames,
            sr=self.sr,
            hop_length=self.hop_length
        )

        rms = librosa.feature.rms(
            y=self.audio,
            hop_length=self.hop_length
        )[0]

        self.energy = self.normalize(rms)

        spectrum = np.abs(
            librosa.stft(
                self.audio,
                n_fft=2048,
                hop_length=self.hop_length
            )
        )

        frequencies = librosa.fft_frequencies(
            sr=self.sr,
            n_fft=2048
        )

        self.bass = self.normalize(
            spectrum[frequencies < 250].mean(axis=0)
        )

        self.mid = self.normalize(
            spectrum[
                (frequencies >= 250)
                & (frequencies < 4000)
            ].mean(axis=0)
        )

        self.treble = self.normalize(
            spectrum[
                frequencies >= 4000
            ].mean(axis=0)
        )

        print("Audio analysis complete!")

    def get_features(self, time):

        frame = int(
            time * self.sr / self.hop_length
        )

        frame = np.clip(
            frame, 0, len(self.energy) - 1
        )

        return {
            "energy": float(self.energy[frame]),
            "bass": float(self.bass[frame]),
            "mid": float(self.mid[frame]),
            "treble": float(self.treble[frame])
        }

    def summary(self):

        print("\n--- REBORN AUDIO ANALYSIS ---")
        print(f"Duration: {self.duration:.2f} seconds")
        print(f"Tempo: {self.bpm:.2f} BPM")
        print(f"Detected beats: {len(self.beat_times)}")
        print("-----------------------------")
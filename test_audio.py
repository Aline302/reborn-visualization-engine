from engine.audio import AudioEngine

audio = AudioEngine("assets/music/habibi.mp3")

audio.summary()

print("\nFeatures at 10 seconds:")
print(audio.get_features(10))
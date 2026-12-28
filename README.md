# REBORN — Music-Driven 3D Visualization Engine

REBORN is a real-time 3D audiovisual visualization
engine that transforms music into cinematic
particle-based environments and character animations.

## Visual Showcase

### Solitude
![Solitude](docs/images/solitude.png)

### Connection
![Dance](docs/images/dance.png)

### Rebirth
![Rebirth](docs/images/rebirth.png)

## Features

- Procedural 3D world generation
- Real-time GPU particle rendering
- Audio frequency and energy analysis
- Beat-synchronized character animation
- Adaptive cinematic timeline
- Inverse kinematics for character interaction
- Dynamic camera movements
- Audio-reactive lighting and flower blooming
- Cinematic bloom and particle effects
- HD video export and screenshot capture
- Custom audio file selection

## Technologies

- Python 3.12
- ModernGL
- OpenGL / GLSL
- Pygame
- NumPy
- Librosa
- ImageIO / FFmpeg

## Architecture

The project uses a modular architecture separating
audio analysis, world generation, animation,
camera control, visual effects and rendering.

## Installation

```bash
python -m venv .venv
```

On Windows:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Usage

```powershell
.\.venv\Scripts\python.exe launcher.py
```

Select a supported local audio file to launch
the visualization.

## Controls

- F12: Capture screenshot
- ESC: Exit

## Video export

```powershell
.\.venv\Scripts\python.exe main.py --music "song.mp3" --export
```

Export silent HD video at 30 FPS.

## Limitations

The engine adapts its predefined visual narrative
to musical features and detected beats.
It does not automatically interpret song lyrics.

Music files are not distributed with this repository.

## Author

Aline Charafeddine

Computer and Communication Engineering Student
Université Saint-Joseph de Beyrouth — ESIB

Personal Software Engineering & Creative Coding Project.
import tkinter as tk

from tkinter import filedialog
from pathlib import Path

import subprocess
import sys


ROOT = Path(__file__).resolve().parent

DEMO_PATH = ROOT / "assets/music/habibi.mp3"

selected_file = None


# ==============================
# WINDOW
# ==============================

window = tk.Tk()

window.title("REBORN")
window.geometry("650x480")
window.resizable(False, False)

window.configure(bg="#111218")


# ==============================
# COLORS
# ==============================

BACKGROUND = "#111218"
PANEL = "#1c1d25"
PINK = "#e7a8bd"
WHITE = "#f5f3f5"
MUTED = "#92929f"


# ==============================
# SELECT MUSIC
# ==============================

def select_music():

    global selected_file

    path = filedialog.askopenfilename(

        title="Select your music",

        filetypes=[
            ("Audio files", "*.mp3 *.wav *.ogg"),
            ("MP3", "*.mp3"),
            ("WAV", "*.wav"),
            ("OGG", "*.ogg")
        ]
    )

    if path:

        selected_file = Path(path)

        track_label.config(
            text=selected_file.name
        )

        status_label.config(
            text="Ready to generate your world"
        )

        launch_button.config(
            state=tk.NORMAL
        )


# ==============================
# DEMO MODE
# ==============================

def select_demo():

    global selected_file

    if DEMO_PATH.exists():

        selected_file = DEMO_PATH

        track_label.config(
            text="Habibi.mp3"
        )

        status_label.config(
            text="Demo track selected"
        )

        launch_button.config(
            state=tk.NORMAL
        )

    else:

        status_label.config(
            text="Demo audio file not found"
        )


# ==============================
# LAUNCH EXPERIENCE
# ==============================

def launch_experience():

    if selected_file is None:
        return

    if not selected_file.is_file():

        status_label.config(
            text="Audio file not found"
        )

        return

    try:

        process = subprocess.Popen(
            [
                sys.executable,
                str(ROOT / "main.py"),
                "--music",
                str(selected_file)
            ],
            cwd=str(ROOT)
        )

    except OSError as error:

        status_label.config(
            text=f"Launch failed: {error}"
        )

        return

    window.withdraw()

    def check_process():

        if process.poll() is None:

            window.after(
                500,
                check_process
            )

        else:

            window.deiconify()

            status_label.config(
                text=(
                    "Experience finished"
                    if process.returncode == 0
                    else "Rendering failed. Check terminal."
                )
            )

    check_process()


# ==============================
# HEADER
# ==============================

title = tk.Label(
    window,
    text="R E B O R N",
    font=("Segoe UI", 34, "bold"),
    bg=BACKGROUND,
    fg=WHITE
)

title.pack(pady=(35, 0))

subtitle = tk.Label(
    window,
    text="Where music becomes a world.",
    font=("Segoe UI", 11),
    bg=BACKGROUND,
    fg=MUTED
)

subtitle.pack(pady=(5, 25))


# ==============================
# MUSIC PANEL
# ==============================

panel = tk.Frame(
    window,
    bg=PANEL
)

panel.pack(
    padx=55,
    fill="x"
)

tk.Label(
    panel,
    text="Select your music",
    font=("Segoe UI", 17, "bold"),
    bg=PANEL,
    fg=WHITE
).pack(pady=(20, 5))

tk.Label(
    panel,
    text="MP3  /  WAV  /  OGG",
    font=("Segoe UI", 10),
    bg=PANEL,
    fg=MUTED
).pack()

browse_button = tk.Button(
    panel,
    text="Browse audio files",
    command=select_music,
    bg="#30303a",
    fg=WHITE,
    activebackground="#454552",
    activeforeground=WHITE,
    relief="flat",
    font=("Segoe UI", 11),
    cursor="hand2",
    padx=20,
    pady=8
)

browse_button.pack(
    pady=18
)

track_label = tk.Label(
    window,
    text="No track selected",
    font=("Segoe UI", 12),
    bg=BACKGROUND,
    fg=WHITE,
    wraplength=540
)

track_label.pack(
    pady=(18, 6)
)


# ==============================
# ACTIONS
# ==============================

demo_button = tk.Button(
    window,
    text="Use Habibi demo",
    command=select_demo,
    bg=BACKGROUND,
    fg=PINK,
    activebackground=BACKGROUND,
    activeforeground=WHITE,
    relief="flat",
    font=("Segoe UI", 10),
    cursor="hand2"
)

demo_button.pack()

launch_button = tk.Button(
    window,
    text="Launch experience",
    command=launch_experience,
    bg=PINK,
    fg=BACKGROUND,
    activebackground="#ffd2e2",
    relief="flat",
    font=("Segoe UI", 13, "bold"),
    cursor="hand2",
    state=tk.DISABLED,
    padx=40,
    pady=10
)

launch_button.pack(
    pady=(12, 5)
)

status_label = tk.Label(
    window,
    text="Choose an audio file to begin",
    font=("Segoe UI", 9),
    bg=BACKGROUND,
    fg=MUTED
)

status_label.pack(pady=5)

window.mainloop()
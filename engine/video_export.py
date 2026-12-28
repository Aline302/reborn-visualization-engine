from datetime import datetime
from pathlib import Path

import numpy as np


class VideoExporter:

    def __init__(
        self,
        ctx,
        width,
        height,
        fps=30
    ):

        try:

            import imageio.v2 as imageio

        except ImportError as exc:

            raise RuntimeError(
                "Install imageio and imageio-ffmpeg "
                "before using --export."
            ) from exc

        self.imageio = imageio

        self.ctx = ctx

        self.width = width
        self.height = height

        self.fps = fps

        self.frame_count = 0

        self.writer = None


        # ==========================
        # OUTPUT DIRECTORY
        # ==========================

        output_dir = Path("exports")

        output_dir.mkdir(
            exist_ok=True
        )

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        self.path = output_dir / (
            f"reborn_{timestamp}.mp4"
        )


    # ==========================
    # FIXED FRAME TIMING
    # ==========================

    @property
    def time(self):

        return (
            self.frame_count / self.fps
        )


    # ==========================
    # CAPTURE FRAME
    # ==========================

    def capture(self):

        pixels = self.ctx.screen.read(

            components=3,

            alignment=1

        )

        frame = np.frombuffer(

            pixels,

            dtype=np.uint8

        ).reshape(

            self.height,

            self.width,

            3

        )[::-1].copy()


        # ==========================
        # VIDEO WRITER
        # ==========================

        if self.writer is None:

            self.writer = self.imageio.get_writer(

                str(self.path),

                format="FFMPEG",

                fps=self.fps,

                codec="libx264",

                quality=8,

                pixelformat="yuv420p",

                macro_block_size=1

            )

        self.writer.append_data(frame)

        self.frame_count += 1

        if self.frame_count % (self.fps * 5) == 0:

            print(
                f"Exported {self.time:.1f}s of video"
            )


    # ==========================
    # FINALIZE VIDEO
    # ==========================

    def close(self):

        if self.writer is not None:

            self.writer.close()

            self.writer = None

            print(
                f"Video saved: {self.path.resolve()}"
            )
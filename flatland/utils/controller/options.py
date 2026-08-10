"""User-facing knobs for an evaluation run."""

from dataclasses import dataclass
from typing import Optional

__all__ = ["VisualiserOptions"]


@dataclass
class VisualiserOptions:
    """How to display an evaluation run. Defaults mirror ``flatland demo``.

    Pass an instance as ``evaluator(..., visualizer=VisualiserOptions(...))``;
    ``visualizer=True`` is shorthand for ``VisualiserOptions()`` and
    ``visualizer=False`` disables rendering entirely.
    """

    #: Seconds to pause after each timestep so the run is watchable.
    #: 0 runs at full speed.
    delay: float = 0.3
    #: Do not open a native window; print a URL and serve to a browser instead.
    #: Use on a machine with no display.
    headless: bool = False
    #: Hold the first frame until a viewer connects, so the run is seen from
    #: timestep 0. False starts immediately.
    wait: bool = True
    #: Address and port to serve on. Defaults: localhost, and the first free
    #: port from 8080 up.
    host: Optional[str] = None
    port: Optional[int] = None
    #: Pixels per grid cell. Default: scale the grid to fit the canvas.
    cell_size: Optional[int] = None
    #: Canvas size in pixels; the grid is scaled to fit. Defaults to the
    #: renderer's own choice (1600x1600 for the web renderer).
    screen_width: Optional[int] = None
    screen_height: Optional[int] = None
    #: Cap on frames streamed per second.
    max_fps: int = 30
    #: Stream frames as "jpeg" (fast) or "png" (lossless), and the JPEG
    #: quality (1-95).
    image_format: str = "jpeg"
    quality: int = 90
    #: Overlay agent IDs and targets on the rendering.
    show_debug: bool = True
    #: Closing the native window ends the whole process. Set False if the
    #: evaluation must keep running after the window is closed.
    exit_on_close: bool = True

    def describe(self) -> str:
        """One line for the setup banner."""
        where = "browser (headless)" if self.headless else "native window"
        pace = "full speed" if not self.delay else "{}s per timestep".format(self.delay)
        return "{}, {}".format(where, pace)

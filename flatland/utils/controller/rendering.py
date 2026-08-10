"""The live view of a running episode.

One view is shown at a time and it outlives the test case that opened it on
purpose: it is retired when the *next* test case starts, so the last test's
view is still up while the harness waits for the user to finish looking at it.
"""

import time
from typing import TYPE_CHECKING, Optional

from .options import VisualiserOptions

if TYPE_CHECKING:
    from flatland.envs.rail_env import RailEnv
    from flatland.utils.rendertools import RenderTool

__all__ = ["Renderer"]


class Renderer:
    """Wraps the render tool so the evaluator does not have to.

    Off by default: with no :class:`VisualiserOptions`, every method here does
    nothing and the render tool is never even imported.
    """

    def __init__(self, options: Optional[VisualiserOptions]):
        self.options = options
        self._tool: Optional["RenderTool"] = None

    @property
    def enabled(self) -> bool:
        return self.options is not None

    def attach(self, env: "RailEnv") -> None:
        """Show ``env``, replacing whatever was on screen before it."""
        if self.options is None:
            return
        from flatland.utils.rendertools import RenderTool

        # Retire the previous test case's view first, so this one takes its
        # place in the single shared window rather than stacking under it. The
        # window itself is opened once per process and lives for the whole run.
        if self._tool is not None:
            self._tool.close_window()

        options = self.options
        self._tool = RenderTool(
            env,
            show_debug=options.show_debug,
            screen_width=options.screen_width,
            screen_height=options.screen_height,
            cell_size=options.cell_size,
            host=options.host,
            port=options.port,
            native=not options.headless,
            wait_for_client=options.wait,
            exit_on_close=options.exit_on_close,
            image_format=options.image_format,
            quality=options.quality,
            max_fps=options.max_fps,
        )
        self.draw()

    def draw(self) -> None:
        """Render the current state, then pause so the run stays watchable."""
        if self._tool is None or self.options is None:
            return
        self._tool.render_env(
            show=True, show_observations=False, show_predictions=False
        )
        if self.options.delay:
            time.sleep(self.options.delay)

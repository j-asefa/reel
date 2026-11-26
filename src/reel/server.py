"""The MCP server: a thin layer over ``reel.runs``. Start it with ``reel-mcp`` (stdio)."""
from __future__ import annotations

from typing import Optional

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from . import runs, shapes as S
from .index import Index

INSTRUCTIONS = """reel shows training and fine-tuning runs recorded with circuitreel.watch.
Register a run directory once with register_run, then use its run_id everywhere.
Start with run_status. findings says what the trainer was actually fed and whether the loss grades the right tokens:
read it before interpreting loss or probe results. series returns the numbers the trainer logged.
Replies never contain training text. A null field means it was not recorded, not that it is zero."""


def _told(fn):
    """A ``ReelError`` is something the caller can act on, so the model is shown its message; anything else is a
    crash and stays in the server's log."""
    import functools

    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except runs.ReelError as e:
            raise ToolError(str(e)) from e
    return wrapped


def build(index: Optional[Index] = None) -> MCPServer:
    index = index or Index()
    mcp = MCPServer("reel", instructions=INSTRUCTIONS)

    @mcp.tool()
    @_told
    def list_runs(state: Optional[str] = None) -> S.RunList:
        """The runs registered on this machine, with name, kind, state and step. ``state`` filters by the run's own
        record: running, finished or aborted. A run that crashed stays "running" in its record."""
        return runs.list_runs(index, state)

    @mcp.tool()
    @_told
    def register_run(path: str, name: Optional[str] = None, rental: Optional[S.Rental] = None,
                     stall_after_s: float = 600.0) -> S.Registered:
        """Add a circuitreel run directory (the folder given to circuitreel.watch) and get its run_id. Safe to call
        again: the same directory gives the same id. Optionally link the rented machine it trains on. A Trainer
        output folder that was never recorded with watch is refused."""
        return runs.register_run(index, path, name, rental.model_dump() if rental else None, stall_after_s)

    @mcp.tool()
    @_told
    def run_status(run_id: str) -> S.RunStatus:
        """Where a run is: training state, step and loss, the newest snapshot, how many input checks fired, and what
        the last finished probe found (accuracy per probe group at the newest probed step, and the chat retention
        count). probe_in_progress, when present, is a probe still running or one that stopped partway."""
        return runs.run_status(index, run_id)

    @mcp.tool()
    @_told
    def findings(run_id: str) -> S.Findings:
        """The input checks: warnings and notes about what the trainer was fed (for example the loss grading the
        prompt, or no end token being trained), each with its evidence as counts, plus the rules that could not be
        applied and why. No rule firing is not a statement that the inputs are right."""
        return runs.findings(index, run_id)

    @mcp.tool()
    @_told
    def series(run_id: str, names: list[str], from_step: Optional[int] = None, to_step: Optional[int] = None,
               max_points: int = 200) -> S.Series:
        """Numbers the trainer logged over steps, by its own names (loss, learning_rate, grad_norm, eval_loss, ...),
        thinned to at most max_points per name. available_names in the reply lists what this run logged."""
        return runs.series(index, run_id, names, from_step, to_step, max_points)

    return mcp


def main() -> None:
    build().run()


if __name__ == "__main__":
    main()

"""Kaimei Training: live monitoring of model training.

::

    import kaimei

    run = kaimei.init(project="credit-risk", config={"lr": 3e-4})   # sync="live" | "after" | "offline"
    kaimei.autolog()                                                # hooks every supported framework
    for epoch in range(30):
        for batch in loader:
            loss = train_step(batch)
            run.log({"train/loss": loss})                           # a GPU tensor is fine: no device sync here
        run.log({"val/loss": val_loss}, epoch=epoch)
        if run.stop_requested:                                      # Stop pressed in the dashboard
            break
    run.finish()

Everything is written to a local journal first (``./kaimei-runs/<run id>/``), so a run that loses its network keeps
training and catches up; ``kaimei sync`` uploads offline runs and anything left behind. Framework imports stay lazy:
``import kaimei`` loads none of this until it is used.
"""

from .adapters import autolog
from .media import Image, RawFile, Table, Text
from .run import Config, Run, Summary, current_run, finish, init, log
from .sweeps import sweep, sweep_agent

__all__ = [
    "Config",
    "Image",
    "RawFile",
    "Run",
    "Summary",
    "Table",
    "Text",
    "sweep_agent",
    "autolog",
    "current_run",
    "finish",
    "init",
    "log",
    "sweep",
]

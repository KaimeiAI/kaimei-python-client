"""Sweeps: ``kaimei.sweep(config)`` makes a hyperparameter search, ``kaimei.sweep_agent(sweep_id, function)`` runs its trials.

::

    import kaimei

    sweep_id = kaimei.sweep(
        {
            "method": "bayes",                                   # grid | random | bayes
            "metric": {"name": "val/loss", "goal": "minimize"},
            "parameters": {
                "lr": {"min": 1e-5, "max": 1e-1, "distribution": "log_uniform_values"},
                "layers": {"values": [2, 3, 4]},
            },
        },
        project="credit-risk",
    )

    def train():
        run = kaimei.init()                                      # this trial's run: run.config holds its values
        for epoch in range(10):
            run.log({"val/loss": fit_one_epoch(run.config["lr"], run.config["layers"])})

    kaimei.sweep_agent(sweep_id, train, count=20)

The configuration is W&B's, so a W&B sweep moves as it is (``kaimei.compat.wandb.sweep`` and ``agent`` map here).
Kaimei suggests each trial's values; the trials are ordinary runs, linked to the sweep with ``sweep=``. Like the rest
of training, nothing here stops a script when Kaimei can't be reached: it says so once and carries on.
"""

from __future__ import annotations

import os
import threading
from typing import TYPE_CHECKING, Any, Callable, Dict, Mapping, Optional

from ._util import log, warn_once

if TYPE_CHECKING:
    from ..client import Kaimei
    from .run import Run

_state = threading.Lock()
_pending: Optional["Trial"] = None


class Trial:
    """One trial an agent is running: the values Kaimei handed out, and the run ``kaimei.init`` made for it."""

    def __init__(self, sweep_id: str, number: Optional[int], params: Dict[str, Any], project: Optional[str]) -> None:
        self.sweep_id = sweep_id
        self.number = number
        self.params = params
        self.project = project
        self.run: Optional["Run"] = None


def take_pending() -> Optional[Trial]:
    """The trial an agent is running, for the first ``kaimei.init`` its function calls (once)."""
    global _pending
    with _state:
        found, _pending = _pending, None
    return found


def _client(client: Optional["Kaimei"], api_key: Optional[str], base_url: Optional[str]) -> Optional["Kaimei"]:
    if client is None:
        from ..client import Kaimei

        client = Kaimei(api_key=api_key, base_url=base_url)
    if not client._transport.api_key:
        warn_once(
            "sweep-no-key", "Kaimei: no API key (set KAIMEI_API_KEY or run `kaimei login`), so sweeps do nothing here."
        )
        return None
    return client


def _no_sweeps(client: "Kaimei") -> None:
    warn_once(
        "sweep-no-route",
        "Kaimei: this Kaimei API (%s) has no sweeps yet; update it to run sweeps. Nothing else is affected.",
        client.base_url,
    )


def sweep(
    sweep: Mapping[str, Any],
    project: Optional[str] = None,
    *,
    client: Optional["Kaimei"] = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
) -> Optional[str]:
    """Create a sweep from W&B's sweep configuration (``method``, ``parameters``, ``metric``, ``run_cap``, ``name``)
    and return its id. A configuration Kaimei refuses raises (with what is wrong); when Kaimei can't be reached, has
    no sweeps yet or has no key, this says so once and returns None (and :func:`agent` given None runs nothing)."""
    from ..errors import KaimeiError, NotFoundError

    config = dict(sweep)
    api = _client(client, api_key, base_url)
    if api is None:
        return None
    project = project or config.pop("project", None) or os.environ.get("KAIMEI_PROJECT") or None
    try:
        made = api.sweeps.create(config, project=project)
    except NotFoundError:
        _no_sweeps(api)
        return None
    except KaimeiError as exc:
        if exc.status_code in (400, 422):
            raise
        log.warning("Kaimei: couldn't create the sweep (%s); kaimei.sweep returns None.", exc)
        return None
    return str(made["id"])


def sweep_agent(
    sweep_id: Optional[str],
    function: Optional[Callable[[], Any]] = None,
    count: Optional[int] = None,
    project: Optional[str] = None,
    *,
    client: Optional["Kaimei"] = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
) -> int:
    """Run ``function`` once for each trial of the sweep, at most ``count`` times, until the sweep is done (its grid
    tried, its ``run_cap`` reached, stopped). ``function`` calls ``kaimei.init()``, which makes the trial's run:
    its config holds the trial's values and it is linked to the sweep. A run left open is finished when ``function``
    returns; one whose ``function`` raised is finished ``failed``, and the agent goes on to the next trial (as W&B's
    does). Returns how many trials ran."""
    if function is None:
        raise TypeError("kaimei.sweep_agent runs a function for each trial: kaimei.sweep_agent(sweep_id, train, count=10).")
    if not sweep_id:
        warn_once("agent-no-sweep", "Kaimei: kaimei.sweep_agent was given no sweep, so it runs nothing.")
        return 0
    api = _client(client, api_key, base_url)
    if api is None:
        return 0
    from ..errors import KaimeiError

    if project is None:
        try:
            found = api.sweeps.retrieve(sweep_id)
            project = (found.get("project") or {}).get("slug")
        except KaimeiError:
            pass  # the next trial's request says what is wrong
    ran = 0
    while count is None or ran < count:
        trial = _next(api, sweep_id)
        if trial is None:
            break
        _run(Trial(sweep_id, trial.get("trial"), dict(trial.get("params") or {}), project), function)
        ran += 1
    return ran


def _next(api: "Kaimei", sweep_id: str) -> Optional[Dict[str, Any]]:
    from ..errors import KaimeiError, NotFoundError

    try:
        found = api.sweeps.next(sweep_id)
    except NotFoundError as exc:
        if exc.code == "sweep_not_found":
            log.warning("Kaimei: there's no sweep %s in this workspace; kaimei.sweep_agent stops.", sweep_id)
        else:
            _no_sweeps(api)
        return None
    except KaimeiError as exc:
        log.warning("Kaimei: couldn't get sweep %s's next trial (%s); kaimei.sweep_agent stops.", sweep_id, exc)
        return None
    return found.to_dict() if found is not None else None


def _run(trial: Trial, function: Callable[[], Any]) -> None:
    global _pending
    from .run import exit_info

    with _state:
        _pending = trial
    try:
        function()
    except Exception as exc:  # noqa: BLE001 - one trial failing doesn't end the sweep
        log.warning("Kaimei: trial %s of sweep %s failed: %r", trial.number, trial.sweep_id, exc, exc_info=True)
        if trial.run is not None and not trial.run.finished:
            trial.run.finish("failed", _exit=exit_info(type(exc), exc, exc.__traceback__))
    finally:
        with _state:
            unused = _pending is trial
            if unused:
                _pending = None
    if unused:
        warn_once(
            "agent-no-init",
            "Kaimei: kaimei.sweep_agent's function didn't call kaimei.init(), so its trials record nothing; call it first "
            "thing in the function.",
        )
    if trial.run is not None and not trial.run.finished:
        trial.run.finish()

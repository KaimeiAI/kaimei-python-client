"""scipy.optimize: ``callback=run.scipy_callback()``.

::

    run = kaimei.init(project="calibration")
    result = scipy.optimize.minimize(loss, x0, jac=grad, callback=run.scipy_callback())

Each iteration logs the objective as ``train/loss``, the gradient norm as ``opt/grad_norm`` (when the method hands
the callback its gradient, as trust-constr does) and the size of the step as ``opt/step_size``, and moves the run's
step. Methods that hand the callback only the point (TNC, SLSQP, COBYLA) get the objective when you pass ``fun=``.
A stop asked for in the dashboard ends the optimization (SciPy 1.11 and later, through ``StopIteration``).
"""

from __future__ import annotations

import inspect
import math
from typing import Any, Callable, Dict, Optional

DRIVER = "scipy"


def _norm(values: Any) -> Optional[float]:
    try:
        import numpy as np

        return float(np.linalg.norm(np.asarray(values, dtype=float).ravel()))
    except Exception:  # noqa: BLE001
        try:
            return math.sqrt(sum(float(v) ** 2 for v in values))
        except Exception:  # noqa: BLE001
            return None


class ScipyCallback:
    """A callback for ``scipy.optimize`` that logs each iteration into a run."""

    def __init__(self, run: Any, fun: Optional[Callable[..., Any]] = None, every: int = 1) -> None:
        self.run = run
        self.fun = fun
        self.every = max(1, int(every))
        self.iterations = 0
        self._previous: Any = None
        # SciPy passes the full OptimizeResult only to a callback whose one parameter is called
        # ``intermediate_result``; older SciPy passes the point (and for trust-constr a state), which *rest takes.
        self.__signature__ = inspect.Signature(
            [inspect.Parameter("intermediate_result", inspect.Parameter.POSITIONAL_OR_KEYWORD)]
        )

    def __call__(self, intermediate_result: Any, *rest: Any) -> None:
        full = hasattr(intermediate_result, "fun") and hasattr(intermediate_result, "x")
        point = intermediate_result.x if full else intermediate_result
        self.iterations += 1
        run = self.run
        if run is not None and self.iterations % self.every == 0:
            try:
                values: Dict[str, Any] = {}
                objective = intermediate_result.fun if full else None
                if objective is None and self.fun is not None:
                    objective = self.fun(point)
                if objective is not None:
                    values["train/loss"] = float(objective)
                gradient = None
                if full:
                    gradient = getattr(intermediate_result, "jac", None)
                    if gradient is None:
                        gradient = getattr(intermediate_result, "grad", None)
                if gradient is not None:
                    norm = _norm(gradient)
                    if norm is not None:
                        values["opt/grad_norm"] = norm
                if self._previous is not None:
                    try:
                        import numpy as np

                        size = _norm(np.asarray(point, dtype=float) - self._previous)
                    except Exception:  # noqa: BLE001
                        size = None
                    if size is not None:
                        values["opt/step_size"] = size
                try:
                    import numpy as np

                    self._previous = np.array(point, dtype=float, copy=True)
                except Exception:  # noqa: BLE001
                    self._previous = None
                step = run.step
                run._log_internal(values, step=step)
                run._advance_step(step + 1, driver=DRIVER)
            except Exception:  # noqa: BLE001
                pass
        if full and run is not None and run.stop_requested:
            raise StopIteration


__all__ = ["ScipyCallback"]

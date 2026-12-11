"""Stable-Baselines3: ``KaimeiCallback``.

::

    from kaimei.train.adapters.sb3 import KaimeiCallback

    model = PPO("MlpPolicy", "CartPole-v1")
    model.learn(100_000, callback=KaimeiCallback())

``kaimei.autolog()`` adds it to every ``learn``. Whatever SB3 records (``rollout/ep_rew_mean``,
``rollout/ep_len_mean``, ``train/loss``, ``train/policy_gradient_loss``, ``train/value_loss``,
``train/entropy_loss``, ``train/approx_kl``, ``time/fps`` and the rest) is logged at the number of environment steps
taken, which is the run's step. The policy network becomes the module tree, and ``learn``'s ``total_timesteps`` the
run's expected length (unless you gave one). A stop asked for in the dashboard ends ``learn`` at the next step.
"""

from __future__ import annotations

from typing import Any, Dict

from . import Patches, end_run, ensure_run, numeric, with_argument

_patches = Patches()
_built: Dict[str, Any] = {}
DRIVER = "stable-baselines3"
_GOALS = {"rollout/ep_rew_mean": "max", "eval/mean_reward": "max", "rollout/ep_len_mean": "none"}


def classes() -> Dict[str, Any]:
    if _built:
        return _built
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.logger import KVWriter

    class KaimeiWriter(KVWriter):  # type: ignore[misc, valid-type]
        def __init__(self, callback: Any) -> None:
            self.callback = callback

        def write(self, key_values: Dict[str, Any], key_excluded: Dict[str, Any], step: int = 0) -> None:
            run = self.callback._run
            if run is None:
                return
            values = {key: value for key, value in key_values.items() if numeric(value)}
            if values:
                run._log_internal(values, step=int(step))

        def close(self) -> None:
            pass

    class KaimeiCallback(BaseCallback):  # type: ignore[misc, valid-type]
        """Everything SB3 records, at each environment step count, into a Kaimei run."""

        def __init__(self, run: Any = None, verbose: int = 0, **run_options: Any) -> None:
            super().__init__(verbose)
            self._run = run
            self._owned = False
            self._options = run_options
            self._writer: Any = None

        def _on_training_start(self) -> None:
            if self._run is None or self._run.finished:
                self._run, self._owned = ensure_run("stable-baselines3", **self._options)
            run = self._run
            if run is None:
                return
            run._advance_step(int(self.num_timesteps), driver=DRIVER)
            # The environment steps learn() was asked for are the run's expected length (they are its steps), unless
            # it was given one: counted from the model's first step when learn() goes on from an earlier one.
            asked = (self.locals or {}).get("total_timesteps") or getattr(self.model, "_total_timesteps", None)
            run._expect_steps(asked or 0)
            run._patch({"environment": {"framework": "stable-baselines3"}})
            config: Dict[str, Any] = {"algorithm": type(self.model).__name__}
            for name, value in vars(self.model).items():
                if not name.startswith("_") and isinstance(value, (int, float, str, bool)):
                    config[name] = value
            run.config.update(config)
            policy = getattr(self.model, "policy", None)
            if policy is not None:
                run.watch(policy)
            for key, goal in _GOALS.items():
                run.define(key, goal=goal)
            self._writer = KaimeiWriter(self)
            try:
                self.model.logger.output_formats.append(self._writer)
            except Exception:  # noqa: BLE001
                self._writer = None

        def _on_step(self) -> bool:
            run = self._run
            if run is None:
                return True
            run._advance_step(int(self.num_timesteps), driver=DRIVER)
            return not run.stop_requested

        def _on_training_end(self) -> None:
            if self._writer is not None:
                try:
                    self.model.logger.output_formats.remove(self._writer)
                except Exception:  # noqa: BLE001
                    pass
                self._writer = None
            run = self._run
            if run is not None:
                run._release_driver(DRIVER)
                if self._owned:
                    end_run(run, True)
                    self._owned = False
                    self._run = None

    _built.update(KaimeiCallback=KaimeiCallback, KaimeiWriter=KaimeiWriter)
    return _built


def enable(module: str) -> None:
    from stable_baselines3.common.callbacks import BaseCallback, ConvertCallback
    from stable_baselines3.common.off_policy_algorithm import OffPolicyAlgorithm
    from stable_baselines3.common.on_policy_algorithm import OnPolicyAlgorithm

    callback = classes()["KaimeiCallback"]

    def make(original: Any) -> Any:
        def learn(self: Any, *args: Any, **kwargs: Any) -> Any:
            run, owned = ensure_run("stable-baselines3")
            ours = callback(run=run)

            def add(given: Any) -> Any:
                if given is None:
                    return ours
                items = list(given) if isinstance(given, list) else [given]
                if any(isinstance(item, callback) for item in items):
                    return given
                items = [item if isinstance(item, BaseCallback) else ConvertCallback(item) for item in items]
                return items + [ours]

            call_args, call_kwargs = (self, *args), kwargs
            try:
                call_args, call_kwargs = with_argument(original, call_args, kwargs, "callback", add)
            except Exception:  # noqa: BLE001
                pass
            try:
                result = original(*call_args, **call_kwargs)
            except BaseException as exc:
                end_run(run, owned, exc)
                raise
            end_run(run, owned)
            return result

        return learn

    # PPO, A2C, DQN, SAC, … all train through one of these two (their own learn calls super().learn).
    _patches.wrap(OnPolicyAlgorithm, "learn", make)
    _patches.wrap(OffPolicyAlgorithm, "learn", make)


def disable() -> None:
    _patches.restore()


def __getattr__(name: str) -> Any:
    if name in ("KaimeiCallback", "KaimeiWriter"):
        return classes()[name]
    raise AttributeError(name)


__all__ = ["classes", "disable", "enable"]

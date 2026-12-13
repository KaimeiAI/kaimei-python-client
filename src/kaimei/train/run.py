"""A training run: ``kaimei.init(...)`` returns a :class:`Run`.

``log`` only appends to an in-memory buffer (it never touches the disk, the network or a device). A journal thread
writes every run's buffer to its journal each second, reading tensor values there; the uploader sends the journal
on. ``sync="live"`` uploads as it goes, ``"after"`` when the run ends, ``"offline"`` never (``kaimei sync`` does).
"""

from __future__ import annotations

import atexit
import hashlib
import math
import os
import re
import socket
import sys
import threading
import time
import traceback
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Mapping,
    MutableMapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

from .._objects import APIObject
from . import uploader as _uploads
from ._mask import mask_config, scrub_text
from ._util import (
    DETAIL_LEVELS,
    EVENT_KINDS,
    GOALS,
    RUN_ID_RE,
    RUN_STATUSES,
    SEVERITIES,
    SYNC_MODES,
    FileLock,
    api_base_url,
    default_goal,
    iso,
    journal_root,
    json_safe,
    new_run_id,
    new_writer_id,
    now_ms,
    read_json,
    run_url,
    warn_once,
)
from ._util import (
    log as logger,
)
from ._values import Deferred, classify, distribution, flatten, resolve_many
from .capture import console as _console
from .capture import environment as _environment
from .capture.hardware import INTERVAL as HARDWARE_INTERVAL
from .capture.hardware import Sampler
from .capture.module_tree import module_tree
from .checkpoints import UPLOADS as CHECKPOINT_UPLOADS
from .checkpoints import Checkpoint, metrics_at
from .health import Health
from .journal import (
    FILES_DIR,
    T_ARTIFACT,
    T_ARTIFACT_USE,
    T_CHECKPOINT,
    T_FILE,
    T_FINISH,
    T_ITEMS,
    T_LANDSCAPE,
    T_PATCH,
    T_PROBE_RESULTS,
    T_PROBE_SET,
    T_SCALARS,
    JournalReader,
    JournalWriter,
    decode_scalars,
    dists_record,
    is_journal,
    json_record,
    matrix_record,
    read_manifest,
    scalars_record,
    write_manifest,
)
from .media import MAX_FILE_BYTES, MAX_OBJECT_BYTES, RawFile
from .probes import Probe, ProbeInputs
from .uploader import LIVE_POINTS, Listener, Progress, Uploader

if TYPE_CHECKING:
    from ..client import Kaimei

#: Items waiting for the journal thread at most; past this ``log`` drops points (and says so once).
MAX_PENDING = 2_000_000
#: Points in one journal record (so a live batch of 1,000 points is whole records).
RECORD_POINTS = 1000
FLUSH_SECONDS = 1.0
FSYNC_SECONDS = 10.0
LOCK_TOUCH_SECONDS = 5.0

_FRAMEWORKS = (
    ("lightning", "lightning"),
    ("pytorch_lightning", "lightning"),
    ("transformers", "transformers"),
    ("keras", "keras"),
    ("tensorflow", "keras"),
    ("jax", "jax"),
    ("xgboost", "xgboost"),
    ("lightgbm", "lightgbm"),
    ("catboost", "catboost"),
    ("torch", "pytorch"),
    ("sklearn", "sklearn"),
)

#: Every health check's id (contract §6); the client runs five of them itself (``kaimei.train.health.MIRRORED``).
DETECTOR_IDS = (
    "non_finite", "divergence", "loss_spike", "overfitting", "generalization_gap", "not_learning", "plateau",
    "oscillation", "lr_too_low", "exploding_gradients", "vanishing_gradients", "clipping_saturated",
    "update_ratio_band", "frozen_parameters", "dead_units", "saturated_activations", "weight_norm_runaway",
    "attention_collapse", "prediction_collapse", "overconfidence", "possible_leakage", "mislabeled_examples",
    "forgetting", "loss_scale_collapse", "dataloader_bottleneck", "memory_pressure", "throughput_drop",
    "edge_of_stability", "stalled_run", "best_stop",
)

_state = threading.RLock()
_current: Optional["Run"] = None
_local = threading.local()
_open_runs: List["Run"] = []
_last_exception: Optional[Tuple[Any, Any, Any]] = None
_hooks_installed = False


class Config(MutableMapping[str, Any]):
    """The run's config. Setting a key (``run.config["lr"] = 3e-4``, ``run.config.lr = 3e-4`` or
    ``run.config.update({...})``) updates it in Kaimei too; text under secret-looking keys is masked first."""

    def __init__(self, run: "Run", initial: Mapping[str, Any]) -> None:
        object.__setattr__(self, "_run", run)
        object.__setattr__(self, "_data", dict(initial))

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self.update({key: value})

    def __delitem__(self, key: str) -> None:
        del self._data[key]
        self._run._patch({"config": {key: None}})

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def update(self, *args: Any, **kwargs: Any) -> None:  # type: ignore[override]
        try:
            merged: Dict[str, Any] = {}
            for arg in args:
                merged.update(_plain(arg))
            merged.update(kwargs)
            if not merged:
                return
            masked = mask_config(json_safe(merged))
            self._data.update(masked)
            self._run._patch({"config": masked})
        except Exception:  # noqa: BLE001
            logger.debug("Kaimei: config update failed.", exc_info=True)

    def __getattr__(self, name: str) -> Any:
        try:
            return self._data[name]
        except KeyError:
            raise AttributeError(name) from None

    def __setattr__(self, name: str, value: Any) -> None:
        self.update({name: value})

    def as_dict(self) -> Dict[str, Any]:
        return dict(self._data)

    def __repr__(self) -> str:
        return f"Config({self._data!r})"


class Summary(MutableMapping[str, Any]):
    """Values that sum the run up (``run.summary["best_epoch"] = 7``), sent with the next batch and at finish."""

    def __init__(self, run: "Run") -> None:
        self._run = run
        self._data: Dict[str, Any] = {}

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self.update({key: value})

    def __delitem__(self, key: str) -> None:
        del self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def update(self, *args: Any, **kwargs: Any) -> None:  # type: ignore[override]
        merged: Dict[str, Any] = {}
        for arg in args:
            merged.update(dict(arg))
        merged.update(kwargs)
        safe = json_safe(merged)
        self._data.update(safe)
        self._run._append(("u", safe))

    def as_dict(self) -> Dict[str, Any]:
        return dict(self._data)

    def __repr__(self) -> str:
        return f"Summary({self._data!r})"


class Run(Listener):
    """One training run. Made by :func:`kaimei.init`; see its parameters there."""

    def __init__(
        self,
        project: Optional[str] = None,
        *,
        name: Optional[str] = None,
        config: Any = None,
        sync: str = "live",
        detail: Optional[str] = "standard",
        group: Optional[str] = None,
        job_type: Optional[str] = None,
        tags: Optional[Sequence[str]] = None,
        notes: Optional[str] = None,
        total_steps: Optional[int] = None,
        id: Optional[str] = None,
        resume: bool = False,
        dir: Optional[Union[str, os.PathLike]] = None,
        client: Optional["Kaimei"] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        source: str = "sdk",
        framework: Optional[str] = None,
        parent_run_id: Optional[str] = None,
        sweep: Optional[str] = None,
        model: Any = None,
        console: bool = True,
        environment: bool = True,
        code: Union[bool, str] = True,
        argv: bool = True,
        hardware: bool = True,
        rank: Optional[int] = None,
        world_size: Optional[int] = None,
        all_ranks: bool = False,
        quiet: bool = False,
        init_timeout: float = 5.0,
        make_current: bool = True,
    ) -> None:
        if sync not in SYNC_MODES:
            raise ValueError(f"sync is one of {', '.join(SYNC_MODES)}, not {sync!r}.")
        if detail is not None and detail not in DETAIL_LEVELS:
            raise ValueError(f"detail is one of {', '.join(DETAIL_LEVELS)}, not {detail!r}.")
        if code not in (True, False, "diff"):
            raise ValueError('code is True, False or "diff".')
        if total_steps is not None:
            total_steps = _whole_steps(total_steps)  # a wrong one is heard of before anything is made
        self._pid = os.getpid()
        self._lock = threading.RLock()
        self._flush_lock = threading.Lock()
        self._items: List[tuple] = []
        self._dropped = 0
        self._closed = False
        self._finishing = False
        # finish() returned: no more points, though the run's end may still wait for its environment (see finish).
        self._sealed = False
        self._quiet = quiet
        self._stderr = _console.original_stderr()
        self.sync = sync
        self.detail = detail
        #: The level Kaimei has for the run (init's, or a more detailed one a watch asked for since).
        self._detail_said: str = detail or "standard"
        self.source = source
        self.rank, self.world_size = _distributed(rank, world_size)
        self._log_rank = self.rank == 0 or all_ranks

        given = id or os.environ.get("KAIMEI_RUN_ID")
        shared = None if given else _shared_id(self.world_size, self.rank)
        if not given and shared is None and self.world_size > 1 and self.rank > 0:
            # Nothing tells this job's ranks apart from another's, and rank 0's id couldn't be asked for: a run of
            # this rank's own would be one more run in Kaimei (counted against the plan), so it stays local.
            warn_once(
                "rank-own-run",
                "Kaimei: rank %d can't join rank 0's run (no launcher job id: TORCHELASTIC_RUN_ID is %r and no "
                "SLURM job, and no torchrun store to ask), so it keeps its journal here only. Pass the same id= on "
                "every rank (or launch with torchrun --rdzv-id) to record them as one run.",
                self.rank,
                os.environ.get("TORCHELASTIC_RUN_ID"),
            )
            sync = self.sync = "offline"
        run_id = str(given or shared or new_run_id())
        if not RUN_ID_RE.match(run_id):
            raise ValueError(f"A run id is run_ followed by 8 to 64 lowercase letters or digits, not {run_id!r}.")
        self.id = run_id
        root = journal_root(dir)
        path = root / (run_id if self.rank == 0 else f"{run_id}.rank{self.rank}")
        manifest = read_manifest(path) if is_journal(path) else None
        path.mkdir(parents=True, exist_ok=True)
        writer_lock = FileLock(path / "writer.lock")
        if not writer_lock.acquire():
            # Another live process writes this run here: this one gets a journal of its own.
            writer_id = new_writer_id()
            path = root / f"{run_id}.{writer_id}"
            path.mkdir(parents=True, exist_ok=True)
            writer_lock = FileLock(path / "writer.lock")
            writer_lock.acquire()
            manifest = None
        self.dir = path
        self._writer_lock = writer_lock
        self._resumed = manifest is not None

        cfg = mask_config(json_safe(_plain(config))) if config is not None else {}
        env = _environment.basic(argv=argv, rank=self.rank, world_size=self.world_size) if environment else {}
        project = project if project is not None else os.environ.get("KAIMEI_PROJECT") or None
        self.project = project
        self.group = group
        self.job_type = job_type
        self.framework = framework or _guess_framework()
        if manifest is None:
            create: Dict[str, Any] = {
                "id": run_id,
                "name": name,
                "group": group,
                "job_type": job_type,
                "tags": [str(t) for t in tags or []],
                "notes": notes,
                "config": cfg,
                "sync": sync,
                "source": source,
                "framework": self.framework,
                "detail": detail,
                "environment": env,
                "module_tree": None,
                "parent_run_id": parent_run_id,
                "started_at": iso(),
                "resume": bool(resume),
                "imported_from": None,
            }
            if project is not None:
                create["project"] = project
            if sweep:
                create["sweep"] = str(sweep)
            linked = model_ref(model)
            if linked is not None:
                # In the create body the journal keeps, so after, offline and `kaimei sync` link it when they create it.
                create["model"] = linked
            manifest = {
                "format": 1,
                "run_id": run_id,
                "writer": new_writer_id(),
                "rank": self.rank,
                "world_size": self.world_size,
                "host": socket.gethostname(),
                "sync": sync,
                "created_at": iso(),
                "create": create,
            }
        else:
            manifest["create"]["resume"] = True
            manifest["sync"] = sync
            earlier = manifest["create"]
            name = name if name is not None else earlier.get("name")
            tags = tags if tags is not None else earlier.get("tags")
            notes = notes if notes is not None else earlier.get("notes")
        write_manifest(path, manifest)
        self.writer = manifest["writer"]
        self._manifest = manifest
        #: The sweep this run is a trial of (``kaimei.sweep_agent`` sets it), and its trial's number once Kaimei says.
        self.sweep_id: Optional[str] = manifest["create"].get("sweep")
        self.sweep_trial: Optional[int] = None

        self._journal = JournalWriter(path)
        self._health = Health(meta={"sync": sync, "framework": self.framework})
        self._step = _last_step(path) + 1 if self._resumed else 0
        self._driver: Optional[str] = None
        self._epoch: Any = None
        self._user_keys: set = set()
        self._stop_requested = False
        self._callbacks: List[Callable[[Any], None]] = []
        self._policy: Optional[Dict[str, Any]] = None
        self._seen: Dict[str, Any] = {}
        self._datasets: List[Dict[str, Any]] = []
        self._axes: Dict[str, str] = {}
        self._name = name
        self._server_name: Optional[str] = None
        self._tags = [str(t) for t in tags or []]
        self._notes = notes
        self._file_count = 0
        self._last_fsync = time.monotonic()
        self._dirty = False
        self._models: List[Any] = []
        self._probes: List[Probe] = []
        #: The task the loss training used says (task_hint), read from the first backward passes or a landscape's loss.
        self._loss_task: Optional[str] = None
        self._loss_task_reads = 0
        self._last_values: Dict[str, Tuple[int, float]] = {}
        self._checkpoints = 0
        self._last_model: Any = None
        self._stop_checkpoint: Optional[str] = None
        self._batch_ids: Any = None
        self._landscapes: Any = None
        #: The run's length as an adapter read it from its framework (see _expect_steps), until expect() says one.
        self._adapter_steps: Optional[int] = None
        self.config = Config(self, cfg if not self._resumed else manifest["create"].get("config") or {})
        self.summary = Summary(self)
        if total_steps is not None:
            self.expect(total_steps)
        if self._resumed:
            if cfg:
                self.config.update(cfg)
            earlier = manifest["create"]
            changes = {
                key: value
                for key, value in (
                    ("name", name),
                    ("tags", self._tags),
                    ("notes", notes),
                    ("group", group),
                    ("job_type", job_type),
                    ("model", model_ref(model)),
                )
                if value is not None and value != earlier.get(key)
            }
            if changes:
                self._patch(changes)
        self._hardware = bool(hardware)
        self._console_on = bool(console)

        self._uploader: Optional[Uploader] = None
        #: The client this run reports through (None offline, or without an API key): reads such as use_artifact.
        self._client: Optional["Kaimei"] = None
        self._no_key = False
        #: The API this run reports to (its dashboard link comes from it).
        self._api = api_base_url(base_url, client)
        if sync != "offline":
            self._start_uploads(client, api_key, base_url, init_timeout)

        _JOURNAL.add(self)
        with _state:
            _open_runs.append(self)
        _install_process_hooks()
        if make_current:
            _set_current(self)
        if self._console_on:
            _console.install(_console_sink)
        self._env_thread: Optional[threading.Thread] = None
        self._env_done = True
        self._end_after_env: Optional[Tuple[Dict[str, Any], Optional[float]]] = None
        if environment:
            if code != "diff" and _environment.warm(code):
                # Read once in this process already: at once, on this thread (a run per scikit-learn fit costs
                # no git commands and no thread).
                self._capture_environment(code)
            else:
                self._env_done = False
                self._env_thread = threading.Thread(
                    target=self._read_environment, args=(code,), name="kaimei-environment", daemon=True
                )
                self._env_thread.start()
        if self._resumed:
            self.event("resume")
        self._announce()

    # --- setup ----------------------------------------------------------------------------------------------------

    def _start_uploads(
        self, client: Optional["Kaimei"], api_key: Optional[str], base_url: Optional[str], init_timeout: float
    ) -> None:
        if client is None:
            from ..client import Kaimei

            client = Kaimei(api_key=api_key, base_url=base_url, max_retries=0)
        if client._transport.api_key:
            self._client = client
        if not client._transport.api_key:
            self._no_key = True
            warn_once(
                "no-key",
                "Kaimei: no API key (set KAIMEI_API_KEY or run `kaimei login`), so run %s only writes its journal at "
                "%s; `kaimei sync` uploads it later.",
                self.id,
                self.dir,
            )
            return
        uploader = Uploader(
            self.dir, client, live=self.sync == "live", listener=self, committed=lambda: self._journal.committed
        )
        if self._resumed:
            # Creating it again with resume=true sets a finished or crashed run back to running.
            uploader.state["created"] = False
            uploader.state["finished"] = False
            uploader._save()
        if not uploader.lock.acquire():
            holder = uploader.lock.holder() or {}
            logger.warning(
                "Kaimei: another process (pid %s) is uploading run %s, so this one only writes its journal.",
                holder.get("pid", "?"),
                self.id,
            )
            return
        self._uploader = uploader
        if self.sync == "live":
            _uploads.UPLOADS.add(uploader)
        else:
            # "after": one request now reserves the id; everything else goes up when the run ends.
            reserve = threading.Thread(target=uploader.step, name="kaimei-reserve", daemon=True)
            reserve.start()
            reserve.join(max(0.0, init_timeout))

    def _announce(self) -> None:
        label = self._name or self.id
        # A link only to a dashboard known to show this API's runs (KAIMEI_DASHBOARD_URL names one for any other).
        where = self.url or f"{self._api} (its page is /training/{self.id} in that API's dashboard)"
        if self.sync == "offline" or self._no_key:
            self._say(f"run {label} is recorded offline in {self.dir}. Upload it with: kaimei sync \"{self.dir}\"")
        elif self.sync == "after":
            self._say(f"run {label} uploads when it ends: {where}")
        else:
            self._say(f"run {label}: {where}")

    def _say(self, message: str) -> None:
        if self._quiet:
            return
        try:
            self._stderr.write(f"kaimei: {message}\n")
            self._stderr.flush()
        except Exception:  # noqa: BLE001
            pass

    def _read_environment(self, code: Union[bool, str]) -> None:
        """The environment thread: read it, then end the run if finish(wait=False) left that to this thread."""
        try:
            self._capture_environment(code)
        finally:
            with self._lock:
                self._env_done = True
                pending, self._end_after_env = self._end_after_env, None
            if pending is not None:
                self._end(pending[0], False, pending[1])

    def _capture_environment(self, code: Union[bool, str]) -> None:
        try:
            env = _environment.full(code=bool(code))
            if env:
                self._patch({"environment": env})
            if code == "diff":
                diff = _environment.git_diff()
                if diff:
                    media = RawFile(diff, kind="code", extension=".patch", content_type="text/x-diff")
                    self._append(("m", "code/diff", self._step, now_ms(), media))
        except Exception:  # noqa: BLE001
            logger.debug("Kaimei: environment capture failed.", exc_info=True)

    # --- properties -----------------------------------------------------------------------------------------------

    @property
    def name(self) -> Optional[str]:
        """The name given, or the one Kaimei chose once it has answered."""
        return self._name or self._server_name

    @name.setter
    def name(self, value: str) -> None:
        self._name = str(value)
        self._patch({"name": self._name})

    @property
    def url(self) -> Optional[str]:
        """The run's page in the dashboard, or None when the dashboard of the API it reports to isn't known (a local
        or self-hosted API without ``KAIMEI_DASHBOARD_URL``)."""
        return run_url(self.id, self._api)

    @property
    def step(self) -> int:
        """The current step: what ``log`` uses when not given one."""
        return self._step

    @property
    def tags(self) -> List[str]:
        return list(self._tags)

    @tags.setter
    def tags(self, value: Sequence[str]) -> None:
        self._tags = [str(t) for t in value]
        self._patch({"tags": self._tags})

    @property
    def notes(self) -> Optional[str]:
        return self._notes

    @notes.setter
    def notes(self, value: Optional[str]) -> None:
        self._notes = value
        self._patch({"notes": value})

    @property
    def stop_requested(self) -> bool:
        """True once someone pressed Stop in the dashboard, or a finding in ``policy(stop_on=...)`` arrived.
        Adapters stop their framework's loop cleanly; a plain loop checks it and breaks."""
        if self._stop_checkpoint is not None and not threading.current_thread().name.startswith("kaimei-"):
            # policy(checkpoint_on_stop=True): taken here, between steps on the training thread.
            self._checkpoint_on_stop()
        return self._stop_requested

    @property
    def finished(self) -> bool:
        return self._finishing

    def __repr__(self) -> str:
        return f"<kaimei Run {self.id} ({self.sync}{', finished' if self._closed else ''})>"

    # --- logging --------------------------------------------------------------------------------------------------

    def log(
        self,
        data: Mapping[str, Any],
        step: Optional[int] = None,
        epoch: Optional[Any] = None,
        commit: bool = True,
    ) -> None:
        """Record values at a step. Numbers (Python, NumPy, and one-value tensors, read later off the training
        thread), arrays (as distributions), and ``kaimei.Image``, ``Text`` and ``Table``; nested dicts become
        ``outer/inner`` keys.

        Without ``step``, the current step: an adapter moves it on each optimizer step; without one, each call
        that commits takes the next step, as in W&B (``commit=False`` adds to the current step). ``epoch`` also
        records ``axis/epoch``. Never raises."""
        try:
            self._log(data, step, epoch, commit, user=True)
        except Exception:  # noqa: BLE001
            warn_once("log-failed", "Kaimei: a log call failed and was skipped.", exc_info=True)

    def _log(
        self,
        data: Mapping[str, Any],
        step: Optional[int],
        epoch: Optional[Any],
        commit: bool,
        user: bool = False,
        gate: bool = True,
        when: Optional[int] = None,
        move: bool = False,
    ) -> None:
        if self._closed or self._sealed or os.getpid() != self._pid or (gate and not self._log_rank):
            return
        moment = now_ms() if when is None else int(when)
        entries: List[tuple] = []
        urgent = new_epoch = False
        for key, value in flatten(data):
            key = str(key)
            if not key:
                continue
            kind, got = classify(value)
            if kind == "skip":
                warn_once(f"skip:{key}:{got}", "Kaimei: %s is a %s, which log can't record; skipped.", key, got)
                continue
            entries.append((key, kind, got))
            if kind == "num" and (got != got or got in (math.inf, -math.inf)):
                urgent = True  # the client's health checks see it within milliseconds, not at the next flush
        epoch_moved = False
        with self._lock:
            at = self._step if step is None else int(step)
            if len(self._items) > MAX_PENDING:
                self._dropped += len(entries)
                warn_once("full", "Kaimei: the journal thread is far behind; dropping points until it catches up.")
                return
            for key, kind, got in entries:
                if kind == "num" or kind == "ref":
                    self._items.append(("s", key, at, moment, got))
                elif kind == "array":
                    self._items.append(("a", key, at, moment, got))
                else:
                    self._items.append(("m", key, at, moment, got))
                if user:
                    self._user_keys.add(key)
            if epoch is not None:
                kind, got = classify(epoch)
                if kind in ("num", "ref"):
                    self._items.append(("s", "axis/epoch", at, moment, got))
                if kind == "num" and got != self._epoch:
                    self._epoch = got
                    new_epoch = True
                    shown = int(got) if float(got).is_integer() else got
                    self._items.append(("e", {"kind": "epoch", "step": at, "time": moment, "payload": {"epoch": shown}}))
                    epoch_moved = True
            if step is not None and (user or move):
                self._step = max(self._step, at)
            elif step is None and commit and user and self._driver is None:
                self._step = at + 1
        if urgent or len(self._items) > 50_000:
            _JOURNAL.wake()
        if self._probes and user:
            self._probe_hook("epoch" if new_epoch else "step", None, at)
        if epoch_moved:
            self._epoch_moved(at)

    def _epoch_moved(self, step: int) -> None:
        """An epoch ended: landscapes scheduled by epoch run now (on the training thread, outside the run's lock)."""
        scheduler = self._landscapes
        if scheduler is not None:
            try:
                scheduler.on_epoch(step)
            except Exception:  # noqa: BLE001
                logger.debug("Kaimei: an epoch's landscape failed.", exc_info=True)

    def _log_internal(
        self,
        data: Mapping[str, Any],
        step: Optional[int] = None,
        gate: bool = True,
        when: Optional[int] = None,
        move: bool = False,
    ) -> None:
        """For adapters: never counts as the user's own keys, and moves the step only with ``move`` (to the step
        given, when it is ahead)."""
        try:
            self._log(data, step, None, False, user=False, gate=gate, when=when, move=move)
        except Exception:  # noqa: BLE001
            logger.debug("Kaimei: an adapter's log failed.", exc_info=True)

    def _append(self, item: tuple) -> None:
        if os.getpid() != self._pid:
            return
        with self._lock:
            if self._closed and item[0] not in ("x",):
                return
            if len(self._items) > MAX_PENDING and item[0] in ("s", "a", "q", "m", "c", "K"):
                self._dropped += 1
                return
            self._items.append(item)

    def _capture(self, resolve: Callable[[], Dict[str, Any]]) -> None:
        """For capture engines: one capture, read on the journal thread (see ``capture.internals.emit``)."""
        if self._log_rank:
            self._append(("K", resolve))

    def _patch(self, changes: Mapping[str, Any]) -> None:
        self._append(("p", json_safe(dict(changes))))

    def _console_line(self, stream: str, text: str) -> None:
        if self._closed:
            return
        self._append(("c", {"t": now_ms(), "step": self._step, "stream": stream, "text": text}))

    def _advance_step(self, step: Optional[int] = None, driver: Optional[str] = None) -> None:
        """For adapters: the framework's own step count drives the run's steps."""
        with self._lock:
            if driver is not None:
                self._driver = driver
            self._step = int(step) if step is not None else self._step + 1

    def _release_driver(self, driver: str) -> None:
        with self._lock:
            if self._driver == driver:
                self._driver = None

    def expect(self, steps: int) -> None:
        """How many steps the run is expected to take (``kaimei.init(total_steps=)`` says the same): Kaimei shows
        its progress and the time left from it. It is the summary value ``total_steps``, so it can be set again when
        the plan changes. The framework adapters say it themselves where their framework knows (a Lightning or
        Hugging Face trainer, a Keras ``fit``, boosting rounds, Stable-Baselines3's ``learn``), unless you have."""
        count = _whole_steps(steps)
        self._adapter_steps = None
        self.summary.update({"total_steps": count})

    def _expect_steps(self, steps: Any) -> None:
        """For adapters: the framework's own count of the run's steps, kept unless ``expect`` (or ``init``, or the
        summary itself) holds another, or the run is past it already (a short fit inside a longer run). Never
        raises."""
        try:
            count = int(steps)
            held = self.summary.get("total_steps")
            if count <= self._step or count == held or (held is not None and held != self._adapter_steps):
                return
            self._adapter_steps = count
            self.summary.update({"total_steps": count})
        except Exception:  # noqa: BLE001
            logger.debug("Kaimei: an adapter's expected steps failed.", exc_info=True)

    def define(self, key: str, goal: Optional[str] = None, unit: Optional[str] = None, axis: str = "step") -> None:
        """How a series is summed up: ``goal`` is ``min``, ``max`` or ``none`` (by default from its name: losses
        and errors ``min``, scores ``max``); ``unit`` is shown beside it. ``axis`` stays in this process."""
        try:
            goal = goal or default_goal(key)
            if goal not in GOALS:
                raise ValueError(f"goal is one of {', '.join(GOALS)}, not {goal!r}.")
            self._axes[str(key)] = axis
            self._append(("d", {"key": str(key), "goal": goal, "unit": unit}))
        except ValueError:
            raise
        except Exception:  # noqa: BLE001
            logger.debug("Kaimei: define failed.", exc_info=True)

    def event(self, kind: str, step: Optional[int] = None, **payload: Any) -> None:
        """A moment on the run's timeline. ``kind`` is one of the contract's (``epoch``, ``eval``, ``checkpoint``,
        ``note``, …); any other is recorded as ``custom`` with ``name`` set to it."""
        try:
            if kind not in EVENT_KINDS:
                payload = {"name": str(kind), **payload}
                kind = "custom"
            at = self._step if step is None else int(step)
            self._append(("e", {"kind": kind, "step": at, "time": now_ms(), "payload": json_safe(payload)}))
        except Exception:  # noqa: BLE001
            logger.debug("Kaimei: event failed.", exc_info=True)
            return
        if kind == "epoch":
            self._epoch_moved(at)

    def note(self, text: str) -> None:
        """A note on the timeline at the current step."""
        self.event("note", text=scrub_text(str(text)))

    def alert(
        self, title: str, text: str = "", severity: str = "high", advice: Optional[str] = None, step: Optional[int] = None
    ) -> None:
        """A finding of your own (detector ``custom``): it shows with the run's health findings and goes through
        the workspace's alert rules."""
        try:
            if severity not in SEVERITIES:
                severity = "high"
            at = self._step if step is None else int(step)
            finding = {
                "detector": "custom",
                "severity": severity,
                "title": str(title),
                "summary": str(text),
                "step_lo": at,
                "step_hi": at,
                "evidence": {},
                "advice": advice,
                "layer": None,
            }
            self._append(("f", finding))
            self._dispatch_findings([dict(finding, source="client", state="open")])
        except Exception:  # noqa: BLE001
            logger.debug("Kaimei: alert failed.", exc_info=True)

    def dataset(self, name: str, fingerprint: Any = None, **info: Any) -> Optional[str]:
        """Declare a dataset the run used, with a fingerprint: a string you have, or data to hash (bytes, a NumPy
        array, a pandas DataFrame or Series, a file path as ``pathlib.Path``). Returns the fingerprint. Recorded under
        the run's ``environment.datasets``."""
        try:
            fp = _fingerprint(fingerprint)
            entry = {"name": str(name), "fingerprint": fp, **json_safe(info)}
            with self._lock:
                self._datasets = [d for d in self._datasets if d["name"] != entry["name"]] + [entry]
                datasets = list(self._datasets)
            self._patch({"environment": {"datasets": datasets}})
            return fp
        except Exception:  # noqa: BLE001
            logger.debug("Kaimei: dataset failed.", exc_info=True)
            return None

    def watch(
        self,
        model: Any,
        optimizer: Any = None,
        layers: Union[None, str, Sequence[str]] = None,
        detail: Optional[str] = None,
        **options: Any,
    ) -> Any:
        """Record ``model``'s module tree (names, types and shapes, never weights) and, unless the run's ``detail``
        (or ``detail=`` here) is ``"metrics"``, capture per-layer internals on a schedule: gradient and weight norms,
        update ratios, zero and non-finite shares at ``"standard"``; distributions, activations, attention entropy,
        optimizer state and batch-norm drift at ``"full"``; per-example losses and the gradient noise scale at
        ``"max"``. PyTorch modules, Keras models and scikit-learn estimators; ``optimizer`` is found by itself when
        left out. ``layers=`` takes glob patterns (``"encoder.*"``). Options: ``every=50`` (steps between captures
        after the first 500, which are every 10), ``overhead=0.03`` (the governor's budget), ``max_tensors=2000``,
        ``update="exact"`` (update ratios are read from SGD, Adam or AdamW state; this copies the updated weights
        before each capture step instead, which other optimizers need), ``scaler=`` (a ``GradScaler``, for the loss
        scale). Returns the capture engine, or None."""
        try:
            tree = module_tree(model)
            if tree is not None:
                self._patch({"module_tree": tree})
            self._models.append((model, optimizer))
            self._last_model = model
        except Exception:  # noqa: BLE001
            logger.debug("Kaimei: watch failed.", exc_info=True)
        from .capture import internals

        internals.level(detail)  # a wrong level is the caller's to hear about
        if detail is not None and DETAIL_LEVELS.index(detail) > DETAIL_LEVELS.index(self._detail_said):
            # The run's level in Kaimei is its most detailed capture's, as init's detail= would have said it.
            self._detail_said = detail
            self._patch({"detail": detail})
        try:
            return internals.start(self, model, optimizer, detail=detail, layers=layers, **options)
        except Exception:  # noqa: BLE001
            logger.debug("Kaimei: starting the capture failed.", exc_info=True)
            return None

    def batch_ids(self, ids: Any) -> None:
        """The dataset ids of the examples in the current batch, so ``detail="max"`` captures name the hardest
        examples by id (without it they are named by their position in the batch)."""
        self._batch_ids = ids

    def landscape(
        self,
        kind: str,
        *,
        every: Union[None, int, str] = None,
        at: Optional[str] = None,
        **options: Any,
    ) -> Any:
        """The loss landscape around the model (see :mod:`kaimei.train.landscape`). ``kind`` is ``"pca-plane"``
        (alias ``"trajectory"``), ``"random-plane"``, ``"line"``, ``"hessian"``, ``"sharpness"``, ``"noise-scale"``
        or ``"step-probe"``. Without ``every`` or ``at`` it is computed now and returned; ``every=1000`` (steps) or
        ``every="epoch"`` computes it on schedule; ``at="end"`` when the run finishes (a trajectory collects its
        snapshots meanwhile). Options: ``model``, ``loss`` (``loss(model, batch)``), ``data`` (evaluation data, from
        which ``batches`` fixed batches are chosen by ``seed``), ``optimizer``, ``resolution=31``, ``ranges``,
        ``layers``, ``metrics``; ``levels`` (a plane's zoom levels: its grid and finer grids around the final point,
        2 for a trajectory and 1 for a random plane); ``batchnorm`` (``"batch"``, the default: a PyTorch model's
        batch-norm layers are evaluated on each evaluation batch's own statistics, as they were trained;
        ``"running"``: on their running statistics). Grids and lines go to Kaimei as landscapes; sharpness, noise
        scale and step probes as ``landscape/*`` series."""
        from .landscape.schedule import landscape as _landscape
        from .task_hint import from_criterion

        if self._loss_task is None:
            self._loss_task = from_criterion(options.get("loss"))

        return _landscape(self, kind, every=every, at=at, **options)

    def log_artifact(
        self,
        path_or_dir: Union[None, str, "os.PathLike[str]"] = None,
        name: Optional[str] = None,
        type: str = "dataset",
        aliases: Sequence[str] = (),
        metadata: Optional[Mapping[str, Any]] = None,
        *,
        description: Optional[str] = None,
        files: Sequence[Tuple[str, Union[str, "os.PathLike[str]"]]] = (),
        references: Sequence[Mapping[str, Any]] = (),
    ) -> Optional[APIObject]:
        """Log a file or a folder as a new version of the artifact ``name`` (default: the file's or folder's name),
        of ``type`` (``"dataset"``, ``"model"``, ...), with ``aliases`` (``latest`` always names the newest version)
        and ``metadata``. ``files=[(path in the artifact, local file), ...]`` adds files by hand, and ``references``
        URIs Kaimei records without fetching (``{"path", "ref"}``).

        The files are read now and copied into the run's journal while they are hashed (streamed, never whole into
        memory), so the version is the files as they are at this call; the upload happens in the background and
        sends only the files Kaimei doesn't have. Logging the same files again makes no new version. Returns what
        was recorded (name, files, size, digest), or None; never raises."""
        try:
            from . import artifacts as _artifacts

            entries: List[Tuple[str, Path]] = [(str(path), Path(local)) for path, local in files or ()]
            if path_or_dir is not None:
                entries.extend(_artifacts.walk(path_or_dir))
            chosen = name
            if not chosen and path_or_dir is not None:
                chosen = re.sub(r"[^A-Za-z0-9._-]+", "-", Path(path_or_dir).resolve().name).strip("-.") or None
            if not chosen:
                warn_once("artifact-no-name", "Kaimei: log_artifact needs a name=; nothing was logged.")
                return None
            refs = [
                {"path": str(item["path"]), "ref": str(item["ref"])}
                for item in references or ()
                if isinstance(item, Mapping) and item.get("path") and item.get("ref")
            ]
            header = _artifacts.stage(
                self,
                entries,
                name=chosen,
                type=type,
                aliases=aliases,
                metadata=metadata,
                description=description,
                references=refs,
            )
            if header is None:
                return None
            self._append(("A", header))
            manifest = header["manifest"]
            return APIObject(
                {
                    "object": "logged_artifact",
                    "name": header["name"],
                    "type": header["type"],
                    "aliases": list(header["aliases"]),
                    "files": len(manifest),
                    "size": sum(int(entry.get("size") or 0) for entry in manifest if "ref" not in entry),
                    "digest": header["digest"],
                }
            )
        except Exception as exc:  # noqa: BLE001
            warn_once(
                f"artifact-failed:{exc.__class__.__name__}",
                "Kaimei: logging artifact %s failed and was skipped: %s",
                name or path_or_dir,
                exc,
            )
            return None

    def use_artifact(self, ref: str, download: bool = True) -> Optional[Path]:
        """Use a version of an artifact: ``"name"`` (its newest), ``"name:v3"``, ``"name:alias"``, optionally
        ``"project/name:alias"`` (this run's project by default). Records that this run used it, and with
        ``download`` returns a local folder holding its files, under the journal root (``.artifacts/``), each file
        checked against its SHA-256; a copy already there is reused. Answers None, with a warning, when the version
        or its files can't be had (offline, an older API); never raises."""
        try:
            from . import artifacts as _artifacts

            _version, path = _artifacts.use(self, ref, download_files=download)
            return path
        except Exception as exc:  # noqa: BLE001
            warn_once(f"artifact-use-failed:{ref}", "Kaimei: using artifact %s failed: %s", ref, exc)
            return None

    def _http_client(self) -> Any:
        """The HTTP client of this run's API, for reads made now (``use_artifact``); None offline or without a key."""
        if self._client is None or self.sync == "offline" or self._no_key:
            return None
        return self._client._transport._client

    def checkpoint(
        self,
        model: Any = None,
        label: Optional[str] = None,
        upload: str = "auto",
        step: Optional[int] = None,
        *,
        metrics: Optional[Mapping[str, Any]] = None,
        path: Any = None,
        epoch: Any = None,
        structure: Optional[Mapping[str, Any]] = None,
    ) -> Optional[Checkpoint]:
        """The model at a step: always the step's metrics (the last value of each series, plus ``metrics``) and a
        ``checkpoint`` event. ``upload`` says what else is sent:

        - ``"auto"`` (default): the model's Kaimei structure with weights summarised as shapes and statistics (no
          weight value leaves the machine), plus the probe sets' predictions computed here;
        - ``"structure"``: the structure with its weights, so Kaimei can run that checkpoint;
        - ``"results"``: only the probe sets' predictions;
        - ``"none"``: the metrics and ``path``, the local path of your own checkpoint file.

        The structure is read now, on this thread (``structure={...}`` passes options such as ``input_shape`` or
        ``sample`` to :func:`kaimei.extract_structure`); the upload happens in the background. Never raises: a model
        whose structure can't be read, or a plan out of checkpoints, is said once and the checkpoint keeps its
        metrics."""
        if upload not in CHECKPOINT_UPLOADS:
            raise ValueError(f"upload is one of {', '.join(CHECKPOINT_UPLOADS)}, not {upload!r}.")
        try:
            if model is not None:
                self._last_model = model
            from .checkpoints import take

            return take(
                self,
                model,
                label=label,
                upload=upload,
                step=step,
                metrics=metrics,
                path=path,
                epoch=epoch if epoch is not None else self._epoch,
                structure=structure,
            )
        except Exception:  # noqa: BLE001
            warn_once("checkpoint-failed", "Kaimei: a checkpoint failed and was skipped.", exc_info=True)
            return None

    def _next_checkpoint(self) -> int:
        with self._lock:
            self._checkpoints += 1
            return self._checkpoints

    def _remember_model(self, model: Any) -> None:
        """For adapters: the model a stop checkpoint or a probe evaluation uses when none is given."""
        self._last_model = model

    # --- registered models ----------------------------------------------------------------------------------------

    def link_model(self, model: Any) -> None:
        """Link the run to a registered Kaimei model (its slug or id, or the model object a call returned), so the run
        is on that model's Training tab; ``None`` unlinks it. Sent through the journal like ``run.name = ...``, so it
        reaches Kaimei in every sync mode. A model Kaimei doesn't know is said once and the run stays as it was;
        never raises."""
        try:
            self._patch({"model": model_ref(model)})
        except Exception:  # noqa: BLE001
            warn_once("link-model-failed", "Kaimei: linking run %s to a model failed.", self.id, exc_info=True)

    def register_checkpoint(
        self,
        checkpoint: Union[Checkpoint, str],
        *,
        name: Optional[str] = None,
        slug: Optional[str] = None,
        project: Optional[str] = None,
        description: Optional[str] = None,
        link: bool = True,
        timeout: float = 120.0,
    ) -> APIObject:
        """Make a checkpoint's model a registered Kaimei model, and return it (as ``client.models.retrieve`` does).

        ``checkpoint`` is what ``run.checkpoint(...)`` returned, or a checkpoint's ``ckp_…`` id. The model is the
        checkpoint's own (same id and structure), now listed with the workspace's models, counted in the plan's and
        kept when the run is deleted. Left out, ``name`` is the run's, ``slug`` is made from the name, ``project``
        is the run's and ``description`` names the run and step; with ``link`` (default) the run is linked to it.

        Kaimei has to be able to run the checkpoint, so record it with ``run.checkpoint(model, upload="structure")``:
        the default ``upload="auto"`` summarises the weights, and Kaimei refuses it (``checkpoint_not_runnable``). A
        classifier is read as one when the run knows it is one: from the loss ``kaimei.autolog()`` saw in training,
        a Keras model's compiled loss, a loss module given to ``run.landscape`` or kept by the model, or a probe set
        given its classes. When none of those says so, give the task (``structure={"task":
        "multiclass_classification"}``): read as a regression, a network with several outputs can't be run, and it
        is refused the same way.

        Unlike logging, this asks Kaimei now. It first waits, up to ``timeout`` seconds, for the uploader to have sent
        the checkpoint and its structure (a ``sync="after"`` run sends them when it finishes, so call this after
        ``run.finish()`` there). It raises the API's error when Kaimei refuses (a :class:`kaimei.KaimeiError` with
        its ``code``), and ``RuntimeError`` when the run can't reach Kaimei (offline, no API key) or the checkpoint
        wasn't sent in time; ``kaimei sync`` then ``client.runs.register_checkpoint(run_id, checkpoint_id)`` does it
        later."""
        client = self._client
        if client is None or self.sync == "offline" or self._no_key:
            raise RuntimeError(
                f"Kaimei: run {self.id} doesn't reach Kaimei (offline, or no API key), so its checkpoint can't be "
                f'registered now. Upload it with `kaimei sync "{self.dir}"`, then call '
                "client.runs.register_checkpoint(run_id, checkpoint_id)."
            )
        checkpoint_id = self._checkpoint_id(checkpoint, timeout)
        model: APIObject = client.runs.register_checkpoint(
            self.id, checkpoint_id, name=name, slug=slug, project=project, description=description, link=link
        )
        return model

    def _checkpoint_id(self, checkpoint: Union[Checkpoint, str], timeout: float) -> str:
        """Kaimei's id of a checkpoint, once the uploader has sent it and the structure it was recorded with."""
        if isinstance(checkpoint, str):
            if not checkpoint.startswith("ckp_"):
                raise ValueError(f"A checkpoint is what run.checkpoint returned, or its ckp_ id, not {checkpoint!r}.")
            return checkpoint
        if not isinstance(checkpoint, Checkpoint):
            raise TypeError(f"A checkpoint is what run.checkpoint returned, or its ckp_ id, not {type(checkpoint).__name__}.")
        deadline = time.monotonic() + max(0.0, float(timeout))
        while True:
            uploader = self._uploader
            state = uploader.state if uploader is not None else read_json(self.dir / _uploads.STATE)
            refs = state.get("understanding") if isinstance(state, dict) else None
            done = ((refs or {}).get("checkpoints") or {}).get(checkpoint.ref) if isinstance(refs, dict) else None
            if isinstance(done, dict) and done.get("id"):
                model = done.get("model")
                # One recorded with a structure is ready once that structure was sent (or given up on: Kaimei says why).
                if not (checkpoint.structure and isinstance(model, dict) and model.get("id") and not done.get("structure")):
                    return str(done["id"])
            if uploader is not None and uploader.disabled:
                raise RuntimeError(f"Kaimei: run {self.id} stopped uploading ({uploader.disabled}).")
            if self.sync != "live" and not self._closed and (uploader is None or uploader not in _uploads.UPLOADS.pending()):
                raise RuntimeError(
                    f'Kaimei: run {self.id} (sync="{self.sync}") sends its checkpoints when it finishes; call '
                    "register_checkpoint after run.finish()."
                )
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"Kaimei: checkpoint {checkpoint.label or checkpoint.ref} of run {self.id} wasn't sent to Kaimei "
                    f"within {timeout:g} s; try again, or pass a longer timeout."
                )
            if not self._closed:
                self._flush()
            _uploads.UPLOADS.wake()
            time.sleep(0.1)

    def probe(
        self,
        examples: Any,
        labels: Any = None,
        ids: Optional[Sequence[Any]] = None,
        every: Union[str, int] = "epoch",
        send_inputs: bool = False,
        *,
        upload_inputs: bool = False,
        name: Optional[str] = None,
        task: Optional[str] = None,
        classes: Optional[Sequence[Any]] = None,
        model: Any = None,
        batch_size: int = 256,
        embed: Union[bool, str, None] = False,
    ) -> Probe:
        """Track these examples across training: their predictions are computed here at every evaluation
        (``every``: ``"epoch"``, ``"eval"``, ``"checkpoint"``, or a number of steps) and sent to Kaimei, for data
        maps and per-example learning curves. Kaimei gets the example ids (``ids``, else their positions), the
        labels and a fingerprint; the inputs stay here unless ``send_inputs=True`` or ``upload_inputs=True``.
        ``upload_inputs=True`` uploads them once (an ``.npz`` of at most 16 MB; larger is skipped with a warning) and
        links them to the set, so Kaimei can explain the examples with each checkpoint recorded with
        ``upload="structure"``: the Checkpoints tab's filmstrip and reliance. Name a dict's keys after the model's
        inputs.

        ``embed=True`` also records, in the same forward pass, what the model's last ``Linear`` layer reads for
        each example (``embed="<module name>"``: that module's output): averaged to one row of features for each
        example, projected to 64 numbers when wider, for the set's first 5,000 examples, so Kaimei can show how the
        model's picture of the examples moves over training. PyTorch modules, and Keras models built from layers;
        see :mod:`kaimei.train.probes`.

        ``examples`` is what the model takes (an array, tensor, DataFrame, or a dict of tensors for a model called
        with keywords). Framework adapters evaluate at their epochs and evaluations; a plain loop evaluates when
        ``log(..., epoch=)`` moves to a new epoch (with ``model=`` or a watched model), or with
        :meth:`evaluate_probes`. ``task`` (``classification`` or ``regression``) and ``classes`` are read from the
        labels and outputs when not given."""
        probe = Probe(
            self,
            examples,
            labels,
            ids,
            every=every,
            send_inputs=send_inputs,
            upload_inputs=upload_inputs,
            name=name,
            task=task,
            classes=classes,
            model=model,
            batch_size=batch_size,
            embed=embed,
        )
        if upload_inputs:
            self._probe_inputs(probe, examples)
        with self._lock:
            self._probes.append(probe)
        if model is not None:
            self._last_model = model
        if probe.task == "regression" or (probe.task == "classification" and probe.classes):
            probe.register()
        if send_inputs:
            self._append(("m", f"probes/{probe.name}/inputs", self._step, now_ms(), ProbeInputs(examples)))
        return probe

    def _probe_inputs(self, probe: Probe, examples: Any) -> None:
        """Write the probe set's inputs into the journal as an ``.npz``, to be uploaded with the set. Over 16 MB, or
        inputs that can't be written, it says so once and the set goes without them. Never raises."""
        try:
            from .probes import inputs_npz

            content = inputs_npz(examples)
        except Exception as exc:  # noqa: BLE001
            warn_once(f"probe-inputs:{probe.ref}", "Kaimei: probe set %s's inputs couldn't be written for upload (%s); the checkpoint filmstrip won't have them.", probe.name, exc)
            return
        if len(content) > MAX_FILE_BYTES:
            warn_once(
                f"probe-inputs-size:{probe.ref}",
                "Kaimei: probe set %s's inputs are %.1f MB, over the %d MB a run file holds; they are not uploaded and the "
                "checkpoint filmstrip won't have them. Probe fewer examples.",
                probe.name,
                len(content) / (1024 * 1024),
                MAX_FILE_BYTES // (1024 * 1024),
            )
            return
        try:
            folder = self.dir / FILES_DIR
            folder.mkdir(exist_ok=True)
            name = f"{probe.ref}.inputs.npz"
            (folder / name).write_bytes(content)
        except Exception as exc:  # noqa: BLE001 - a journal that can't be written to never stops training
            warn_once(f"probe-inputs:{probe.ref}", "Kaimei: probe set %s's inputs couldn't be kept in the journal (%s).", probe.name, exc)
            return
        probe.inputs_file = f"{FILES_DIR}/{name}"
        probe.inputs_sha256 = hashlib.sha256(content).hexdigest()

    def evaluate_probes(self, model: Any = None, step: Optional[int] = None) -> int:
        """Evaluate every probe set with ``model`` (default: the probe's own, or the last watched or checkpointed
        model) at ``step`` (default: the current step), for loops no adapter drives. Returns how many were
        evaluated; never raises."""
        done = 0
        for probe in list(self._probes):
            try:
                # (`probe.model or ...` would ask a model for its truth: a compiled module answers with its length, and
                # most modules have none.)
                own = probe.model if probe.model is not None else self._last_model
                if probe.evaluate(model if model is not None else own, step=step):
                    done += 1
            except Exception:  # noqa: BLE001
                logger.debug("Kaimei: evaluating a probe set failed.", exc_info=True)
        return done

    def _probe_hook(self, when: str, model: Any = None, step: Optional[int] = None) -> None:
        """For adapters (and ``log``): evaluate the probe sets due ``when`` (``step``, ``epoch``, ``eval``,
        ``epoch-eval``). Never raises."""
        if not self._probes or self._closed:
            return
        at = self._step if step is None else int(step)
        for probe in list(self._probes):
            try:
                if probe.due(when, at):
                    own = probe.model if probe.model is not None else self._last_model
                    chosen = model if model is not None else own
                    if chosen is not None:
                        probe.evaluate(chosen, step=at)
            except Exception:  # noqa: BLE001
                logger.debug("Kaimei: a probe hook failed.", exc_info=True)

    def on_finding(self, callback: Callable[[Any], None]) -> Callable[[Any], None]:
        """Call ``callback(finding)`` for each new or changed finding, from Kaimei's health checks or the client's
        own. It runs on a background thread, so keep it short; what it raises is logged, never passed on."""
        self._callbacks.append(callback)
        return callback

    def policy(self, stop_on: Union[None, str, Sequence[str]] = None, checkpoint_on_stop: bool = False) -> None:
        """Stop the run when a finding from one of these detectors arrives (``["non_finite", "divergence"]``):
        ``stop_requested`` turns true and adapters stop their loops. Works offline for the detectors the client runs
        (``non_finite``, ``divergence``, ``loss_spike``, ``exploding_gradients``, ``loss_scale_collapse``); the
        others arrive from Kaimei. ``checkpoint_on_stop=True`` also takes a checkpoint (``upload="auto"``) of the
        watched or last checkpointed model when the run is asked to stop, from the dashboard or by a finding."""
        names = [stop_on] if isinstance(stop_on, str) else list(stop_on or [])
        # Besides the checks: "custom" (run.alert's findings) and "metric_alert" (an alert rule's metric condition,
        # found by Kaimei).
        unknown = sorted(set(names) - set(DETECTOR_IDS) - {"custom", "metric_alert", "*"})
        if unknown:
            warn_once(
                f"policy:{','.join(unknown)}",
                "Kaimei: no health check is called %s; policy(stop_on=...) takes %s.",
                ", ".join(unknown),
                ", ".join(DETECTOR_IDS),
            )
        self._policy = {"stop_on": set(names), "checkpoint_on_stop": bool(checkpoint_on_stop)}

    def scipy_callback(self, fun: Optional[Callable[..., Any]] = None, every: int = 1) -> Any:
        """A ``callback=`` for ``scipy.optimize.minimize`` (and friends) that logs the objective as ``train/loss``,
        the gradient norm and the step size each iteration, and stops when the run is asked to."""
        from .adapters.scipy import ScipyCallback

        return ScipyCallback(self, fun=fun, every=every)

    # --- findings and stopping ----------------------------------------------------------------------------------------

    def _on_created(self, run: Mapping[str, Any]) -> None:
        self._server_name = run.get("name") or self._server_name
        if self.sweep_id:
            found = run.get("sweep")
            if isinstance(found, Mapping):
                self.sweep_trial = found.get("trial")
            elif "sweep" not in run:
                warn_once(
                    "sweep-old-api",
                    "Kaimei: this Kaimei API has no sweeps yet, so run %s is recorded without its sweep %s.",
                    self.id,
                    self.sweep_id,
                )
        # The project's health settings (an older API sends none), so the client's own checks judge as the API does.
        health = getattr(self, "_health", None)
        if health is not None:
            health.configure(run.get("health"))

    def _on_answer(self, stop_requested: bool, findings: List[Dict[str, Any]]) -> None:
        if stop_requested:
            with self._lock:
                was = self._stop_requested
                self._stop_requested = True
            if not was:
                self._say(f"run {self.id} was asked to stop.")
                self._want_stop_checkpoint("stop")
        if findings:
            self._dispatch_findings(findings)

    def _dispatch_findings(self, findings: List[Dict[str, Any]]) -> None:
        for raw in findings:
            key = str(raw.get("id") or f"{raw.get('detector')}|{raw.get('layer')}|{raw.get('step_lo')}|{raw.get('title')}")
            signature = (raw.get("state"), raw.get("severity"), raw.get("step_hi"))
            with self._lock:
                if self._seen.get(key) == signature:
                    continue
                self._seen[key] = signature
            finding = APIObject(dict(raw))
            for callback in list(self._callbacks):
                try:
                    callback(finding)
                except Exception:  # noqa: BLE001
                    logger.warning("Kaimei: an on_finding callback raised.", exc_info=True)
            policy = self._policy
            wanted = policy["stop_on"] if policy else set()
            if policy and (raw.get("detector") in wanted or "*" in wanted) and raw.get("state") in (None, "open"):
                self._auto_stop(raw)

    def _auto_stop(self, finding: Mapping[str, Any]) -> None:
        with self._lock:
            if self._stop_requested:
                return
            self._stop_requested = True
        payload = {"detector": finding.get("detector"), "finding": finding.get("id"), "title": finding.get("title")}
        self._append(("e", {"kind": "auto_stop", "step": self._step, "time": now_ms(), "payload": json_safe(payload)}))
        self._say(f"stopping run {self.id}: {finding.get('title')} ({finding.get('detector')}).")
        self._want_stop_checkpoint(f"stop-{finding.get('detector')}")

    def _want_stop_checkpoint(self, label: str) -> None:
        policy = self._policy
        if policy and policy.get("checkpoint_on_stop") and self._stop_checkpoint is None:
            self._stop_checkpoint = label

    def _checkpoint_on_stop(self) -> None:
        with self._lock:
            label, self._stop_checkpoint = self._stop_checkpoint, None
        if label is None or self._closed:
            return
        if self._last_model is None:
            warn_once(
                "stop-checkpoint-no-model",
                "Kaimei: policy(checkpoint_on_stop=True) has no model to checkpoint; call run.watch(model) or "
                "run.checkpoint(model) once.",
            )
            return
        self.checkpoint(self._last_model, label=label, upload="auto")

    # --- the journal thread ---------------------------------------------------------------------------------------

    def _flush(self, final: bool = False) -> None:
        found: List[Dict[str, Any]] = []
        with self._flush_lock:
            with self._lock:
                items, self._items = self._items, []
            if items:
                try:
                    records = self._pack(items, found, final)
                except Exception:  # noqa: BLE001
                    logger.warning("Kaimei: could not pack %d items of run %s.", len(items), self.id, exc_info=True)
                    records = []
                if records:
                    try:
                        self._journal.append(records)
                        self._dirty = True
                    except Exception as exc:  # noqa: BLE001 - a full disk must not stop training
                        warn_once(f"journal-write:{self.id}", "Kaimei: can't write run %s's journal: %s", self.id, exc)
            now = time.monotonic()
            if self._dirty or final:
                fsync = final or now - self._last_fsync >= FSYNC_SECONDS
                try:
                    self._journal.flush(fsync=fsync)
                except Exception:  # noqa: BLE001
                    pass
                if fsync:
                    self._last_fsync = now
                self._dirty = False
        if found:
            # Outside the flush lock: a callback may log, or even finish the run.
            self._dispatch_findings([dict(f, source="client", state="open") for f in found])
        if items and self._uploader is not None:
            _uploads.UPLOADS.wake()

    def _pack(self, items: List[tuple], found: List[Dict[str, Any]], final: bool = False) -> List[bytes]:
        refs = [i for i, item in enumerate(items) if item[0] == "s" and isinstance(item[4], Deferred)]
        if refs:
            values = resolve_many([items[i][4] for i in refs])
            dropped = set()
            for i, value in zip(refs, values):
                if value is None:  # a finite-only value that wasn't: no point
                    dropped.add(i)
                    continue
                tag, key, step, moment, _ref = items[i]
                items[i] = (tag, key, step, moment, value)
            if dropped:
                items = [item for i, item in enumerate(items) if i not in dropped]
        scalars: Dict[str, Tuple[List[int], List[int], List[float]]] = {}
        dists: List[Dict[str, Any]] = []
        matrices: List[Tuple[str, List[str], int, int, List[float]]] = []
        media: List[tuple] = []
        lists: Dict[str, List[Any]] = {"events": [], "console": [], "findings": [], "defines": []}
        summary: Dict[str, Any] = {}
        patch: Dict[str, Any] = {}
        landscapes: List[Dict[str, Any]] = []
        finish: Optional[Dict[str, Any]] = None
        actions: List[bytes] = []
        last = self._last_values
        for item in items:
            tag = item[0]
            if tag == "K":
                self._unpack_capture(item[1], scalars, dists, matrices, lists)
            elif tag == "L":
                landscapes.append(item[1])
            elif tag == "s":
                entry = scalars.get(item[1])
                if entry is None:
                    entry = scalars[item[1]] = ([], [], [])
                entry[0].append(int(item[2]))
                entry[1].append(int(item[3]))
                entry[2].append(float(item[4]))
                seen = last.get(item[1])
                if seen is None or int(item[2]) >= seen[0]:
                    last[item[1]] = (int(item[2]), float(item[4]))
            elif tag in ("k", "P", "R"):
                self._pack_understanding(item, actions, lists["events"])
            elif tag == "A":
                actions.append(json_record(T_ARTIFACT, json_safe(item[1])))
            elif tag == "U":
                actions.append(json_record(T_ARTIFACT_USE, json_safe(item[1])))
            elif tag == "a":
                try:
                    quantiles, hist = distribution(item[4])
                except Exception as exc:  # noqa: BLE001
                    warn_once(f"dist:{item[1]}", "Kaimei: couldn't summarise %s as a distribution: %s", item[1], exc)
                    continue
                dists.append({"key": item[1], "step": item[2], "time": item[3], "quantiles": quantiles, "hist": hist})
            elif tag == "q":
                quantiles, hist = item[4]
                dists.append({"key": item[1], "step": item[2], "time": item[3], "quantiles": quantiles, "hist": hist})
            elif tag == "m":
                media.append(item)
            elif tag == "e":
                lists["events"].append(item[1])
            elif tag == "c":
                lists["console"].append(item[1])
            elif tag == "f":
                lists["findings"].append(item[1])
            elif tag == "d":
                lists["defines"].append(item[1])
            elif tag == "u":
                summary.update(item[1])
            elif tag == "p":
                _merge_patch(patch, item[1])
            elif tag == "x":
                finish = item[1]
        if scalars or matrices or final:
            # The health checks see the whole history kept so far; at the end, whatever is pending is checked.
            checked = self._health.check(scalars, force=final, matrices=matrices)
            if checked:
                lists["findings"].extend(checked)
                found.extend(checked)
        records: List[bytes] = []
        if scalars:
            records.extend(_scalar_records(scalars))
        if matrices:
            records.extend(_matrix_records(matrices))
        for start in range(0, len(dists), 100):
            records.append(dists_record(dists[start : start + 100]))
        if any(lists.values()) or summary:
            records.extend(_item_records(lists, summary))
        if patch:
            records.append(json_record(T_PATCH, json_safe(patch)))
        for body in landscapes:
            records.append(json_record(T_LANDSCAPE, json_safe(body)))
        for item in media:
            record = self._file_record(item)
            if record is not None:
                records.append(record)
        records.extend(actions)
        if finish is not None:
            records.append(json_record(T_FINISH, json_safe(finish)))
        return records

    def _pack_understanding(self, item: tuple, actions: List[bytes], events: List[Any]) -> None:
        """A checkpoint (``k``), probe set (``P``) or probe results (``R``) item, as its journal record."""
        tag = item[0]
        try:
            if tag == "k":
                header = dict(item[1])
                header["metrics"] = metrics_at(self._last_values, int(header["step"]), header.get("metrics") or {})
                actions.append(json_record(T_CHECKPOINT, json_safe(header)))
                payload = {"ref": header["ref"], "label": header.get("label"), "upload": header.get("upload")}
                if header.get("local_path"):
                    payload["path"] = header["local_path"]
                events.append({"kind": "checkpoint", "step": header["step"], "time": header["time"], "payload": payload})
            elif tag == "P":
                probe = item[1]
                actions.append(json_record(T_PROBE_SET, json_safe(probe.record())))
            else:
                probe, info, raw = item[1], item[2], item[3]
                predictions, losses = probe.results(raw)
                if not probe.registered:
                    probe.registered = True
                    actions.append(json_record(T_PROBE_SET, json_safe(probe.record())))
                body = {"probe": probe.ref, **info, "predictions": predictions, "losses": losses}
                actions.append(json_record(T_PROBE_RESULTS, json_safe(body)))
                # What the same forward pass read of a layer (run.probe(embed=)), as a record of its own after them.
                embeddings = probe.embedding_record(item[4], info) if len(item) > 4 else None
                if embeddings is not None:
                    actions.append(embeddings)
        except Exception as exc:  # noqa: BLE001 - one bad evaluation never costs the rest of the flush
            warn_once(f"understanding:{tag}:{type(exc).__name__}", "Kaimei: couldn't record a %s: %s", {"k": "checkpoint", "P": "probe set", "R": "probe evaluation"}[tag], exc)

    def _unpack_capture(
        self,
        resolve: Callable[[], Dict[str, Any]],
        scalars: Dict[str, Tuple[List[int], List[int], List[float]]],
        dists: List[Dict[str, Any]],
        matrices: List[Tuple[str, List[str], int, int, List[float]]],
        lists: Dict[str, List[Any]],
    ) -> None:
        """Read one capture's numbers (here, on the journal thread) into this flush's records."""
        try:
            got = resolve()
        except Exception as exc:  # noqa: BLE001 - a capture that can't be read is skipped, never fatal
            warn_once(f"capture-read:{type(exc).__name__}", "Kaimei: a per-layer capture couldn't be read: %s", exc)
            return
        for key, step, moment, value in got.get("scalars") or []:
            entry = scalars.get(key)
            if entry is None:
                entry = scalars[key] = ([], [], [])
            entry[0].append(int(step))
            entry[1].append(int(moment))
            entry[2].append(float(value))
        for key, step, moment, quantiles, hist in got.get("dists") or []:
            dists.append({"key": key, "step": step, "time": moment, "quantiles": quantiles, "hist": hist})
        matrices.extend(got.get("matrices") or [])
        lists["events"].extend(got.get("events") or [])

    def _before_end(self) -> None:
        """What the run's end computes first: landscapes asked for ``at="end"``; then the capture engines stop and
        say what they cost."""
        scheduler = getattr(self, "_landscapes", None)
        if scheduler is not None:
            try:
                scheduler.at_end()
            except Exception:  # noqa: BLE001
                logger.warning("Kaimei: a landscape for the run's end failed.", exc_info=True)
        try:
            from .capture.internals import stop_all

            stop_all(self)
        except Exception:  # noqa: BLE001
            logger.debug("Kaimei: stopping the capture engines failed.", exc_info=True)

    def _file_record(self, item: tuple) -> Optional[bytes]:
        _tag, key, step, moment, media = item
        try:
            content, extension, content_type = media.encode()
        except Exception as exc:  # noqa: BLE001
            warn_once(f"media:{key}", "Kaimei: couldn't encode %s at step %s: %s", key, step, exc)
            return None
        # Over 16 MB it waits in the journal for object storage (the uploader keeps it there if the API has none).
        if len(content) > MAX_OBJECT_BYTES:
            warn_once(f"media-size:{key}", "Kaimei: %s at step %s is over 5 GB; skipped.", key, step)
            return None
        folder = self.dir / FILES_DIR
        folder.mkdir(exist_ok=True)
        self._file_count += 1
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", str(key)).strip("_")[:80] or "file"
        name = f"{safe}-{step}{extension}"
        path = folder / f"{self._file_count:06d}-{uuid.uuid4().hex[:6]}-{name}"
        path.write_bytes(content)
        info: Dict[str, Any] = {
            "path": f"{FILES_DIR}/{path.name}",
            "kind": media.kind,
            "key": key,
            "name": name,
            "step": int(step),
            "time": int(moment),
            "size": len(content),
            "sha256": hashlib.sha256(content).hexdigest(),
            "content_type": content_type,
        }
        caption = getattr(media, "caption", None)
        if caption:
            info["caption"] = str(caption)
        if getattr(media, "upload", "auto") == "object":
            info["upload"] = "object"
        return json_record(T_FILE, info)

    def _touch_locks(self) -> None:
        self._writer_lock.refresh()
        if self._uploader is not None:
            self._uploader.lock.refresh()

    def _system(self, sample: Mapping[str, float]) -> None:
        prefix = "system/" if self.rank == 0 else f"system/rank{self.rank}/"
        self._log_internal({prefix + key: value for key, value in sample.items()}, gate=False)

    # --- the end --------------------------------------------------------------------------------------------------

    def finish(
        self,
        status: Optional[str] = None,
        *,
        model: Any = None,
        summary: Optional[Mapping[str, Any]] = None,
        exit_code: Optional[int] = None,
        wait: bool = True,
        timeout: Optional[float] = None,
        _exit: Optional[Dict[str, Any]] = None,
    ) -> None:
        """End the run: ``status`` is ``finished`` (or ``stopped`` when a stop was asked for), ``failed``,
        ``crashed`` or ``stopped``. ``model`` links it to an existing Kaimei model (slug, id or model object).

        Live runs send what is left; ``after`` runs upload everything now with a progress bar; offline runs say
        how to ``kaimei sync`` them. With ``wait=False`` the upload goes on in the background (and the process
        waits for it at exit). Never raises."""
        try:
            with self._lock:
                if self._finishing or os.getpid() != self._pid:
                    return
                self._finishing = True
            if status is None:
                status = "stopped" if self._stop_requested else "finished"
            if status not in RUN_STATUSES:
                warn_once(f"status:{status}", "Kaimei: %r isn't a run status; finishing as finished.", status)
                status = "finished"
            self._before_end()
            if summary:
                self.summary.update(summary)
            if self._stop_checkpoint is not None:
                self._checkpoint_on_stop()
            exit_body = _exit or {"code": int(exit_code or 0), "exception": None, "message": None, "traceback": None}
            body = {
                "status": status,
                "ended_at": iso(),
                "exit": exit_body,
                "summary": json_safe(self.summary.as_dict()),
                "model": model_ref(model),
            }
            with self._lock:
                self._sealed = True
                handed = not wait and not self._env_done
                if handed:
                    # A short run still gets its environment (packages and git take a moment to read the first time
                    # in a process), but wait=False never waits for it: the environment thread ends the run.
                    self._end_after_env = (body, timeout)
            if handed:
                return
            if self._env_thread is not None and not self._env_done:
                self._env_thread.join(timeout=10.0)
            self._end(body, wait, timeout)
        except Exception:  # noqa: BLE001
            logger.warning("Kaimei: finishing run %s failed; its journal is at %s.", self.id, self.dir, exc_info=True)

    def _end(self, body: Dict[str, Any], wait: bool = False, timeout: Optional[float] = None) -> None:
        """The run's last record, its journal closed and its upload finished (or handed to the upload thread)."""
        try:
            with self._lock:
                if self._closed:
                    return
                self._closed = True
                self._items.append(("x", body))
            if self._console_on:
                _console.uninstall()
            _JOURNAL.remove(self)
            self._flush(final=True)
            self._journal.close()
            self._writer_lock.release()
            _forget(self)
            if self._dropped:
                logger.warning("Kaimei: run %s dropped %d points while the journal was far behind.", self.id, self._dropped)
            self._upload_at_end(wait, timeout)
        except Exception:  # noqa: BLE001
            logger.warning("Kaimei: finishing run %s failed; its journal is at %s.", self.id, self.dir, exc_info=True)

    def _settle(self) -> None:
        """At exit: an end left to the environment thread happens now (that thread dies with the process)."""
        thread = self._env_thread
        if thread is not None and self._end_after_env is not None:
            thread.join(timeout=10.0)
        with self._lock:
            pending, self._end_after_env = self._end_after_env, None
        if pending is not None:
            self._end(pending[0], False, pending[1])

    def _upload_at_end(self, wait: bool, timeout: Optional[float]) -> None:
        uploader = self._uploader
        if uploader is None:
            if self.sync == "offline" or self._no_key:
                self._say(f"run {self.id} is in {self.dir}. Upload it with: kaimei sync \"{self.dir}\"")
            return
        _uploads.UPLOADS.remove(uploader)
        uploader.finishing = True
        if not wait:
            _uploads.UPLOADS.add(uploader)
            return
        total = uploader.remaining_points()
        show = not self._quiet and (self.sync == "after" or total > 5 * LIVE_POINTS)
        progress = Progress(total, self.id, stream=self._stderr, enabled=show)
        ok = uploader.drain(timeout=timeout, progress=progress)
        progress.close(ok, uploader.disabled or "")
        uploader.lock.release()
        uploader.done.set()
        if not ok:
            # Why uploading stopped was said when it happened; here, only what to do about it.
            reason = "" if uploader.disabled else " (Kaimei did not take it in time)"
            self._say(f"run {self.id} isn't fully uploaded{reason}. Send the rest with: kaimei sync \"{self.dir}\"")

    def __enter__(self) -> "Run":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc_type is None:
            self.finish()
        else:
            status = "stopped" if issubclass(exc_type, KeyboardInterrupt) else "failed"
            self.finish(status=status, _exit=exit_info(exc_type, exc, tb))


# --- helpers --------------------------------------------------------------------------------------------------------


def exit_info(exc_type: Any, exc: Any, tb: Any) -> Dict[str, Any]:
    """The finish body's ``exit`` for an exception: its type, message and last traceback lines, tokens scrubbed."""
    try:
        lines = "".join(traceback.format_exception(exc_type, exc, tb)).splitlines()[-40:]
    except Exception:  # noqa: BLE001
        lines = []
    interrupted = isinstance(exc_type, type) and issubclass(exc_type, KeyboardInterrupt)
    return {
        "code": 130 if interrupted else 1,
        "exception": getattr(exc_type, "__name__", str(exc_type)),
        "message": scrub_text(str(exc))[:4000],
        "traceback": scrub_text("\n".join(lines))[-16000:],
    }


def _whole_steps(value: Any) -> int:
    """A run's expected length: a whole number of steps, 1 or more."""
    try:
        count = int(value)
        if isinstance(value, bool) or count != value or count < 1:
            raise ValueError(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"A run's expected steps (total_steps) are a whole number, 1 or more, not {value!r}.") from None
    return count


def _plain(value: Any) -> Dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, Mapping):
        return dict(value)
    if hasattr(value, "to_container"):
        try:
            return dict(value.to_container(resolve=True))
        except Exception:  # noqa: BLE001
            pass
    if hasattr(value, "__dataclass_fields__"):
        import dataclasses

        return dataclasses.asdict(value)
    if hasattr(value, "to_dict"):
        try:
            return dict(value.to_dict())
        except Exception:  # noqa: BLE001
            pass
    if hasattr(value, "__dict__"):
        return {k: v for k, v in vars(value).items() if not k.startswith("_")}
    raise TypeError(f"config is a mapping (or a Namespace, dataclass or object with fields), not {type(value).__name__}")


def model_ref(model: Any) -> Optional[str]:
    """A registered model as the API takes it: its slug or id, from a string or a model object (or mapping) a call
    returned; ``None`` stays ``None``."""
    if model is None:
        return None
    if isinstance(model, str):
        return model.strip() or None
    for key in ("id", "slug"):
        found = model.get(key) if isinstance(model, Mapping) else getattr(model, key, None)
        if isinstance(found, str) and found:
            return found
    raise TypeError(f"A model is its slug or id, or a model object, not {type(model).__name__}.")


def _merge_patch(into: Dict[str, Any], changes: Mapping[str, Any]) -> None:
    for key, value in changes.items():
        if key in ("config", "environment") and isinstance(value, Mapping) and isinstance(into.get(key), dict):
            into[key].update(value)
        elif key in ("config", "environment") and isinstance(value, Mapping):
            into[key] = dict(value)
        else:
            into[key] = value


def _scalar_records(scalars: Mapping[str, Tuple[List[int], List[int], List[float]]]) -> List[bytes]:
    out: List[bytes] = []
    batch: List[Tuple[str, List[int], List[int], List[float]]] = []
    count = 0
    for key, (steps, times, values) in scalars.items():
        start = 0
        while start < len(values):
            end = min(len(values), start + RECORD_POINTS - count)
            batch.append((key, steps[start:end], times[start:end], values[start:end]))
            count += end - start
            start = end
            if count >= RECORD_POINTS:
                out.append(scalars_record(batch))
                batch, count = [], 0
    if batch:
        out.append(scalars_record(batch))
    return out


def _matrix_records(rows: Sequence[Tuple[str, List[str], int, int, List[float]]]) -> List[bytes]:
    """Capture rows as matrix records: rows of one key and one column list together, at most ``RECORD_POINTS``
    cells a record (and at least one row)."""
    groups: Dict[Tuple[str, Tuple[str, ...]], Tuple[List[int], List[int], List[List[float]]]] = {}
    for key, layers, step, moment, values in rows:
        entry = groups.get((key, tuple(layers)))
        if entry is None:
            entry = groups[(key, tuple(layers))] = ([], [], [])
        entry[0].append(int(step))
        entry[1].append(int(moment))
        entry[2].append([float(v) for v in values])
    out: List[bytes] = []
    for (name, columns), (steps, times, table) in groups.items():
        per = max(1, RECORD_POINTS // max(1, len(columns)))
        for start in range(0, len(steps), per):
            out.append(
                matrix_record(name, list(columns), steps[start : start + per], times[start : start + per], table[start : start + per])
            )
    return out




def _item_records(lists: Dict[str, List[Any]], summary: Dict[str, Any]) -> List[bytes]:
    out: List[bytes] = []
    first = True
    while True:
        head: Dict[str, Any] = {}
        for name in list(lists):
            values = lists[name]
            if values:
                head[name] = values[:1000]
                lists[name] = values[1000:]
        if first and summary:
            head["summary"] = summary
        first = False
        if not head:
            return out
        out.append(json_record(T_ITEMS, json_safe(head)))


def _last_step(directory: Path) -> int:
    last = -1
    for record in JournalReader(directory).records():
        if record.type == T_SCALARS:
            for _key, steps, _times, _values in decode_scalars(record):
                if steps:
                    last = max(last, max(steps))
        elif record.type == T_ITEMS and isinstance(record.header, dict):
            for item in record.header.get("events") or []:
                if isinstance(item, dict) and isinstance(item.get("step"), int):
                    last = max(last, item["step"])
    return last


def _fingerprint(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    digest = hashlib.sha256()
    if isinstance(value, (bytes, bytearray, memoryview)):
        digest.update(bytes(value))
    elif isinstance(value, Path):
        with open(value, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
    elif type(value).__module__.split(".", 1)[0] == "pandas":
        import pandas as pd

        digest.update(pd.util.hash_pandas_object(value, index=True).values.tobytes())
        digest.update(repr(list(getattr(value, "columns", []))).encode())
    elif hasattr(value, "tobytes") and hasattr(value, "dtype"):
        digest.update(str(value.dtype).encode() + repr(tuple(value.shape)).encode())
        digest.update(value.tobytes())
    else:
        digest.update(repr(value).encode("utf-8", "replace"))
    return "sha256:" + digest.hexdigest()


def _guess_framework() -> Optional[str]:
    for module, name in _FRAMEWORKS:
        if module in sys.modules:
            return name
    return None


def _env_int(*names: str) -> Optional[int]:
    for name in names:
        value = os.environ.get(name, "").strip()
        if value.isdigit():
            return int(value)
    return None


def _distributed(rank: Optional[int], world_size: Optional[int]) -> Tuple[int, int]:
    found_rank = rank if rank is not None else _env_int("RANK", "SLURM_PROCID", "OMPI_COMM_WORLD_RANK", "PMI_RANK")
    found_world = (
        world_size
        if world_size is not None
        else _env_int("WORLD_SIZE", "SLURM_NTASKS", "OMPI_COMM_WORLD_SIZE", "PMI_SIZE")
    )
    return int(found_rank or 0), max(1, int(found_world or 1))


#: How long a rank waits for rank 0's run id in the job's store, and to reach that store.
STORE_WAIT = 60.0
STORE_CONNECT = 10.0
_store_asks = 0


def _shared_id(world_size: int, rank: int = 0) -> Optional[str]:
    """Every rank of one distributed job gets the same run id, so they join one run: derived from the launcher's job
    id (``torchrun --rdzv-id``, SLURM), else rank 0's own, shared through the job's store (plain ``torchrun`` sets
    ``TORCHELASTIC_RUN_ID`` to ``none``). None when there is neither."""
    if world_size <= 1:
        return None
    elastic = os.environ.get("TORCHELASTIC_RUN_ID")
    job = os.environ.get("SLURM_JOB_ID")
    if elastic and elastic != "none":
        seed = f"torchelastic-{elastic}"
    elif job:
        seed = f"slurm-{job}-{os.environ.get('SLURM_STEP_ID', '')}"
    else:
        return _store_id(rank)
    return "run_" + hashlib.sha256(seed.encode()).hexdigest()[:20]


def _store_id(rank: int) -> Optional[str]:
    """Rank 0's new run id, set in the job's key-value store (the default process group's, or the one torchrun's
    agent keeps for its workers), and read there by the other ranks (each waits up to ``STORE_WAIT`` seconds for
    it). The n-th ``init`` of each rank shares the n-th id. None without a store, or when the id doesn't come."""
    global _store_asks
    if "torch" not in sys.modules:
        return None  # nothing is imported to find out
    try:
        import datetime

        import torch.distributed as dist

        if not dist.is_available():
            return None
        if dist.is_initialized():
            store = dist.distributed_c10d._get_default_store()
        elif os.environ.get("TORCHELASTIC_USE_AGENT_STORE") == "True" and os.environ.get("MASTER_PORT", "").isdigit():
            address, port = os.environ.get("MASTER_ADDR") or "127.0.0.1", int(os.environ["MASTER_PORT"])
            timeout = datetime.timedelta(seconds=STORE_CONNECT)
            try:
                store = dist.TCPStore(address, port, is_master=False, timeout=timeout, use_libuv=False)
            except TypeError:  # a PyTorch before use_libuv
                store = dist.TCPStore(address, port, is_master=False, timeout=timeout)
        else:
            return None
        with _state:
            _store_asks += 1
            asked = _store_asks
        attempt = os.environ.get("TORCHELASTIC_RESTART_COUNT", "0")
        shared = dist.PrefixStore(f"kaimei/attempt_{attempt}/", store)
        key = f"run_id/{asked}"
        if rank == 0:
            mine = new_run_id()
            shared.set(key, mine)
            return mine
        shared.wait([key], datetime.timedelta(seconds=STORE_WAIT))
        found = shared.get(key).decode("utf-8")
        return found if RUN_ID_RE.match(found) else None
    except Exception:  # noqa: BLE001 - no store, or no answer in time: the caller says what that means
        logger.debug("Kaimei: rank %d couldn't share rank 0's run id.", rank, exc_info=True)
        return None


# --- the current run --------------------------------------------------------------------------------------------------


def current_run() -> Optional[Run]:
    """The run ``kaimei.log`` writes to: this thread's (an Optuna trial's), else the one ``init`` made last."""
    run = getattr(_local, "run", None)
    return run if run is not None else _current


def _set_current(run: Optional[Run]) -> None:
    global _current
    with _state:
        _current = run


def _forget(run: Run) -> None:
    global _current
    with _state:
        if run in _open_runs:
            _open_runs.remove(run)
        if _current is run:
            _current = None
    if getattr(_local, "run", None) is run:
        _local.run = None


@contextmanager
def thread_run(run: Run) -> Iterator[Run]:
    """Make ``run`` this thread's current run for a block (used for runs that live inside a loop, like trials)."""
    previous = getattr(_local, "run", None)
    _local.run = run
    try:
        yield run
    finally:
        _local.run = previous


def _console_sink(stream: str, text: str) -> None:
    run = current_run()
    if run is not None and run._console_on:
        run._console_line(stream, text)


def init(project: Optional[str] = None, **kwargs: Any) -> Run:
    """Start a training run and make it the current one. A run still open from an earlier ``init`` is finished
    first (its upload goes on in the background). See :class:`kaimei.train.Run` for every parameter; the common
    ones are ``project``, ``name``, ``config``, ``sync`` (``"live"``, ``"after"`` or ``"offline"``), ``detail``,
    ``group``, ``tags``, ``dir``, ``id``/``resume``, ``sweep`` (a sweep's id: the run is one of its trials) and
    ``model`` (a registered model's slug or id, or the model object: the run is on that model's Training tab from the
    start; ``run.link_model`` changes it later).

    Inside ``kaimei.sweep_agent``'s function, the run is the agent's trial: ``config`` holds the trial's values (over any
    given) and ``sweep`` is set."""
    previous = _current
    if previous is not None and not previous.finished and getattr(_local, "run", None) is None:
        previous.finish(wait=False)
    from . import sweeps

    trial = sweeps.take_pending()
    if trial is None:
        return Run(project, **kwargs)
    kwargs["config"] = {**_plain(kwargs.get("config")), **trial.params}
    kwargs.setdefault("sweep", trial.sweep_id)
    trial.run = Run(project if project is not None else trial.project, **kwargs)
    return trial.run


def log(data: Mapping[str, Any], step: Optional[int] = None, epoch: Optional[Any] = None, commit: bool = True) -> None:
    """``log`` on the current run (see :meth:`Run.log`). Without one it does nothing and says so once."""
    run = current_run()
    if run is None:
        warn_once("log-no-run", "Kaimei: kaimei.log was called with no run; call kaimei.init() first.")
        return
    run.log(data, step=step, epoch=epoch, commit=commit)


def finish(status: Optional[str] = None, **kwargs: Any) -> None:
    """Finish the current run (see :meth:`Run.finish`)."""
    run = current_run()
    if run is not None:
        run.finish(status, **kwargs)


# --- the process: journal thread, exit, fork ---------------------------------------------------------------------------


class _JournalWorker:
    """One daemon thread per process: every second it writes each open run's buffer to its journal, keeps the runs'
    locks fresh, and every 10 seconds samples the hardware."""

    def __init__(self) -> None:
        self._runs: List[Run] = []
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._sampler: Optional[Sampler] = None
        self._last_hardware = 0.0
        self._last_touch = 0.0

    def add(self, run: Run) -> None:
        with self._lock:
            self._runs.append(run)
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._loop, name="kaimei-journal", daemon=True)
                self._thread.start()

    def remove(self, run: Run) -> None:
        with self._lock:
            if run in self._runs:
                self._runs.remove(run)

    def wake(self) -> None:
        self._wake.set()

    def runs(self) -> List[Run]:
        with self._lock:
            return list(self._runs)

    def _loop(self) -> None:
        while True:
            self._wake.wait(FLUSH_SECONDS)
            self._wake.clear()
            runs = self.runs()
            for run in runs:
                try:
                    run._flush()
                except Exception:  # noqa: BLE001
                    logger.debug("Kaimei: flushing a run failed.", exc_info=True)
            now = time.monotonic()
            if now - self._last_touch >= LOCK_TOUCH_SECONDS:
                self._last_touch = now
                for run in runs:
                    run._touch_locks()
            sampled = [run for run in runs if run._hardware]
            if sampled:
                try:
                    if self._sampler is None:
                        self._sampler = Sampler()
                        self._last_hardware = now
                    elif now - self._last_hardware >= HARDWARE_INTERVAL:
                        self._last_hardware = now
                        sample = self._sampler.sample()
                        if sample:
                            for run in sampled:
                                run._system(sample)
                except Exception:  # noqa: BLE001
                    logger.debug("Kaimei: hardware sampling failed.", exc_info=True)

    def _reset(self) -> None:
        self._runs = []
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._thread = None


_JOURNAL = _JournalWorker()


def _install_process_hooks() -> None:
    global _hooks_installed
    with _state:
        if _hooks_installed:
            return
        _hooks_installed = True
    atexit.register(_at_exit)
    previous = sys.excepthook

    def hook(exc_type: Any, exc: Any, tb: Any) -> None:
        global _last_exception
        _last_exception = (exc_type, exc, tb)
        previous(exc_type, exc, tb)

    sys.excepthook = hook
    if hasattr(os, "register_at_fork"):
        os.register_at_fork(after_in_child=_after_fork)


def _at_exit() -> None:
    """Finish what is still open (failed when the program died of an exception), then wait for uploads."""
    exc = _last_exception
    for run in list(_open_runs):
        if os.getpid() != run._pid:
            continue
        if exc is not None:
            status = "stopped" if isinstance(exc[0], type) and issubclass(exc[0], KeyboardInterrupt) else "failed"
            run.finish(status, _exit=exit_info(*exc))
        else:
            run.finish()
        run._settle()
    if _uploads.UPLOADS.pending():
        _uploads.UPLOADS.wait_all(stall=60.0)


def _after_fork() -> None:
    """In a forked child (a data-loader worker), the parent's runs are not this process's to write or finish."""
    global _current, _state, _open_runs
    _state = threading.RLock()
    _current = None
    _open_runs = []
    _local.__dict__.clear()
    _JOURNAL._reset()
    _uploads.UPLOADS = _uploads.UploadWorker()
    _console.disable_in_child()


__all__ = ["Config", "Run", "Summary", "current_run", "exit_info", "finish", "init", "log", "thread_run"]

"""W&B's API on Kaimei: move a W&B script by changing one line.

::

    import kaimei.compat.wandb as wandb          # was: import wandb

    wandb.init(project="credit-risk", config={"lr": 3e-4})
    wandb.define_metric("val/auc", goal="maximize")
    for step in range(1000):
        wandb.log({"train/loss": loss, "samples": wandb.Image(batch[0])})
    wandb.finish()

Libraries that import ``wandb`` themselves (the Hugging Face trainer with ``report_to="wandb"``, a script you
don't want to edit) are caught by :func:`install`, which makes ``import wandb`` and
``importlib.util.find_spec("wandb")`` resolve to this module::

    import kaimei.compat.wandb
    kaimei.compat.wandb.install()                 # before the trainer is made

What maps: ``init`` (project, name, config, tags, notes, group, job_type, id and resume, ``mode="offline"`` and
``"disabled"``, ``sync_tensorboard``), ``log`` (numbers, tensors, arrays, ``Image``, ``Histogram``, ``Table``;
``step`` and ``commit`` as W&B reads them; ``define_metric(step_metric=...)`` picks the step), ``config``,
``summary``, ``define_metric`` (``goal`` becomes the series' goal), ``watch`` (the module tree, and internals when
the run captures them), ``alert`` (a finding of your own), ``finish``, ``run`` with its attributes, and sweeps
(``sweep`` makes a Kaimei sweep from the same configuration, ``agent`` runs its trials: the function's
``wandb.init()`` starts the trial's run and ``wandb.config`` holds its values). Runs made here have
``source: "wandb"``. Anything else (artifacts, ``wandb.plot``, ``Video``, ...) warns once and does nothing: it never
stops training.
the run captures them), ``alert`` (a finding of your own), ``finish``, ``run`` with its attributes, and artifacts
(``Artifact`` with ``add_file``, ``add_dir`` and ``add_reference``, ``run.log_artifact(artifact, aliases=)``,
``run.use_artifact("name:alias")`` and ``artifact.download(root=)``, as Kaimei artifact versions). Runs made here
have ``source: "wandb"``. Anything else (``wandb.plot``, sweeps, ``Video``, ...) warns once and does nothing: it
never stops training.

``tee=True`` (on :func:`init`, :func:`install` or :func:`configure`, or ``KAIMEI_WANDB_TEE=1``) also sends every
call to the real ``wandb``, so a team can run both for a while without changing its code twice. :func:`configure`
passes options to the Kaimei runs this makes (``client=``, ``dir=``, ``sync=``, ``project=``, ...).
"""

from __future__ import annotations

import contextlib
import fnmatch
import hashlib
import importlib
import importlib.abc
import importlib.machinery
import os
import re
import sys
import threading
import types
from typing import (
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
)

from ..train._util import log as _log
from ..train._util import now_ms as _now_ms
from ..train._util import warn_once as _warn_once

#: What ``wandb.__version__`` says here: the W&B API this module follows, marked as Kaimei's.
__version__ = "0.19.0+kaimei"

_SELF = sys.modules[__name__]
_lock = threading.RLock()
_options: Dict[str, Any] = {}
_tee = os.environ.get("KAIMEI_WANDB_TEE", "").strip().lower() in ("1", "true", "yes")
_real: Optional[types.ModuleType] = None
_saved: Optional[Dict[str, Any]] = None
_finder: Optional["_StubFinder"] = None
_preinit: Dict[str, Any] = {}

#: The current run (``wandb.run``), or None.
run: Optional["Run"] = None

_RUN_ID = re.compile(r"^[a-z0-9]{8,64}$")


# --- things Kaimei doesn't do ------------------------------------------------------------------------------------------


def _say_unsupported(name: str) -> None:
    _warn_once(
        f"wandb-unsupported:{name}",
        "Kaimei: wandb.%s isn't supported by kaimei.compat.wandb; it does nothing here.",
        name,
    )


class _Unsupported:
    """Stands in for any W&B call or attribute Kaimei doesn't do: callable, attribute-able, empty, falsy."""

    def __init__(self, name: str) -> None:
        object.__setattr__(self, "_name", name)

    def __call__(self, *args: Any, **kwargs: Any) -> "_Unsupported":
        return _Unsupported(f"{self._name}()")

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        return _Unsupported(f"{self._name}.{name}")

    def __setattr__(self, name: str, value: Any) -> None:
        pass

    def __bool__(self) -> bool:
        return False

    def __iter__(self) -> Iterator[Any]:
        return iter(())

    def __len__(self) -> int:
        return 0

    def __enter__(self) -> "_Unsupported":
        return self

    def __exit__(self, *exc: Any) -> None:
        return None

    def __repr__(self) -> str:
        return f"<unsupported wandb.{self._name}>"


class _UnsupportedObject:
    """Instances of the W&B classes Kaimei doesn't do (``Video``, ``Audio``, ``Artifact``, ...)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        _say_unsupported(type(self).__name__)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        return _Unsupported(f"{type(self).__name__}.{name}")


_classes: Dict[str, type] = {}


def _unsupported_class(name: str) -> type:
    with _lock:
        made = _classes.get(name)
        if made is None:
            made = _classes[name] = type(name, (_UnsupportedObject,), {"__module__": "wandb"})
        return made


def _unsupported(name: str) -> Any:
    if name[:1].isupper():
        return _unsupported_class(name)
    _say_unsupported(name)
    return _Unsupported(name)


class Error(Exception):
    """W&B's base error (raised by nothing here; kept so ``except wandb.Error`` works)."""


class UsageError(Error):
    pass


class CommError(Error):
    pass


class _ConfigError(Error):
    pass


class _RunDisabled:
    pass


class AlertLevel:
    INFO = "INFO"
    WARN = "WARN"
    ERROR = "ERROR"


class Settings(dict):
    """Accepted and kept; Kaimei reads none of it."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        return self.get(name)


class Artifact:
    """``wandb.Artifact``: files gathered with ``add_file``, ``add_dir`` and ``add_reference`` (a URI recorded, never
    fetched), logged with ``run.log_artifact(artifact, aliases=[...])`` as a Kaimei artifact version. The files are
    read when it is logged. Anything else W&B's artifacts do warns once and does nothing."""

    def __init__(
        self,
        name: str,
        type: str,
        description: Optional[str] = None,
        metadata: Optional[Mapping[str, Any]] = None,
        incremental: bool = False,
        use_as: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        self.name = str(name)
        self.type = str(type)
        self.description = description
        self.metadata: Dict[str, Any] = dict(metadata or {})
        self.aliases: List[str] = []
        self.version: Optional[str] = None
        self.digest: Optional[str] = None
        self.id: Optional[str] = None
        self._files: List[Tuple[str, Any]] = []
        self._references: List[Dict[str, str]] = []

    def add_file(self, local_path: str, name: Optional[str] = None, is_tmp: Optional[bool] = False, **kwargs: Any) -> None:
        """A file, at ``name`` in the artifact (its own name by default)."""
        from pathlib import Path

        path = Path(local_path)
        if not path.is_file():
            _warn_once(f"wandb-artifact-file:{local_path}", "Kaimei: artifact %r: no file %s; left out.", self.name, local_path)
            return None
        self._files.append(((name or path.name).replace("\\", "/").strip("/"), path))
        return None

    def add_dir(self, local_path: str, name: Optional[str] = None, **kwargs: Any) -> None:
        """Every file under a folder, under ``name`` in the artifact (the top by default)."""
        from ..train.artifacts import walk

        try:
            self._files.extend(walk(local_path, prefix=(name or "").replace("\\", "/")))
        except OSError:
            _warn_once(f"wandb-artifact-dir:{local_path}", "Kaimei: artifact %r: no folder %s; left out.", self.name, local_path)
        return None

    def add_reference(self, uri: Any, name: Optional[str] = None, checksum: bool = True, max_objects: Optional[int] = None) -> None:
        """A URI Kaimei records (it never fetches it), at ``name`` in the artifact (the URI's last part by default)."""
        text = str(uri)
        path = name or text.rstrip("/").rsplit("/", 1)[-1] or "reference"
        self._references.append({"path": path.replace("\\", "/").strip("/"), "ref": text})
        return None

    def add(self, obj: Any, name: str, **kwargs: Any) -> None:
        _say_unsupported("Artifact.add")

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        _say_unsupported(f"Artifact.{name}")
        return _Unsupported(f"Artifact.{name}")

    def __repr__(self) -> str:
        return f"<kaimei.compat.wandb Artifact {self.name} ({self.type})>"


class _UsedArtifact(Artifact):
    """What ``run.use_artifact`` gives: a version Kaimei holds; ``download(root=)`` fetches its files."""

    def __init__(self, kaimei_run: Any, ref: str, version: Optional[Mapping[str, Any]]) -> None:
        found = dict(version or {})
        about = found.get("artifact") or {}
        super().__init__(str(about.get("name") or ref.split(":", 1)[0]), str(about.get("type") or "unspecified"),
                         description=found.get("description"), metadata=found.get("metadata") or {})
        self._run = kaimei_run
        self._ref = ref
        self._found = found or None
        self.version = found.get("label")
        self.aliases = list(found.get("aliases") or [])
        self.digest = found.get("digest")
        self.id = found.get("id")
        if self.version:
            self.name = f"{self.name}:{self.version}"

    @property
    def qualified_name(self) -> str:
        return self.name

    def download(self, root: Optional[str] = None, **kwargs: Any) -> Optional[str]:
        """The folder holding its files: ``root``, or the journal root's ``.artifacts/`` cache. None (said why) when
        they can't be had."""
        from pathlib import Path

        from ..train import artifacts as _artifacts

        if self._run is None:
            return None
        try:
            http = self._run._http_client()
            ref, project = _artifacts.split_ref(self._ref, self._run.project)
            cache_root = Path(self._run.dir).parent
            if self._found is not None and http is not None:
                dest = Path(root) if root else _artifacts.cache_dir(cache_root, self._found)
                _artifacts.download(http, self._found, dest)
                if not root:
                    _artifacts.remember(cache_root, ref, project, self._found, dest)
                return str(dest)
            cached = _artifacts.remembered(cache_root, ref, project)
            if cached is not None:
                return str(_artifacts.copy_tree(cached, Path(root)) if root else cached)
            _warn_once(f"wandb-artifact-download:{self._ref}", "Kaimei: artifact %s can't be downloaded here.", self._ref)
        except Exception as exc:  # noqa: BLE001 - never into training
            _warn_once(f"wandb-artifact-download:{self._ref}", "Kaimei: couldn't download artifact %s: %s", self._ref, exc)
        return None

    def file(self, root: Optional[str] = None) -> Optional[str]:
        """The path of its one file (W&B's ``artifact.file()``)."""
        folder = self.download(root)
        files = [e for e in (self._found or {}).get("manifest") or [] if isinstance(e, dict) and "ref" not in e]
        if folder is None or len(files) != 1:
            return None
        return os.path.join(folder, *str(files[0]["path"]).split("/"))


def _log_artifact(current: "Run", artifact_or_path: Any, name: Optional[str], type: Optional[str], aliases: Any) -> Any:
    if current._kaimei is None:
        return artifact_or_path
    chosen = [aliases] if isinstance(aliases, str) else list(aliases or [])
    if _tee:
        _warn_once("wandb-tee-artifacts", "Kaimei: artifacts are recorded in Kaimei only; tee=True doesn't send them to W&B.")
    if isinstance(artifact_or_path, Artifact):
        artifact = artifact_or_path
        logged = current._kaimei.log_artifact(
            None,
            name=artifact.name.split(":", 1)[0],
            type=artifact.type,
            aliases=chosen,
            metadata=artifact.metadata,
            description=artifact.description,
            files=artifact._files,
            references=artifact._references,
        )
    else:
        from pathlib import Path

        artifact = Artifact(name or Path(str(artifact_or_path)).name, type or "unspecified")
        logged = current._kaimei.log_artifact(str(artifact_or_path), name=name, type=type or "unspecified", aliases=chosen)
    if logged is not None:
        artifact.digest = logged.get("digest")
        artifact.aliases = ["latest", *chosen]
    return artifact


def _use_artifact(current: "Run", artifact_or_name: Any) -> Any:
    if current._kaimei is None:
        return _UsedArtifact(None, str(artifact_or_name), None)
    from ..train import artifacts as _artifacts

    ref = artifact_or_name.name if isinstance(artifact_or_name, Artifact) else str(artifact_or_name)
    try:
        version, _path = _artifacts.use(current._kaimei, ref, download_files=False)
    except Exception as exc:  # noqa: BLE001
        _warn_once(f"wandb-use-artifact:{ref}", "Kaimei: using artifact %s failed: %s", ref, exc)
        version = None
    return _UsedArtifact(current._kaimei, ref, version)


# --- media -------------------------------------------------------------------------------------------------------------


class Image:
    """``wandb.Image(data_or_path, mode=None, caption=None, ...)``: logged as a ``kaimei.Image`` run file. Boxes,
    masks and classes are W&B's own and are left out."""

    def __init__(self, data_or_path: Any, mode: Optional[str] = None, caption: Optional[str] = None, **kwargs: Any) -> None:
        self._args = (data_or_path,)
        self._kwargs = dict(kwargs, mode=mode, caption=caption)
        self.caption = caption

    def _kaimei(self) -> Any:
        from ..train.media import Image as KaimeiImage

        data = self._args[0]
        if type(data).__name__ == "Image" and type(data).__module__ == __name__:
            data = data._args[0]
        return KaimeiImage(data, caption=self.caption)

    def _wandb(self, real: Any) -> Any:
        return real.Image(*self._args, **{k: v for k, v in self._kwargs.items() if v is not None})


class Histogram:
    """``wandb.Histogram(sequence)`` or ``wandb.Histogram(np_histogram=(counts, edges))``: a distribution series
    (9 quantiles and a 64-bin histogram)."""

    def __init__(self, sequence: Any = None, np_histogram: Any = None, num_bins: int = 64) -> None:
        if sequence is None and np_histogram is None:
            raise ValueError("Histogram takes a sequence or np_histogram=(counts, edges).")
        self.sequence = sequence
        self.np_histogram = np_histogram
        self.num_bins = num_bins

    def _distribution(self) -> Tuple[List[float], Any]:
        if self.np_histogram is not None:
            from ..train.importers.tensorboard import buckets_distribution

            counts, edges = self.np_histogram
            counts = [float(c) for c in (counts.tolist() if hasattr(counts, "tolist") else counts)]
            edges = [float(e) for e in (edges.tolist() if hasattr(edges, "tolist") else edges)]
            return buckets_distribution(edges[:-1], edges[1:], counts)
        from ..train._values import distribution

        values = self.sequence
        if hasattr(values, "detach"):
            values = values.detach().to("cpu").double().numpy()
        if not hasattr(values, "ravel"):
            values = [float(v) for v in values]
        return distribution(values)

    def _wandb(self, real: Any) -> Any:
        return real.Histogram(sequence=self.sequence, np_histogram=self.np_histogram, num_bins=self.num_bins)


class Table:
    """``wandb.Table(columns=..., data=...)`` (or ``dataframe=``), with ``add_data`` and ``add_column``: logged as a
    ``kaimei.Table`` run file."""

    def __init__(
        self,
        columns: Optional[Sequence[Any]] = None,
        data: Optional[Sequence[Sequence[Any]]] = None,
        rows: Optional[Sequence[Sequence[Any]]] = None,
        dataframe: Any = None,
        **kwargs: Any,
    ) -> None:
        self._given = dict(kwargs, columns=columns, data=data, rows=rows, dataframe=dataframe)
        if dataframe is not None:
            columns = [str(c) for c in dataframe.columns]
            data = [list(row) for row in dataframe.itertuples(index=False, name=None)]
        rows_given = data if data is not None else rows
        self.data: List[List[Any]] = [list(row) for row in (rows_given or [])]
        if columns is None:
            width = max((len(row) for row in self.data), default=0)
            columns = [f"col{i}" for i in range(width)]
        self.columns: List[str] = [str(c) for c in columns]

    def add_data(self, *row: Any) -> None:
        self.data.append(list(row))

    def add_column(self, name: str, data: Sequence[Any], optional: bool = False) -> None:
        self.columns.append(str(name))
        values = list(data)
        while len(self.data) < len(values):
            self.data.append([None] * (len(self.columns) - 1))
        for row, value in zip(self.data, values):
            row.append(value)

    def get_column(self, name: str, convert_to: Optional[str] = None) -> List[Any]:
        index = self.columns.index(str(name))
        return [row[index] if index < len(row) else None for row in self.data]

    def _kaimei(self) -> Any:
        from ..train.media import Table as KaimeiTable

        def cell(value: Any) -> Any:
            if isinstance(value, (Image, Histogram, Table, _UnsupportedObject)):
                return f"<{type(value).__name__}>"
            return value

        return KaimeiTable(columns=self.columns, data=[[cell(v) for v in row] for row in self.data])

    def _wandb(self, real: Any) -> Any:
        return real.Table(columns=self.columns, data=self.data)


# --- config and summary -------------------------------------------------------------------------------------------


class _ConfigProxy(MutableMapping[str, Any]):
    """``wandb.config``: the current run's config (text under secret-looking keys is masked before it leaves). Before
    ``init`` it holds what is set and hands it to the run ``init`` makes."""

    def _target(self) -> MutableMapping[str, Any]:
        current = run
        if current is not None and current._kaimei is not None:
            return current._kaimei.config
        return _preinit

    def update(self, *args: Any, allow_val_change: Optional[bool] = None, **kwargs: Any) -> None:  # type: ignore[override]
        merged: Dict[str, Any] = {}
        for arg in args:
            merged.update(_as_dict(arg))
        merged.update(kwargs)
        if merged:
            self._target().update(merged)
            _forward_attr("config", "update", merged, allow_val_change=True)

    def setdefaults(self, values: Mapping[str, Any]) -> None:
        missing = {k: v for k, v in _as_dict(values).items() if k not in self}
        if missing:
            self.update(missing)

    def as_dict(self) -> Dict[str, Any]:
        return dict(self._target())

    def persist(self) -> None:
        pass

    def __getitem__(self, key: str) -> Any:
        return self._target()[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self.update({key: value})

    def __delitem__(self, key: str) -> None:
        del self._target()[key]

    def __iter__(self) -> Iterator[str]:
        return iter(list(self._target()))

    def __len__(self) -> int:
        return len(self._target())

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            return self._target()[name]
        except KeyError:
            raise AttributeError(name) from None

    def __setattr__(self, name: str, value: Any) -> None:
        if name.startswith("_"):
            object.__setattr__(self, name, value)
        else:
            self.update({name: value})

    def __repr__(self) -> str:
        return repr(dict(self._target()))


class _SummaryProxy(MutableMapping[str, Any]):
    """``wandb.summary``: values set here go to the run's summary; reading also sees each series' last logged
    value, as W&B's summary does."""

    def _parts(self) -> Tuple[Dict[str, Any], Optional[MutableMapping[str, Any]]]:
        current = run
        if current is None or current._kaimei is None:
            return {}, None
        return current._last, current._kaimei.summary

    def update(self, *args: Any, **kwargs: Any) -> None:  # type: ignore[override]
        merged: Dict[str, Any] = {}
        for arg in args:
            merged.update(_as_dict(arg))
        merged.update(kwargs)
        _, summary = self._parts()
        if summary is not None and merged:
            summary.update(merged)
            _forward_attr("summary", "update", merged)

    def __getitem__(self, key: str) -> Any:
        last, summary = self._parts()
        if summary is not None and key in summary:
            return summary[key]
        return last[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self.update({key: value})

    def __delitem__(self, key: str) -> None:
        last, summary = self._parts()
        if summary is not None and key in summary:
            del summary[key]
        last.pop(key, None)

    def __iter__(self) -> Iterator[str]:
        last, summary = self._parts()
        return iter(list(dict.fromkeys([*last, *(summary or {})])))

    def __len__(self) -> int:
        return len(list(iter(self)))

    def __repr__(self) -> str:
        return repr({key: self[key] for key in self})


config: Any = _ConfigProxy()
summary: Any = _SummaryProxy()


def _as_dict(value: Any) -> Dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, Mapping):
        return dict(value)
    if hasattr(value, "__dict__") and not isinstance(value, type):
        return {k: v for k, v in vars(value).items() if not k.startswith("_")}
    raise TypeError(f"config is a mapping or an object with fields, not {type(value).__name__}")


# --- the run ----------------------------------------------------------------------------------------------------------


class _Metric:
    """What ``define_metric`` returns."""

    def __init__(self, name: str, step_metric: Optional[str], goal: Optional[str], summary: Optional[str]) -> None:
        self.name = name
        self.step_metric = step_metric
        self.goal = goal
        self.summary = summary


class Run:
    """``wandb.run``: one Kaimei run behind W&B's run API. Unknown attributes warn once and do nothing."""

    def __init__(self, kaimei_run: Any, *, wandb_id: Optional[str], project: Optional[str], entity: Optional[str], real_run: Any = None) -> None:
        self._kaimei = kaimei_run
        self._real_run = real_run
        self._id = wandb_id or (kaimei_run.id[len("run_") :] if kaimei_run is not None else "disabled")
        self._project = project
        self._entity = entity
        self._step_metrics: List[Tuple[str, str, bool]] = []
        self._step_values: Dict[str, float] = {}
        self._last: Dict[str, Any] = {}
        self._finished = False
        self.settings = Settings()

    # W&B's attributes
    @property
    def id(self) -> str:
        return self._id

    @property
    def name(self) -> Optional[str]:
        return self._kaimei.name if self._kaimei is not None else None

    @name.setter
    def name(self, value: str) -> None:
        if self._kaimei is not None:
            self._kaimei.name = value

    @property
    def project(self) -> Optional[str]:
        return self._project

    @property
    def entity(self) -> Optional[str]:
        return self._entity

    @property
    def path(self) -> str:
        return "/".join(part for part in (self._entity, self._project, self._id) if part)

    @property
    def url(self) -> Optional[str]:
        return self._kaimei.url if self._kaimei is not None else None

    def get_url(self) -> Optional[str]:
        return self.url

    @property
    def dir(self) -> Optional[str]:
        return str(self._kaimei.dir) if self._kaimei is not None else None

    @property
    def config(self) -> Any:
        return config

    @property
    def summary(self) -> Any:
        return summary

    @property
    def step(self) -> int:
        return int(self._kaimei.step) if self._kaimei is not None else 0

    @property
    def tags(self) -> Tuple[str, ...]:
        return tuple(self._kaimei.tags) if self._kaimei is not None else ()

    @tags.setter
    def tags(self, value: Sequence[str]) -> None:
        if self._kaimei is not None:
            self._kaimei.tags = list(value)

    @property
    def notes(self) -> Optional[str]:
        return self._kaimei.notes if self._kaimei is not None else None

    @notes.setter
    def notes(self, value: Optional[str]) -> None:
        if self._kaimei is not None:
            self._kaimei.notes = value

    @property
    def group(self) -> Optional[str]:
        return self._kaimei.group if self._kaimei is not None else None

    @property
    def job_type(self) -> Optional[str]:
        return self._kaimei.job_type if self._kaimei is not None else None

    @property
    def offline(self) -> bool:
        return self._kaimei is not None and self._kaimei.sync == "offline"

    @property
    def disabled(self) -> bool:
        return self._kaimei is None

    @property
    def resumed(self) -> bool:
        return bool(self._kaimei is not None and self._kaimei._resumed)

    @property
    def sweep_id(self) -> Optional[str]:
        return self._kaimei.sweep_id if self._kaimei is not None else None

    @property
    def start_time(self) -> float:
        return 0.0

    # W&B's calls
    def log(self, data: Mapping[str, Any], step: Optional[int] = None, commit: Optional[bool] = None, sync: Optional[bool] = None) -> None:
        _log_into(self, data, step, commit)

    def finish(self, exit_code: Optional[int] = None, quiet: Optional[bool] = None) -> None:
        _finish_run(self, exit_code)

    def define_metric(self, name: str, step_metric: Any = None, step_sync: Optional[bool] = None, hidden: Optional[bool] = None,
                      summary: Optional[str] = None, goal: Optional[str] = None, overwrite: Optional[bool] = None) -> _Metric:
        return _define(self, name, step_metric, step_sync, summary, goal, hidden=hidden, overwrite=overwrite)

    def watch(self, models: Any, criterion: Any = None, log: Optional[str] = "gradients", log_freq: int = 1000, idx: Any = None, log_graph: bool = False) -> None:
        _watch(self, models, criterion=criterion, log=log, log_freq=log_freq, idx=idx, log_graph=log_graph)

    def unwatch(self, models: Any = None) -> None:
        _forward("unwatch", models)

    def alert(self, title: str, text: str, level: Any = None, wait_duration: Any = None) -> None:
        _alert(self, title, text, level, wait_duration)

    def log_artifact(self, artifact_or_path: Any, name: Optional[str] = None, type: Optional[str] = None,
                     aliases: Any = None, tags: Any = None) -> Any:
        """``run.log_artifact``: an ``Artifact`` (or a file or folder, with ``name`` and ``type``) as a new Kaimei
        artifact version, with ``aliases``."""
        return _log_artifact(self, artifact_or_path, name, type, aliases)

    def use_artifact(self, artifact_or_name: Any, type: Optional[str] = None, aliases: Any = None,
                     use_as: Optional[str] = None) -> Any:
        """``run.use_artifact("name:alias")``: records the use; ``.download(root=)`` fetches the files."""
        return _use_artifact(self, artifact_or_name)

    def mark_preempting(self) -> None:
        if self._kaimei is not None:
            self._kaimei.event("note", text="marked as preempting")

    def _label(self, *args: Any, **kwargs: Any) -> None:
        """W&B's private run label (the Hugging Face trainer calls it); nothing to do."""

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        return _unsupported(f"run.{name}")

    def __enter__(self) -> "Run":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._kaimei is not None and exc_type is not None and not self._finished:
            from ..train.run import exit_info

            status = "stopped" if issubclass(exc_type, KeyboardInterrupt) else "failed"
            self._finished = True
            self._kaimei.finish(status, _exit=exit_info(exc_type, exc, tb))
            _forward("finish", exit_code=1)
            _clear(self)
            return
        self.finish(exit_code=1 if exc_type is not None else None)

    def __repr__(self) -> str:
        return f"<kaimei.compat.wandb Run {self._id}{' (disabled)' if self._kaimei is None else ''}>"


def _clear(current: Run) -> None:
    global run
    with _lock:
        if run is current:
            run = None


# --- module-level calls --------------------------------------------------------------------------------------------------


def configure(tee: Optional[bool] = None, **run_options: Any) -> None:
    """Options for the Kaimei runs ``init`` makes (``client=``, ``dir=``, ``sync=``, ``project=``, ``api_key=``,
    ``base_url=``, ``detail=``, ...), and ``tee``."""
    global _tee
    _options.update(run_options)
    if tee is not None:
        _tee = bool(tee)


def init(
    project: Optional[str] = None,
    entity: Optional[str] = None,
    config: Any = None,
    name: Optional[str] = None,
    notes: Optional[str] = None,
    tags: Optional[Sequence[str]] = None,
    group: Optional[str] = None,
    job_type: Optional[str] = None,
    mode: Optional[str] = None,
    dir: Any = None,
    id: Optional[str] = None,
    resume: Any = None,
    reinit: Any = None,
    config_exclude_keys: Optional[Sequence[str]] = None,
    config_include_keys: Optional[Sequence[str]] = None,
    sync_tensorboard: Optional[bool] = None,
    tensorboard: Optional[bool] = None,
    tee: Optional[bool] = None,
    **ignored: Any,
) -> Run:
    """Start a Kaimei run the way ``wandb.init`` starts a W&B run, and make it ``wandb.run``. Never raises: a run
    Kaimei can't start says why and comes back disabled, so the script goes on."""
    global run, _tee
    if tee is not None:
        _tee = bool(tee)
    previous = run
    if previous is not None and not previous._finished:
        if reinit in (False, "return_previous"):
            return previous
        previous.finish()
    real_run = None
    if _tee:
        real_run = _forward(
            "init",
            **{k: v for k, v in dict(
                project=project, entity=entity, config=_as_dict_quiet(config), name=name, notes=notes, tags=tags, group=group,
                job_type=job_type, mode=mode, dir=dir, id=id, resume=resume, reinit=reinit,
                config_exclude_keys=config_exclude_keys, config_include_keys=config_include_keys,
                sync_tensorboard=sync_tensorboard, **ignored,
            ).items() if v is not None},
        )
    mode = mode or os.environ.get("WANDB_MODE") or None
    disabled = mode == "disabled" or os.environ.get("WANDB_DISABLED", "").strip().lower() in ("1", "true", "yes")
    project = project or _options.get("project") or os.environ.get("WANDB_PROJECT") or None
    made: Run
    if disabled:
        made = Run(None, wandb_id=id, project=project, entity=entity, real_run=real_run)
    else:
        made = Run(
            _start(project, config, name, notes, tags, group, job_type, mode, dir, id, resume, config_exclude_keys, config_include_keys),
            wandb_id=id,
            project=project,
            entity=entity or os.environ.get("WANDB_ENTITY"),
            real_run=real_run,
        )
    if made._kaimei is not None and (sync_tensorboard or tensorboard):
        try:
            from ..train.adapters import autolog

            autolog("tensorboard")
        except Exception:  # noqa: BLE001
            _log.debug("Kaimei: mirroring TensorBoard for wandb.init failed.", exc_info=True)
    with _lock:
        run = made
    return made


def _as_dict_quiet(value: Any) -> Any:
    try:
        return _as_dict(value) if value is not None and not isinstance(value, str) else value
    except TypeError:
        return value


def _kaimei_id(wandb_id: str) -> str:
    text = str(wandb_id).lower()
    if _RUN_ID.match(text):
        return "run_" + text
    return "run_" + hashlib.sha256(f"wandb:{wandb_id}".encode("utf-8")).hexdigest()[:20]


def _start(
    project: Optional[str],
    config_given: Any,
    name: Optional[str],
    notes: Optional[str],
    tags: Optional[Sequence[str]],
    group: Optional[str],
    job_type: Optional[str],
    mode: Optional[str],
    directory: Any,
    wandb_id: Optional[str],
    resume: Any,
    exclude: Optional[Sequence[str]],
    include: Optional[Sequence[str]],
) -> Any:
    try:
        values = dict(_preinit)
        if isinstance(config_given, str):
            values.update(_yaml_config(config_given))
        elif config_given is not None:
            values.update(_as_dict(config_given))
        if include:
            values = {k: v for k, v in values.items() if k in set(include)}
        if exclude:
            values = {k: v for k, v in values.items() if k not in set(exclude)}
        options: Dict[str, Any] = dict(_options)
        options.pop("project", None)
        options.setdefault("source", "wandb")
        if mode in ("offline", "dryrun"):
            options["sync"] = "offline"
        if directory is not None and "dir" not in _options:
            options["dir"] = os.path.join(os.fspath(directory), "kaimei-runs")
        if wandb_id:
            options["id"] = _kaimei_id(wandb_id)
            options["resume"] = resume in (True, "allow", "must", "auto")
        elif resume in (True, "allow", "must", "auto") and os.environ.get("WANDB_RUN_ID"):
            options["id"] = _kaimei_id(os.environ["WANDB_RUN_ID"])
            options["resume"] = True
        from ..train.run import init as kaimei_init

        made = kaimei_init(
            project,
            name=name,
            config=values,
            notes=notes,
            tags=list(tags) if tags else None,
            group=group or os.environ.get("WANDB_RUN_GROUP") or None,
            job_type=job_type or os.environ.get("WANDB_JOB_TYPE") or None,
            **options,
        )
        _preinit.clear()
        return made
    except Exception as exc:  # noqa: BLE001 - a script must go on even when Kaimei can't record it
        _log.warning("Kaimei: couldn't start a run for wandb.init (%s); this run records nothing.", exc)
        return None


def _yaml_config(path: str) -> Dict[str, Any]:
    try:
        import yaml  # type: ignore[import-untyped]

        with open(path, encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle) or {}
        # W&B's config files hold {"key": {"value": ...}}.
        return {k: (v.get("value") if isinstance(v, dict) and "value" in v else v) for k, v in dict(loaded).items()}
    except Exception as exc:  # noqa: BLE001
        _warn_once(f"wandb-config-file:{path}", "Kaimei: couldn't read the config file %s (%s).", path, exc)
        return {}


def _current(call: str) -> Optional[Run]:
    current = run
    if current is None:
        _warn_once(f"wandb-no-run:{call}", "Kaimei: wandb.%s was called before wandb.init(); it does nothing.", call)
    return current


def log(data: Mapping[str, Any], step: Optional[int] = None, commit: Optional[bool] = None, sync: Optional[bool] = None) -> None:
    """``wandb.log``: values at a step. Without ``step`` each call that commits takes the next step; ``commit=False``
    adds to the current one; a metric given a ``step_metric`` by ``define_metric`` is logged at that metric's value."""
    current = _current("log")
    if current is not None:
        _log_into(current, data, step, commit)


def _matches(pattern: str, key: str) -> bool:
    return pattern == key or ("*" in pattern and fnmatch.fnmatchcase(key, pattern))


def _axis(step_key: str) -> Optional[str]:
    """What a W&B step metric is on Kaimei: a step counter (``train/global_step``, ``iteration``) becomes the run's
    step; an epoch, sample or token count becomes the ``axis/`` series the dashboard can chart against; anything
    else is an ordinary series, and the points stay at the run's own step."""
    low = step_key.lower().rsplit("/", 1)[-1]
    if "epoch" in low:
        return "epoch"
    if "sample" in low or "example" in low:
        return "samples"
    if "token" in low:
        return "tokens"
    if "step" in low or low.startswith("iter"):
        return "step"
    return None


def _step_for(current: Run, keys: Sequence[str], data: Mapping[str, Any]) -> Dict[Optional[int], List[str]]:
    """Keys grouped by the step a ``define_metric(step_metric=...)`` gives them (None: the run's own step)."""
    groups: Dict[Optional[int], List[str]] = {}
    step_keys = {step_key for _p, step_key, _s in current._step_metrics if _axis(step_key) == "step"}
    for key in keys:
        chosen: Optional[int] = None
        if key in step_keys:
            # A step metric itself is logged at its own value.
            number = _number(data.get(key))
            chosen = int(number) if number is not None else None
        else:
            for pattern, step_key, sync in current._step_metrics:
                if not _matches(pattern, key) or key == step_key:
                    continue
                if _axis(step_key) != "step":
                    break  # charted against it in the dashboard; logged at the run's own step
                value = data[step_key] if step_key in data else (current._step_values.get(step_key) if sync else None)
                number = _number(value)
                if number is not None:
                    chosen = int(number)
                break
        groups.setdefault(chosen, []).append(key)
    return groups


def _number(value: Any) -> Optional[float]:
    try:
        if hasattr(value, "item"):
            value = value.item()
        if isinstance(value, bool):
            return float(value)
        return float(value)
    except (TypeError, ValueError):
        return None


def _flat(data: Mapping[str, Any], prefix: str = "") -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in data.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping):
            out.update(_flat(value, name + "/"))
        elif isinstance(value, (list, tuple)) and value and all(isinstance(v, (Image, Table, Histogram)) for v in value):
            for index, item in enumerate(value):
                out[f"{name}/{index}"] = item
        else:
            out[name] = value
    return out


def _log_into(current: Run, data: Mapping[str, Any], step: Optional[int], commit: Optional[bool]) -> None:
    try:
        flat = _flat(dict(data))
        if current._real_run is not None or _tee:
            _forward("log", _for_wandb(flat), step=step, commit=commit)
        kaimei_run = current._kaimei
        if kaimei_run is None:
            return
        for key, value in flat.items():
            number = _number(value) if not isinstance(value, (Image, Table, Histogram, str)) else None
            if number is not None:
                current._last[key] = number
                if any(step_key == key for _p, step_key, _s in current._step_metrics):
                    current._step_values[key] = number
        groups = _step_for(current, list(flat), flat) if current._step_metrics and step is None else {None: list(flat)}
        axes = {k: a for _p, k, _s in current._step_metrics for a in [_axis(k)] if a in ("epoch", "samples", "tokens")}
        for chosen, keys in sorted(groups.items(), key=lambda kv: (kv[0] is not None, kv[0] or 0)):
            values: Dict[str, Any] = {}
            at = step if chosen is None else chosen
            for key in keys:
                value = flat[key]
                if isinstance(value, Histogram):
                    try:
                        quantiles, hist = value._distribution()
                        where = kaimei_run.step if at is None else int(at)
                        kaimei_run._append(("q", key, where, _now_ms(), (quantiles, hist)))
                    except Exception as exc:  # noqa: BLE001
                        _warn_once(f"wandb-histogram:{key}", "Kaimei: couldn't record histogram %s: %s", key, exc)
                elif isinstance(value, (Image, Table)):
                    values[key] = value._kaimei()
                elif isinstance(value, (_UnsupportedObject, _Unsupported)) or type(value).__module__.split(".", 1)[0] == "wandb":
                    _say_unsupported(f"log of {type(value).__name__}")
                elif key == "epoch" or key.endswith("/epoch") or key in axes:
                    values[key] = value
                    number = _number(value)
                    if number is not None:
                        values[f"axis/{axes.get(key, 'epoch')}"] = number
                else:
                    values[key] = value
            if chosen is None:
                kaimei_run.log(values, step=step, commit=True if commit is None else bool(commit))
            else:
                # A metric with a step metric is logged at that metric's value, and moves the run's step no further.
                kaimei_run._log(values, chosen, None, False, user=True, move=True)
    except Exception:  # noqa: BLE001
        _warn_once("wandb-log-failed", "Kaimei: a wandb.log call failed and was skipped.", exc_info=True)


def _for_wandb(flat: Mapping[str, Any]) -> Dict[str, Any]:
    real = _load_real()
    if real is None:
        return dict(flat)
    out: Dict[str, Any] = {}
    for key, value in flat.items():
        try:
            out[key] = value._wandb(real) if isinstance(value, (Image, Table, Histogram)) else value
        except Exception:  # noqa: BLE001
            continue
    return out


def finish(exit_code: Optional[int] = None, quiet: Optional[bool] = None) -> None:
    """``wandb.finish``: finish the current run (``failed`` with a non-zero ``exit_code``)."""
    current = run
    if current is not None:
        _finish_run(current, exit_code)


def _finish_run(current: Run, exit_code: Optional[int]) -> None:
    if current._finished:
        return
    current._finished = True
    try:
        if current._kaimei is not None:
            status = "failed" if exit_code else None
            current._kaimei.finish(status, exit_code=exit_code)
    except Exception:  # noqa: BLE001
        _log.debug("Kaimei: finishing a wandb run failed.", exc_info=True)
    if current._real_run is not None or _tee:
        _forward("finish", exit_code=exit_code)
    _clear(current)


def define_metric(name: str, step_metric: Any = None, step_sync: Optional[bool] = None, hidden: Optional[bool] = None,
                  summary: Optional[str] = None, goal: Optional[str] = None, overwrite: Optional[bool] = None) -> Any:
    """``wandb.define_metric``: ``goal="minimize"``/``"maximize"`` (or ``summary="min"``/``"max"``) sets the series'
    goal; ``step_metric`` makes matching metrics log at that metric's value (``"*"`` and globs work)."""
    current = _current("define_metric")
    if current is None:
        return _Metric(name, None, goal, summary)
    return _define(current, name, step_metric, step_sync, summary, goal, hidden=hidden, overwrite=overwrite)


def _define(current: Run, name: str, step_metric: Any, step_sync: Optional[bool], summary_kind: Optional[str],
            goal: Optional[str], **rest: Any) -> _Metric:
    key = getattr(step_metric, "name", step_metric)
    if current._real_run is not None or _tee:
        _forward("define_metric", name, step_metric=key, step_sync=step_sync, summary=summary_kind, goal=goal,
                 **{k: v for k, v in rest.items() if v is not None})
    if key:
        current._step_metrics.insert(0, (str(name), str(key), bool(step_sync) if step_sync is not None else True))
    wanted = {"minimize": "min", "maximize": "max", "min": "min", "max": "max"}.get(str(goal or summary_kind or "").lower().split(",")[0])
    if wanted and "*" not in name and current._kaimei is not None:
        try:
            current._kaimei.define(str(name), goal=wanted)
        except Exception:  # noqa: BLE001
            pass
    return _Metric(name, key, goal, summary_kind)


def watch(models: Any, criterion: Any = None, log: Optional[str] = "gradients", log_freq: int = 1000, idx: Any = None, log_graph: bool = False) -> None:
    """``wandb.watch``: the models' module trees (and, when the run captures internals, their gradients)."""
    current = _current("watch")
    if current is not None:
        _watch(current, models, criterion=criterion, log=log, log_freq=log_freq, idx=idx, log_graph=log_graph)


def _watch(current: Run, models: Any, **options: Any) -> None:
    if current._real_run is not None or _tee:
        _forward("watch", models, **options)
    if current._kaimei is None:
        return
    for model in models if isinstance(models, (list, tuple)) else [models]:
        current._kaimei.watch(model)


def unwatch(models: Any = None) -> None:
    _forward("unwatch", models)


_LEVELS = {"INFO": "info", "WARN": "medium", "WARNING": "medium", "ERROR": "high"}


def alert(title: str, text: str, level: Any = None, wait_duration: Any = None) -> None:
    """``wandb.alert``: a finding of the run's own (``INFO`` → info, ``WARN`` → medium, ``ERROR`` → high), sent on by
    the workspace's alert rules."""
    current = _current("alert")
    if current is not None:
        _alert(current, title, text, level, wait_duration)


def _alert(current: Run, title: str, text: str, level: Any, wait_duration: Any) -> None:
    if current._real_run is not None or _tee:
        real = _load_real()
        real_level = getattr(getattr(real, "AlertLevel", None), str(getattr(level, "value", level) or "INFO"), None) if real else None
        _forward("alert", title, text, level=real_level, wait_duration=wait_duration)
    if current._kaimei is not None:
        name = str(getattr(level, "value", level) or "INFO").upper()
        current._kaimei.alert(str(title), str(text), severity=_LEVELS.get(name, "medium"))


def login(*args: Any, **kwargs: Any) -> bool:
    """Accepted; Kaimei reads ``KAIMEI_API_KEY`` or the key ``kaimei login`` stored."""
    if _tee:
        _forward("login", *args, **kwargs)
    return True


def termwarn(message: str, repeat: bool = True, **kwargs: Any) -> None:
    _log.warning("%s", message)


def termlog(message: str = "", repeat: bool = True, **kwargs: Any) -> None:
    _log.info("%s", message)


def termerror(message: str, repeat: bool = True, **kwargs: Any) -> None:
    _log.error("%s", message)


def setup(*args: Any, **kwargs: Any) -> None:
    pass


def teardown(*args: Any, **kwargs: Any) -> None:
    pass


def log_artifact(artifact_or_path: Any, name: Optional[str] = None, type: Optional[str] = None, aliases: Any = None,
                 tags: Any = None) -> Any:
    """``wandb.log_artifact``: ``run.log_artifact`` on the current run."""
    current = _current("log_artifact")
    return _log_artifact(current, artifact_or_path, name, type, aliases) if current is not None else artifact_or_path


def use_artifact(artifact_or_name: Any, type: Optional[str] = None, aliases: Any = None, use_as: Optional[str] = None) -> Any:
    """``wandb.use_artifact``: ``run.use_artifact`` on the current run."""
    current = _current("use_artifact")
    return _use_artifact(current, artifact_or_name) if current is not None else _UsedArtifact(None, str(artifact_or_name), None)


def Api(*args: Any, **kwargs: Any) -> Any:  # noqa: N802 - W&B's name
    """W&B's public API, from the real ``wandb`` when it is installed (it reads W&B, not Kaimei)."""
    real = _load_real()
    if real is None:
        return _unsupported("Api")(*args, **kwargs)
    return real.Api(*args, **kwargs)


# --- sweeps --------------------------------------------------------------------------------------------------------------


def _client_options() -> Dict[str, Any]:
    return {key: _options[key] for key in ("client", "api_key", "base_url") if _options.get(key) is not None}


def sweep(sweep: Any, entity: Optional[str] = None, project: Optional[str] = None, prior_runs: Any = None) -> Optional[str]:
    """``wandb.sweep``: a Kaimei sweep from the same configuration (a dict, or a function that returns one), and
    its id. A configuration Kaimei refuses raises, as W&B's does; Kaimei out of reach says so once and gives None."""
    from ..train.sweeps import sweep as kaimei_sweep

    config = sweep() if callable(sweep) else sweep
    project = project or _options.get("project") or os.environ.get("WANDB_PROJECT") or None
    return kaimei_sweep(_as_dict(config), project=project, **_client_options())


def agent(
    sweep_id: Optional[str],
    function: Optional[Callable[[], Any]] = None,
    entity: Optional[str] = None,
    project: Optional[str] = None,
    count: Optional[int] = None,
) -> None:
    """``wandb.agent``: run ``function`` for each trial of the sweep, at most ``count`` times. Inside it
    ``wandb.init()`` starts the trial's run and ``wandb.config`` holds the trial's values; the run is finished when
    ``function`` returns. Without ``function`` (W&B's agent then runs the sweep's ``program``) it does nothing."""
    if function is None:
        _say_unsupported("agent without a function")
        return
    from ..train.sweeps import sweep_agent as kaimei_agent

    def trial() -> None:
        try:
            function()
        except BaseException:
            current = run
            if current is not None and not current._finished:
                _finish_run(current, 1)
            raise
        current = run
        if current is not None and not current._finished:
            _finish_run(current, None)

    project = project or _options.get("project") or os.environ.get("WANDB_PROJECT") or None
    kaimei_agent(sweep_id, trial, count=count, project=project, **_client_options())


def __getattr__(name: str) -> Any:
    if name.startswith("_"):
        raise AttributeError(name)
    return _unsupported(name)


# --- tee: the real wandb as well ---------------------------------------------------------------------------------------


def _load_real() -> Optional[types.ModuleType]:
    """The real ``wandb`` package (imported past this module when ``install`` put it in its place), or None."""
    global _real
    if _real is not None:
        return _real
    with _lock:
        current = sys.modules.get("wandb")
        if current is not None and current is not _SELF:
            _real = current
            return _real
        replaced = (_saved or {}).get("wandb")
        if replaced is not None:
            # The real wandb was imported before install() put this module in its place.
            _real = replaced
            return _real
        held = {k: v for k, v in sys.modules.items() if k == "wandb" or k.startswith("wandb.")}
        for key in held:
            del sys.modules[key]
        finder = _finder
        if finder is not None and finder in sys.meta_path:
            sys.meta_path.remove(finder)
        try:
            _real = importlib.import_module("wandb")
        except Exception:  # noqa: BLE001 - not installed, or broken
            _real = None
        finally:
            for key, module in held.items():
                if key == "wandb" or key not in sys.modules:
                    sys.modules[key] = module
            if finder is not None and finder not in sys.meta_path:
                sys.meta_path.insert(0, finder)
        if _real is None:
            _warn_once("wandb-tee-missing", "Kaimei: tee=True, but the wandb package isn't installed; only Kaimei records.")
        return _real


@contextlib.contextmanager
def _as_real(real: types.ModuleType) -> Iterator[None]:
    """While a call runs in the real wandb, ``import wandb`` inside it finds the real one."""
    with _lock:
        installed = sys.modules.get("wandb") is _SELF
        if installed:
            sys.modules["wandb"] = real
        try:
            yield
        finally:
            if installed:
                sys.modules["wandb"] = _SELF


def _forward(_call: str, *args: Any, **kwargs: Any) -> Any:
    if not _tee:
        return None
    real = _load_real()
    if real is None:
        return None
    try:
        with _as_real(real):
            return getattr(real, _call)(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001 - W&B failing must not stop training (or Kaimei)
        _warn_once(f"wandb-tee:{_call}", "Kaimei: W&B (tee) failed in wandb.%s (%s); Kaimei keeps recording.", _call, exc)
        return None


def _forward_attr(_owner: str, _call: str, *args: Any, **kwargs: Any) -> None:
    if not _tee or run is None:
        return
    real = _load_real()
    if real is None:
        return
    try:
        with _as_real(real):
            getattr(getattr(real, _owner), _call)(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001
        _warn_once(f"wandb-tee:{_owner}.{_call}", "Kaimei: W&B (tee) failed in wandb.%s.%s (%s).", _owner, _call, exc)


# --- install: `import wandb` finds this module ----------------------------------------------------------------------


class _StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Serves ``wandb.<anything>`` while this module stands in for ``wandb`` (``from wandb.sdk.lib.config_util import
    ConfigError`` and the like): modules whose names Kaimei knows hold them, the rest warn once and do nothing."""

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        if not fullname.startswith("wandb.") or sys.modules.get("wandb") is not _SELF:
            return None
        parent = sys.modules.get(fullname.rpartition(".")[0])
        if parent is not None and parent is not _SELF and getattr(getattr(parent, "__spec__", None), "loader", None) is not self:
            # A submodule of the real wandb (imported before install(), and held by code that keeps calling it, as
            # wandb.init imports wandb.sdk.lib.service_connection on first use): it imports as it always did.
            return None
        return importlib.machinery.ModuleSpec(fullname, self, is_package=True)

    def create_module(self, spec: Any) -> Any:
        return None

    def exec_module(self, module: types.ModuleType) -> None:
        setattr(module, "__path__", [])
        known = {
            "ConfigError": _ConfigError,
            "Error": Error,
            "UsageError": UsageError,
            "CommError": CommError,
            "Run": Run,
            "RunDisabled": _RunDisabled,
            "Settings": Settings,
            "Image": Image,
            "Histogram": Histogram,
            "Table": Table,
            "AlertLevel": AlertLevel,
            "Artifact": Artifact,
        }
        prefix = module.__name__

        def stub_getattr(name: str) -> Any:
            if name.startswith("__"):
                raise AttributeError(name)
            if name in known:
                return known[name]
            return _unsupported(f"{prefix[len('wandb.'):]}.{name}")

        setattr(module, "__getattr__", stub_getattr)  # PEP 562: the module's own attribute fallback


def install(tee: Optional[bool] = None, **run_options: Any) -> types.ModuleType:
    """Make ``import wandb`` (and ``importlib.util.find_spec("wandb")``) find this module, so libraries that use W&B
    themselves write to Kaimei. Call it before such a library imports ``wandb`` (before the trainer is made); a
    module that imported the real ``wandb`` earlier keeps it. ``tee=True`` imports the real ``wandb`` first and
    sends every call to it as well. Returns this module."""
    global _saved, _finder
    configure(tee=tee, **run_options)
    with _lock:
        if sys.modules.get("wandb") is _SELF:
            return _SELF
        earlier = sys.modules.get("wandb")
        if _tee:
            _load_real()
        if earlier is not None:
            _warn_once(
                "wandb-installed-late",
                "Kaimei: wandb was imported before kaimei.compat.wandb.install(); modules that hold it already keep "
                "writing to W&B.",
            )
        _saved = {"wandb": earlier if earlier is not None else _real}
        setattr(_SELF, "__path__", [])  # a package, so `import wandb.sdk...` reaches the stub finder
        sys.modules["wandb"] = _SELF
        if _finder is None:
            _finder = _StubFinder()
        if _finder not in sys.meta_path:
            sys.meta_path.insert(0, _finder)
    return _SELF


def uninstall() -> None:
    """Undo :func:`install`: ``import wandb`` finds what it found before."""
    global _saved
    with _lock:
        if sys.modules.get("wandb") is _SELF:
            earlier = (_saved or {}).get("wandb")
            for key in [k for k, v in sys.modules.items() if k.startswith("wandb.") and getattr(v, "__loader__", None) is _finder]:
                del sys.modules[key]
            # The import system set the stub submodules on this module as it imported them (wandb.sdk, ...).
            for name, value in list(vars(_SELF).items()):
                if isinstance(value, types.ModuleType) and getattr(value, "__loader__", None) is _finder:
                    delattr(_SELF, name)
            if earlier is not None:
                sys.modules["wandb"] = earlier
            else:
                del sys.modules["wandb"]
        if _finder is not None and _finder in sys.meta_path:
            sys.meta_path.remove(_finder)
        if hasattr(_SELF, "__path__"):
            del _SELF.__path__
        _saved = None


def installed() -> bool:
    return sys.modules.get("wandb") is _SELF


def _reset() -> None:
    """For tests: forget every run, option and tee setting."""
    global run, _tee, _real
    uninstall()
    with _lock:
        run = None
        _options.clear()
        _preinit.clear()
        _tee = False
        _real = None


__all__ = [
    "AlertLevel",
    "Api",
    "Artifact",
    "Error",
    "Histogram",
    "Image",
    "Run",
    "Settings",
    "Table",
    "agent",
    "alert",
    "config",
    "configure",
    "define_metric",
    "finish",
    "init",
    "install",
    "installed",
    "log",
    "log_artifact",
    "login",
    "run",
    "summary",
    "sweep",
    "uninstall",
    "unwatch",
    "use_artifact",
    "watch",
]

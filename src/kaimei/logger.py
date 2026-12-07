"""Log predictions from a serving process without slowing it down or stopping it.

``client.predictions.create`` sends one request per prediction and waits for it: a service logging each decision
that way waits on Kaimei for every one, and fails its own request when Kaimei is slow or down. A
:class:`BackgroundLogger` puts each prediction in a bounded queue and returns at once; a thread of its own sends them
in batches. Each prediction gets its id when it is logged, and each batch is sent with ``on_conflict="skip"`` and an
Idempotency-Key, so a batch sent again after a timeout logs each prediction once.

It never raises from :meth:`~BackgroundLogger.log`. When the queue is full (Kaimei far behind, or unreachable for a
long time) predictions are dropped and counted in :attr:`~BackgroundLogger.stats`, and a batch Kaimei refuses is
counted as failed and reported through the ``kaimei`` logger. Serving goes on either way.

::

    from kaimei import Kaimei

    client = Kaimei()
    log = client.logger("credit-risk-v3")

    def handle(request):
        decision = model.predict(request.features)
        log.log(request.features, decision)        # returns at once
        return decision

    # At shutdown (also done for you when the process exits):
    log.close()
"""

from __future__ import annotations

import atexit
import logging
import queue
import random
import threading
import time
import uuid
import weakref
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional

from ._http import new_idempotency_key
from .errors import APIConnectionError, KaimeiError, RateLimitError

if TYPE_CHECKING:
    from .client import Kaimei

log = logging.getLogger("kaimei")

#: The most predictions the API takes in one batch.
MAX_BATCH = 1000
#: Tries per batch before it is counted as failed.
MAX_ATTEMPTS = 6
#: The longest one wait between tries, in seconds.
MAX_PAUSE = 30.0
#: Items left out of a batch, one at a time, for being refused (a value that doesn't fit the model) before the
#: whole batch is counted as failed instead: past this the problem is the model or the key, not one row.
MAX_ITEMS_LEFT_OUT = 10


class BackgroundLogger:
    """Sends ``model``'s predictions to Kaimei in batches, from a daemon thread. Made by :meth:`Kaimei.logger`.

    ``batch_size`` (at most 1,000) predictions go in one request, and a batch is sent at the latest
    ``flush_interval`` seconds after its first prediction. ``max_queue`` predictions wait at most; past that new ones
    are dropped. ``sample_rate`` below 1 logs that share of predictions, chosen at random, for a service whose
    volume is more than it needs watched.
    """

    def __init__(
        self,
        client: "Kaimei",
        model: str,
        *,
        batch_size: int = 500,
        flush_interval: float = 2.0,
        max_queue: int = 10_000,
        sample_rate: float = 1.0,
    ) -> None:
        if not 0.0 <= float(sample_rate) <= 1.0:
            raise ValueError("sample_rate is a share of predictions, from 0 to 1.")
        self._client = client
        self.model = model
        self.batch_size = max(1, min(int(batch_size), MAX_BATCH))
        self.flush_interval = max(0.05, float(flush_interval))
        self.sample_rate = float(sample_rate)
        self._queue: "queue.Queue[Dict[str, Any]]" = queue.Queue(maxsize=max(1, int(max_queue)))
        self._lock = threading.Lock()
        self._settled = threading.Condition(self._lock)
        self._pending = 0
        self._counts = {
            "queued": 0,
            "sent": 0,
            "skipped": 0,
            "dropped": 0,
            "sampled_out": 0,
            "failed": 0,
        }
        self._wake = threading.Event()
        self._closing = threading.Event()
        #: Set once Kaimei refused a time this machine's clock gave as ahead of its own: from then on predictions
        #: without a timestamp of their own are timed by Kaimei as they arrive.
        self._clock_ahead = False
        self._stop_by: Optional[float] = None
        self._thread = threading.Thread(
            target=self._run, name=f"kaimei-logger:{model}", daemon=True
        )
        self._thread.start()
        # Weakly, so a logger nobody holds can still be collected; at exit, what is queued is sent first.
        atexit.register(_close_at_exit, weakref.ref(self))

    # --- what a service calls -------------------------------------------------------------------------------------

    def log(
        self,
        input: Mapping[str, Any],
        output: Any = None,
        *,
        prediction_id: Optional[str] = None,
        latency_ms: Optional[float] = None,
        metadata: Optional[Mapping[str, Any]] = None,
        actual: Any = None,
        timestamp: Optional[datetime] = None,
        subject: Optional[str] = None,
    ) -> Optional[str]:
        """Queue one prediction. Returns its id (made here unless given, so outcomes can be logged against it
        later), or ``None`` when it was sampled out or dropped. Never raises and never waits.

        ``subject`` is who the decision was about, as in ``predictions.create`` (Kaimei API 1.14.0)."""
        try:
            if self._closing.is_set():
                self._count("dropped")
                return None
            if self.sample_rate < 1.0 and random.random() >= self.sample_rate:
                self._count("sampled_out")
                return None
            own = str(prediction_id) if prediction_id else f"pred_{uuid.uuid4().hex[:24]}"
            item: Dict[str, Any] = {
                "prediction_id": own,
                "input": dict(input),
                "output": output,
                "metadata": {"sdk": "python", **(dict(metadata) if metadata else {})},
            }
            if timestamp is not None or not self._clock_ahead:
                moment = timestamp or datetime.now(timezone.utc)
                if moment.tzinfo is None:
                    moment = moment.replace(tzinfo=timezone.utc)
                item["timestamp"] = moment.isoformat()
            if latency_ms is not None:
                item["latency_ms"] = latency_ms
            if actual is not None:
                item["actual"] = actual
            if subject is not None:
                item["subject"] = subject
            with self._lock:
                try:
                    self._queue.put_nowait(item)
                except queue.Full:
                    self._counts["dropped"] += 1
                    return None
                self._pending += 1
                self._counts["queued"] += 1
            return own
        except Exception:  # noqa: BLE001 - logging must never break serving
            self._count("dropped")
            log.debug("Kaimei logger: a prediction could not be queued.", exc_info=True)
            return None

    def flush(self, timeout: Optional[float] = 30.0) -> bool:
        """Send what is queued now and wait until it is sent or given up on. ``True`` when nothing is left."""
        self._wake.set()
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._settled:
            while self._pending > 0:
                left = None if deadline is None else deadline - time.monotonic()
                if left is not None and left <= 0:
                    return False
                self._settled.wait(timeout=0.5 if left is None else min(left, 0.5))
                self._wake.set()
        return True

    def close(self, timeout: float = 10.0) -> bool:
        """Stop taking predictions, send what is queued for up to ``timeout`` seconds, and stop the thread. Queued
        predictions still unsent then are counted as dropped. ``True`` when everything queued was sent."""
        if not self._closing.is_set():
            self._stop_by = time.monotonic() + max(0.0, timeout)
            self._closing.set()
        self._wake.set()
        self._thread.join(timeout=max(0.0, timeout) + 1.0)
        with self._lock:
            return self._pending == 0

    @property
    def stats(self) -> Dict[str, int]:
        """Counts so far: ``queued``, ``sent``, ``skipped`` (already logged), ``dropped`` (queue full, or still
        queued at close), ``sampled_out`` and ``failed`` (refused by Kaimei, or not delivered after retries), and
        ``pending`` (queued, not sent yet)."""
        with self._lock:
            return {**self._counts, "pending": self._pending}

    def __enter__(self) -> "BackgroundLogger":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # --- the thread -----------------------------------------------------------------------------------------------

    def _run(self) -> None:
        while True:
            batch = self._collect()
            if batch:
                try:
                    self._send(batch)
                except Exception:  # noqa: BLE001 - the thread must outlive anything one batch does
                    log.warning(
                        "Kaimei logger: a batch of %d could not be sent.", len(batch), exc_info=True
                    )
                    self._done(len(batch), failed=len(batch))
            if self._closing.is_set() and (self._queue.empty() or self._past_stop()):
                self._drop_rest()
                return

    def _collect(self) -> List[Dict[str, Any]]:
        """Up to one batch: as soon as it is full, ``flush_interval`` after its first item, or at once when a flush
        or close asks. Waits at most half a second at a time, so closing is never held up long."""
        batch: List[Dict[str, Any]] = []
        first: Optional[float] = None
        while len(batch) < self.batch_size:
            if self._wake.is_set() or self._closing.is_set():
                wait = 0.0
            elif first is None:
                wait = 0.5
            else:
                wait = first + self.flush_interval - time.monotonic()
            try:
                item = (
                    self._queue.get(timeout=min(wait, 0.5))
                    if wait > 0
                    else self._queue.get_nowait()
                )
            except queue.Empty:
                if first is None and not (self._wake.is_set() or self._closing.is_set()):
                    continue
                break
            batch.append(item)
            if first is None:
                first = time.monotonic()
        self._wake.clear()
        return batch

    def _send(self, batch: List[Dict[str, Any]]) -> None:
        key = new_idempotency_key()
        left_out = 0
        for attempt in range(MAX_ATTEMPTS):
            try:
                # Ids only in the answer (API 1.15.0): the logger reads only how many were logged or skipped.
                done = self._client.predictions.create_batch(
                    model=self.model, items=batch, on_conflict="skip", idempotency_key=key, echo=False
                )
            except RateLimitError as exc:
                if not self._pause(exc.retry_after or _backoff(attempt)):
                    break
                continue
            except APIConnectionError:
                if not self._pause(_backoff(attempt)):
                    break
                continue
            except KaimeiError as exc:
                status = exc.status_code or 0
                if status >= 500:
                    if not self._pause(_backoff(attempt)):
                        break
                    continue
                if _clock_ahead(exc):
                    # Kaimei (1.15.0) refuses a time more than five minutes ahead of its clock, and this machine's
                    # clock is that far ahead: send the batch again with the times this logger gave left out.
                    if not self._clock_ahead:
                        self._clock_ahead = True
                        log.warning(
                            "Kaimei logger: this machine's clock is more than five minutes ahead of Kaimei's. "
                            "Predictions without a timestamp of their own are timed by Kaimei as they arrive."
                        )
                    untimed = _without_recent_times(batch)
                    if untimed != batch:
                        batch = untimed
                        key = new_idempotency_key()
                        continue
                index = _refused_item(exc)
                if index is not None and left_out < MAX_ITEMS_LEFT_OUT and len(batch) > 1:
                    # One value that doesn't fit the model refuses the whole batch: leave it out, send the rest.
                    log.warning(
                        "Kaimei logger: left out prediction %s: %s",
                        batch[index].get("prediction_id"),
                        exc,
                    )
                    batch = batch[:index] + batch[index + 1 :]
                    left_out += 1
                    self._done(1, failed=1)
                    key = new_idempotency_key()
                    continue
                if status == 409 and exc.code == "prediction_id_in_use":
                    # A server from before 1.9.0 ignores on_conflict: the batch sent before this one got there.
                    self._done(len(batch), skipped=len(batch))
                    return
                log.warning(
                    "Kaimei logger: Kaimei refused a batch of %d predictions: %s", len(batch), exc
                )
                self._done(len(batch), failed=len(batch))
                return
            sent = int(_get(done, "count") or 0)
            skipped = len(_get(done, "skipped") or [])
            self._done(
                len(batch), sent=sent, skipped=skipped, failed=max(0, len(batch) - sent - skipped)
            )
            return
        log.warning(
            "Kaimei logger: gave up on a batch of %d predictions after %d tries.",
            len(batch),
            MAX_ATTEMPTS,
        )
        self._done(len(batch), failed=len(batch))

    def _pause(self, seconds: float) -> bool:
        """Wait before trying again, unless closing leaves no time for it. ``False`` when there is none."""
        seconds = min(max(float(seconds), 0.0), MAX_PAUSE)
        if self._stop_by is not None and time.monotonic() + seconds > self._stop_by:
            return False
        if self._closing.wait(timeout=seconds) and self._past_stop():
            return False
        return True

    def _past_stop(self) -> bool:
        return self._stop_by is not None and time.monotonic() >= self._stop_by

    def _drop_rest(self) -> None:
        dropped = 0
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
            dropped += 1
        if dropped:
            log.warning(
                "Kaimei logger: %d predictions were still queued at close and were not sent.",
                dropped,
            )
            self._done(dropped, dropped=dropped)

    def _done(self, finished: int, **counts: int) -> None:
        with self._settled:
            for name, value in counts.items():
                self._counts[name] += value
            self._pending = max(0, self._pending - finished)
            self._settled.notify_all()

    def _count(self, name: str) -> None:
        with self._lock:
            self._counts[name] += 1


def _close_at_exit(ref: "weakref.ReferenceType[BackgroundLogger]") -> None:
    logger = ref()
    if logger is not None:
        logger.close(timeout=5.0)


def _backoff(attempt: int) -> float:
    return random.uniform(0.5, min(1.0 * (2**attempt), MAX_PAUSE))


def _get(answer: Any, name: str) -> Any:
    if isinstance(answer, Mapping):
        return answer.get(name)
    return getattr(answer, name, None)


def _clock_ahead(exc: KaimeiError) -> bool:
    """Whether Kaimei refused an item's ``timestamp`` as ahead of its clock."""
    param = str(getattr(exc, "param", "") or "")
    return exc.status_code == 422 and param.endswith(".timestamp") and "ahead" in str(exc)


def _without_recent_times(batch: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The batch with every timestamp from the last ten minutes on (by this clock) left out: the ones this logger
    gave, and any ahead of it. Older ones, given on purpose, are kept."""
    since = datetime.now(timezone.utc) - timedelta(minutes=10)
    out = []
    for item in batch:
        stamp = item.get("timestamp")
        try:
            moment = datetime.fromisoformat(str(stamp)) if stamp else None
        except ValueError:
            moment = None
        if moment is not None and moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        if stamp is not None and (moment is None or moment >= since):
            item = {key: value for key, value in item.items() if key != "timestamp"}
        out.append(item)
    return out


def _refused_item(exc: KaimeiError) -> Optional[int]:
    """The position of the one item a 400 or 422 names (``items.12.actual``), or ``None``."""
    if exc.status_code not in (400, 422):
        return None
    param = str(getattr(exc, "param", "") or "")
    parts = param.split(".")
    if len(parts) >= 2 and parts[0] == "items" and parts[1].isdigit():
        return int(parts[1])
    return None


__all__ = ["BackgroundLogger"]

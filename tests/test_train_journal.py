"""The local journal: records round-trip, a torn or corrupt record is skipped, and a process killed mid-write
(``kill -9``) leaves a journal that reads cleanly and uploads exactly once."""

from __future__ import annotations

import math
import os
import subprocess
import sys
import textwrap
import time
from datetime import datetime
from pathlib import Path

import pytest

from _train_fake import wait_for
from kaimei.train import journal as J
from kaimei.train.sync import sync_journal


def _write(directory: Path, records) -> J.JournalWriter:
    writer = J.JournalWriter(directory)
    writer.append(records)
    writer.close()
    return writer


def _scalars(key: str, start: int, count: int) -> bytes:
    steps = list(range(start, start + count))
    return J.scalars_record([(key, steps, [1_700_000_000_000 + s for s in steps], [s / 10 for s in steps])])


def test_records_round_trip(tmp_path: Path) -> None:
    hist = ([float(i) for i in range(65)], list(range(64)))
    records = [
        J.scalars_record([("train/loss", [0, 1], [10, 20], [2.5, math.nan]), ("val/auc", [1], [20], [math.inf])]),
        J.dists_record([{"key": "dist/w", "step": 3, "time": 30, "quantiles": [float(i) for i in range(9)], "hist": hist}]),
        J.matrix_record("layers/grad_norm", ["a", "b"], [5], [50], [[0.1, 0.2]]),
        J.json_record(J.T_ITEMS, {"events": [{"kind": "note", "step": 1}], "console": [{"t": 1, "text": "hi"}]}),
        J.json_record(J.T_PATCH, {"config": {"lr": 0.1}}),
        J.json_record(J.T_FINISH, {"status": "finished"}),
    ]
    _write(tmp_path, records)
    read = list(J.JournalReader(tmp_path).records())
    assert [r.type for r in read] == [J.T_SCALARS, J.T_DISTS, J.T_MATRIX, J.T_ITEMS, J.T_PATCH, J.T_FINISH]
    key, steps, times, values = J.decode_scalars(read[0])[0]
    assert (key, steps, times, values[0]) == ("train/loss", [0, 1], [10, 20], 2.5) and math.isnan(values[1])
    assert J.decode_scalars(read[0])[1][3] == [math.inf]
    assert read[0].points == 3
    dist = J.decode_dists(read[1])[0]
    assert dist["quantiles"] == [float(i) for i in range(9)] and dist["hist"] == hist
    assert J.decode_matrix(read[2])["values"] == [[0.1, 0.2]]
    assert read[3].header["events"][0]["kind"] == "note"
    assert read[4].header == {"config": {"lr": 0.1}}
    # Positions chain: each record starts where the last ended.
    assert all(read[i].end == read[i + 1].start for i in range(len(read) - 1))
    assert J.JournalReader(tmp_path).end() == read[-1].end
    assert [e.points for e in J.JournalReader(tmp_path).entries()] == [r.points for r in read]


def test_reading_from_a_position_and_up_to_a_limit(tmp_path: Path) -> None:
    _write(tmp_path, [_scalars("k", i * 10, 10) for i in range(5)])
    read = list(J.JournalReader(tmp_path).records())
    middle = list(J.JournalReader(tmp_path).records(read[1].start, read[3].start))
    assert [r.start for r in middle] == [read[1].start, read[2].start]


def test_a_torn_last_record_is_skipped(tmp_path: Path) -> None:
    _write(tmp_path, [_scalars("k", i * 10, 10) for i in range(4)])
    segment = tmp_path / J.segment_name(1)
    data = segment.read_bytes()
    segment.write_bytes(data[:-7])  # killed in the middle of writing the last record
    read = list(J.JournalReader(tmp_path).records())
    assert len(read) == 3
    assert [J.decode_scalars(r)[0][1][0] for r in read] == [0, 10, 20]


def test_a_corrupt_record_in_the_middle_is_skipped(tmp_path: Path) -> None:
    _write(tmp_path, [_scalars("k", i * 10, 10) for i in range(4)])
    entries = list(J.JournalReader(tmp_path).entries())
    segment = tmp_path / J.segment_name(1)
    data = bytearray(segment.read_bytes())
    data[entries[1].start[1] + 20] ^= 0xFF  # a flipped bit inside record 2's body
    segment.write_bytes(bytes(data))
    reader = J.JournalReader(tmp_path)
    read = list(reader.records())
    assert [J.decode_scalars(r)[0][1][0] for r in read] == [0, 20, 30]
    assert reader.corrupt == 1


def test_a_garbled_length_resynchronises_on_the_next_record(tmp_path: Path) -> None:
    _write(tmp_path, [_scalars("k", i * 10, 10) for i in range(3)])
    entries = list(J.JournalReader(tmp_path).entries())
    segment = tmp_path / J.segment_name(1)
    data = bytearray(segment.read_bytes())
    at = entries[1].start[1]
    data[at : at + 4] = b"XXXX"  # the magic of record 2 is gone
    segment.write_bytes(bytes(data))
    read = list(J.JournalReader(tmp_path).records())
    assert [J.decode_scalars(r)[0][1][0] for r in read] == [0, 20]


def test_a_new_process_starts_a_new_segment_after_a_torn_one(tmp_path: Path) -> None:
    _write(tmp_path, [_scalars("k", 0, 10), _scalars("k", 10, 10)])
    first = tmp_path / J.segment_name(1)
    first.write_bytes(first.read_bytes()[:-3])
    writer = J.JournalWriter(tmp_path)
    assert writer.segment == 2
    writer.append([_scalars("k", 20, 10)])
    writer.close()
    read = list(J.JournalReader(tmp_path).records())
    assert [J.decode_scalars(r)[0][1][0] for r in read] == [0, 20]
    assert read[-1].start[0] == 2


def test_segments_roll_over_and_read_in_order(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(J, "SEGMENT_BYTES", 600)
    writer = J.JournalWriter(tmp_path)
    for i in range(30):
        writer.append([_scalars("k", i * 10, 10)])
    writer.close()
    assert len(J.segments(tmp_path)) > 3
    read = list(J.JournalReader(tmp_path).records())
    assert [J.decode_scalars(r)[0][1][0] for r in read] == [i * 10 for i in range(30)]
    # Resuming from a position in a middle segment reads the rest in order.
    tail = list(J.JournalReader(tmp_path).records(read[17].start))
    assert len(tail) == 13


def test_the_committed_position_hides_what_is_not_flushed(tmp_path: Path) -> None:
    writer = J.JournalWriter(tmp_path)
    writer.append([_scalars("k", 0, 10)])
    first = writer.flush()
    writer.append([_scalars("k", 10, 10)])  # buffered, not flushed
    assert len(list(J.JournalReader(tmp_path).records(J.START, first))) == 1
    second = writer.flush()
    assert len(list(J.JournalReader(tmp_path).records(J.START, second))) == 2
    writer.close()


CHILD = textwrap.dedent(
    """
    import sys, time
    import kaimei
    run = kaimei.init(sync=sys.argv[3], dir=sys.argv[1], id=sys.argv[2], console=False, hardware=False,
                      environment=False, quiet=True, base_url=sys.argv[4] if len(sys.argv) > 4 else None,
                      api_key="km_test_fake")
    i = 0
    while True:
        run.log({"train/loss": 1.0 / (i + 1), "train/step": i})
        i += 1
        if i % 500 == 0:
            time.sleep(0.002)
    """
)


def _kill_child_while_logging(tmp_path: Path, run_id: str, sync: str, base_url: str = "", until=None) -> Path:
    args = [sys.executable, "-c", CHILD, str(tmp_path), run_id, sync] + ([base_url] if base_url else [])
    child = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    directory = tmp_path / run_id
    try:
        assert wait_for(lambda: sum(p.stat().st_size for p in directory.glob("seg-*.kmj")) > 300_000, timeout=60), (
            child.stderr.read().decode() if child.poll() is not None else "child wrote too little"
        )
        if until is not None:
            assert wait_for(until, timeout=60), "the child's uploads never got going"

    finally:
        child.kill()  # TerminateProcess on Windows, SIGKILL elsewhere: no atexit, no flush
        child.wait(timeout=30)
    return directory


def test_a_killed_process_leaves_a_readable_journal_that_uploads_once(tmp_path: Path, fake) -> None:
    run_id = "run_" + "a1" * 10
    directory = _kill_child_while_logging(tmp_path, run_id, "offline")
    read = list(J.JournalReader(directory).records())
    steps = [s for r in read if r.type == J.T_SCALARS for key, ss, _t, _v in J.decode_scalars(r) if key == "train/loss" for s in ss]
    assert steps and steps == list(range(len(steps)))  # every complete record, in order, no gaps

    # The writer is dead (its lock goes stale); `kaimei sync` sends everything and says the run crashed.
    os.utime(directory / "writer.lock", (time.time() - 3600, time.time() - 3600))
    died = max(p.stat().st_mtime for p in directory.glob("seg-*.kmj"))
    for segment in directory.glob("seg-*.kmj"):  # the process died an hour before anyone synced it
        os.utime(segment, (died - 3600, died - 3600))
    client = fake.client()
    result = sync_journal(directory, client, progress=False)
    assert result.outcome == "uploaded"
    assert fake.steps(run_id, "train/loss") == steps
    assert fake.runs[run_id]["status"] == "crashed"
    # It ended when its journal was last written, not when it was synced.
    ended = datetime.fromisoformat(fake.runs[run_id]["finish"]["ended_at"]).timestamp()
    assert abs(ended - (died - 3600)) < 2
    assert fake.runs[run_id]["create"]["sync"] == "offline"
    # Syncing again sends nothing twice.
    batches = fake.runs[run_id]["batches"]
    again = sync_journal(directory, client, progress=False)
    assert again.outcome == "up to date"
    assert fake.runs[run_id]["batches"] == batches and fake.steps(run_id, "train/loss") == steps


def test_a_live_run_killed_mid_upload_loses_nothing_and_duplicates_nothing(tmp_path: Path, fake) -> None:
    from _train_fake import serve

    server, url = serve(fake)
    try:
        run_id = "run_" + "b2" * 10
        fake.chaos_rates = {"drop-after": 0.05, "500": 0.05}
        directory = _kill_child_while_logging(
            tmp_path, run_id, "live", url, until=lambda: run_id in fake.runs and fake.runs[run_id]["batches"] >= 20
        )
        fake.chaos_rates = {}
        assert run_id in fake.runs and fake.runs[run_id]["batches"] > 0
        os.utime(directory / "writer.lock", (time.time() - 3600, time.time() - 3600))
        os.utime(directory / "upload.lock", (time.time() - 3600, time.time() - 3600))
        from kaimei import Kaimei

        result = sync_journal(directory, Kaimei(api_key="km_test_fake", base_url=url, max_retries=0), progress=False)
        assert result.outcome == "uploaded", result
        journal_steps = [
            s for r in J.JournalReader(directory).records() if r.type == J.T_SCALARS
            for key, ss, _t, _v in J.decode_scalars(r) if key == "train/loss" for s in ss
        ]
        assert fake.steps(run_id, "train/loss") == journal_steps
        assert len(set(journal_steps)) == len(journal_steps)
        assert fake.runs[run_id]["status"] == "crashed"
    finally:
        server.stop()


@pytest.mark.parametrize("cut", [1, 5, 11, 40])
def test_every_truncation_point_reads_cleanly(tmp_path: Path, cut: int) -> None:
    _write(tmp_path, [_scalars("k", i * 10, 10) for i in range(3)])
    segment = tmp_path / J.segment_name(1)
    data = segment.read_bytes()
    segment.write_bytes(data[: len(data) - cut])
    read = list(J.JournalReader(tmp_path).records())
    assert len(read) == 2
    assert sum(e.points for e in J.JournalReader(tmp_path).entries()) == 20

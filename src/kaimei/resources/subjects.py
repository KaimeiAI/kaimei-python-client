from __future__ import annotations

from .._objects import APIObject
from ._base import Resource


class Subjects(Resource):
    """``/v1/subjects`` — what was logged about one person, and erasing it (Kaimei API 1.14.0).

    A subject is whoever a decision was about: a customer, applicant or account id of yours, sent as ``subject`` when
    the prediction is logged (``predictions.create(..., subject=...)``). Kaimei stores only a keyed hash of it and
    never shows it back. The subject travels in the request body, never in the address, so it stays out of access
    logs. An API key needs ``subjects:read`` to look one up and ``subjects:write`` to erase one, when it is limited.
    """

    def lookup(self, subject: str) -> APIObject:
        """The decisions logged with this ``subject``, the first thousand of them, for answering a person who asks
        what is held about them: ``decisions`` (how many) and ``items`` (each one's ``id``, ``model_id``,
        ``decided_at`` and ``has_actual``). Reviewers and above."""
        return self._post("/v1/subjects/lookup", {"subject": subject})

    def erase(self, subject: str) -> APIObject:
        """Delete every decision logged with this ``subject``, with their explanations and what was recorded as
        decided, in one call. Returns how many ``decisions`` and ``explanations`` were deleted: at most 100,000
        decisions a call, so for a subject with more, call again until ``decisions`` is 0. Refused (``409
        record_held``), with nothing deleted, while a hold covers any of them. Admins and owners. The audit log
        records how many were erased, not the subject."""
        return self._post("/v1/subjects/erase", {"subject": subject})

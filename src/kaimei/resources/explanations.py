from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, Iterator, Mapping, Optional, Sequence, Union

from .._http import new_idempotency_key
from .._objects import APIObject, wrap
from ._base import Page, Resource, compact


class Explanations(Resource):
    """``POST /v1/explanations`` — feature-level attributions for one prediction."""

    def create(
        self,
        *,
        model: str,
        input: Mapping[str, Any],
        prediction_id: Optional[str] = None,
        method: str = "shapley",
        options: Optional[Mapping[str, Any]] = None,
        attributions: Optional[Mapping[str, float]] = None,
        output: Any = None,
        base_value: Optional[float] = None,
        metadata: Optional[Mapping[str, Any]] = None,
        idempotency_key: Optional[str] = None,
        readout: Optional[Mapping[str, Any]] = None,
        **extra: Any,
    ):
        """Create an explanation.

        Sent with an Idempotency-Key (``idempotency_key``, or one made for the call), so a retry after a timeout
        gets the explanation already made back instead of a second one.

        ``method`` is ``shap`` (KernelSHAP), ``shapley`` (permutation sampling),
        ``lime`` (tabular features or image patches), ``gradcam`` (image models whose
        convolutional layers were uploaded), ``occlusion`` (image patches), or ``auto``.

        Image options: ``target_class`` (default: the predicted class), ``grid`` (patches per
        side; 4, or 8 for images 64 pixels or larger), and for Grad-CAM ``layer`` (a node id;
        default: the last convolutional feature map). Image explanations return
        ``options["heatmap"]``, a grid in ``[-1, 1]`` (``[0, 1]`` for Grad-CAM) covering the image.

        ``readout`` says which one number is explained when the model answers with something else (Kaimei API
        1.22.0): ``{"kind": ..., "class": ..., "slot": ...}``, e.g. ``{"kind": "share", "class": "scratch"}`` for a
        segmentation, ``{"kind": "slot", "slot": 17}`` for one of a detector's boxes, ``{"kind": "closeness"}`` for a
        clustering. It goes in ``options["readout"]``; the model's profile lists the kinds (``profile.readouts``).
        """
        row = dict(input)
        if attributions is None:
            self._check_gaps(model, row)
        body: Dict[str, Any] = {
            "model": model,
            "input": row,
            "prediction_id": prediction_id,
            "method": method,
            "options": _with_readout(options, readout),
            "attributions": dict(attributions) if attributions else None,
            "output": output,
            "base_value": base_value,
            "metadata": dict(metadata) if metadata else None,
        }
        body.update(extra)
        return self._post("/v1/explanations", compact(body), idempotency_key=idempotency_key or new_idempotency_key())

    def create_batch(
        self,
        *,
        model: str,
        items: Sequence[Mapping[str, Any]],
        idempotency_key: Optional[str] = None,
    ):
        """Explain or store up to 100 inputs of one model in one request (25 when Kaimei computes the attributions;
        Kaimei API 1.10.0). Each item takes what :meth:`create` takes but ``model``. Items Kaimei refuses come back in
        ``errors`` with their ``index``; the rest are in ``data``."""
        body = {"model": model, "items": [dict(item) for item in items]}
        return self._post(
            "/v1/explanations/batch", body, idempotency_key=idempotency_key or new_idempotency_key()
        )

    def compare_methods(
        self,
        model: str,
        input: Mapping[str, Any],
        methods: Optional[Sequence[str]] = None,
        *,
        prediction_id: Optional[str] = None,
        options: Optional[Mapping[str, Any]] = None,
        top: int = 5,
        idempotency_key: Optional[str] = None,
    ) -> APIObject:
        """Explain one input with several methods, and say how far they agree.

        ``methods`` defaults to every method the API lists for the model (``explain_methods``, without ``auto``,
        which is one of the others under another name). Each method is one call to :meth:`create`, so one
        explanation of the month's allowance. No prediction is logged for them: pass ``prediction_id`` to attach
        them all to a prediction already in the log. ``options`` go to every call (``target_class``, ``seed``).

        Returns the ``explanations``, one per method in order, and what they say together:

        - ``agreement``: a ``sentence`` that follows the numbers ("All three put credit_score first and agree on
          the top three."), the ``rank_correlation`` (Spearman's, over every input's absolute attribution,
          averaged over the pairs of methods), the input each method puts ``first``, ``same_first``, and the
          inputs they push ``opposed`` ways;
        - ``rows``: one per input any method ranks in its top ``top``, by mean rank, with each method's
          attribution and rank (``pandas.DataFrame(comparison.to_dict()["rows"])`` is the table);
        - ``costs``: each method's ``n_evals``, ``latency_ms`` and whether it is ``exact``, with how in ``detail``.

        ``idempotency_key`` names the comparison: each method's explanation is sent with ``<key>-<method>``. Called
        again with the same key after one method failed or timed out (LIME on a large image model can take a minute),
        the explanations already made come back at once, uncharged, and only the rest are made. Each call already
        waits for an explanation the server is still making (409, or Cloudflare's 524) rather than making it twice.
        """
        from .._methods import comparable, summarize

        if methods is None:
            listed = self._client._request("GET", f"/v1/models/{model}").get("explain_methods") or []
            methods = comparable([str(method) for method in listed])
            if not methods:
                raise ValueError(f"The API lists no explanation method for model {model}, so there is nothing to compare.")
        methods = list(methods)
        if len(methods) < 2:
            raise ValueError(f"Comparing methods needs at least two, and model {model} has {methods}.")
        shared = {"log_prediction": False, **dict(options or {})}
        explanations = [
            self.create(
                model=model,
                input=input,
                prediction_id=prediction_id,
                method=method,
                options=shared,
                idempotency_key=_method_key(idempotency_key, method),
            ).to_dict()
            for method in methods
        ]
        return wrap(
            {
                "object": "method_comparison",
                "model": model,
                "methods": [str(item.get("method")) for item in explanations],
                "explanations": explanations,
                **summarize(explanations, top=top),
            }
        )

    def retrieve(self, explanation_id: str) -> APIObject:
        return self._get(f"/v1/explanations/{explanation_id}")

    def delete(self, explanation_id: str) -> APIObject:
        """Delete one stored explanation. The decision it explains stays logged.

        An explanation of a decision under a hold is not deleted. The audit log keeps that it was deleted
        and by whom.
        """
        return self._delete(f"/v1/explanations/{explanation_id}")

    def list(
        self,
        *,
        model: Optional[str] = None,
        prediction_id: Optional[str] = None,
        method: Optional[str] = None,
        limit: int = 20,
        offset: int = 0,
        cursor: Optional[str] = None,
        since: Optional[Union[str, datetime]] = None,
        until: Optional[Union[str, datetime]] = None,
    ) -> Page:
        return self._page(
            "/v1/explanations",
            {
                "model": model,
                "prediction_id": prediction_id,
                "method": method,
                "limit": limit,
                "offset": None if cursor else offset,
                "cursor": cursor,
                "since": since,
                "until": until,
            },
        )

    def iterate(self, **params: Any) -> Iterator[Any]:
        params.pop("offset", None)
        return self._iter("/v1/explanations", params)


def _method_key(key: Optional[str], method: str) -> Optional[str]:
    """One method's key in a comparison named ``key``: within the API's 255 characters, and the same every call."""
    if not key:
        return None
    suffix = f"-{method}"
    return f"{str(key)[: 255 - len(suffix)]}{suffix}"


def _with_readout(options: Optional[Mapping[str, Any]], readout: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    """``options`` with ``readout`` in it (an explicit ``readout`` wins over one inside ``options``)."""
    merged = dict(options) if options else {}
    if readout is not None:
        merged["readout"] = dict(readout)
    return merged or None

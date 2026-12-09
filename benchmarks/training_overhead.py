"""What Kaimei Training costs a training loop: step time with and without it, on ResNet-50, BERT-base and GPT-2.

Each model trains from random weights on random data (nothing is downloaded) on the GPU in bfloat16, in a process of
its own per setting, so no setting's hooks see another's:

- ``none``: no Kaimei.
- ``metrics``: ``kaimei.init(detail="metrics")`` and ``kaimei.autolog()``: losses, learning rates, step times.
- ``standard``: the default: per-layer internals within the capture governor's budget (3% of step time).
- ``full``: per-layer internals on more steps, with histograms.

The run journals offline (``sync="offline"``) into a temporary folder, so the network is out of the measurement; the
journal thread, the internals and the health checks all run as they do live. ``landscape`` (ResNet-50 only) trains
as ``standard`` does and then measures the loss landscape with the training path (``run.landscape("trajectory")``).

    python benchmarks/training_overhead.py              # every model and setting, a table at the end
    python benchmarks/training_overhead.py resnet50 standard   # one, as a JSON line
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Dict, Tuple

MODELS = ("resnet50", "bert", "gpt2")
SETTINGS = ("none", "metrics", "standard", "full")
WARMUP = 30
STEPS = int(os.environ.get("KAIMEI_BENCH_STEPS", "300"))


def _model(name: str, torch: Any) -> Tuple[Any, Callable[[], Tuple[Any, ...]], Callable[[Any, Tuple[Any, ...]], Any], str]:
    """The model, a batch maker, its loss, and what one step is."""
    device = "cuda"
    if name == "resnet50":
        import torchvision

        model = torchvision.models.resnet50(num_classes=1000)
        x = torch.randn(64, 3, 224, 224, device=device)
        y = torch.randint(0, 1000, (64,), device=device)
        return model, lambda: (x, y), lambda m, b: torch.nn.functional.cross_entropy(m(b[0]), b[1]), "64 images, 224x224"
    if name == "bert":
        from transformers import BertConfig, BertForSequenceClassification

        model = BertForSequenceClassification(BertConfig(num_labels=2))
        ids = torch.randint(0, 30522, (32, 128), device=device)
        labels = torch.randint(0, 2, (32,), device=device)
        return model, lambda: (ids, labels), lambda m, b: m(input_ids=b[0], labels=b[1]).loss, "32 sequences of 128 tokens"
    if name == "gpt2":
        from transformers import GPT2Config, GPT2LMHeadModel

        model = GPT2LMHeadModel(GPT2Config())
        ids = torch.randint(0, 50257, (8, 512), device=device)
        return model, lambda: (ids,), lambda m, b: m(input_ids=b[0], labels=b[0]).loss, "8 sequences of 512 tokens"
    raise SystemExit(f"model is one of {', '.join(MODELS)}")


def one(name: str, setting: str) -> Dict[str, Any]:
    import torch

    torch.manual_seed(0)
    model, batch, loss_of, unit = _model(name, torch)
    model = model.to("cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    run = None
    landscape_s = None
    if setting != "none":
        import kaimei

        detail = "standard" if setting == "landscape" else setting
        run = kaimei.init(project="overhead benchmark", name=f"{name}-{setting}", sync="offline", detail=detail,
                          dir=tempfile.mkdtemp(prefix="kaimei-bench-"), console=False, quiet=True)
        kaimei.autolog()
        if detail != "metrics":
            run.watch(model, optimizer)
        if setting == "landscape":
            run.landscape("trajectory", at="end", model=model, loss=loss_of, data=batch(), resolution=21, batches=1, batch_size=64)

    def step() -> None:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = loss_of(model, batch())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if run is not None:
            run.log({"train/loss": loss.detach()})

    model.train()
    for _ in range(WARMUP):
        step()
    torch.cuda.synchronize()
    began = time.perf_counter()
    for _ in range(STEPS):
        step()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - began
    if run is not None:
        finishing = time.perf_counter()
        run.finish()
        if setting == "landscape":
            landscape_s = time.perf_counter() - finishing
    return {
        "model": name,
        "setting": setting,
        "unit": unit,
        "steps": STEPS,
        "step_ms": 1000 * elapsed / STEPS,
        "landscape_s": landscape_s,
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
    }


def main() -> None:
    if len(sys.argv) == 3:
        print("RESULT " + json.dumps(one(sys.argv[1], sys.argv[2])), flush=True)
        return
    results = []
    plan = [(m, s) for m in MODELS for s in SETTINGS] + [("resnet50", "landscape")]
    for name, setting in plan:
        out = subprocess.run([sys.executable, __file__, name, setting], capture_output=True, text=True, encoding="utf-8", errors="replace")
        lines = [line for line in out.stdout.splitlines() if line.startswith("RESULT ")]
        if not lines:
            print(f"{name} {setting} failed (exit {out.returncode}):\n{out.stderr[-2000:]}", file=sys.stderr)
            continue
        results.append(json.loads(lines[-1][7:]))
        print(lines[-1][7:], flush=True)
    base = {r["model"]: r["step_ms"] for r in results if r["setting"] == "none"}
    print(f"\n{'model':<10}{'setting':<11}{'ms/step':>9}{'overhead':>10}")
    for r in results:
        extra = f"{100 * (r['step_ms'] / base[r['model']] - 1):+.1f}%" if r["model"] in base and r["setting"] != "none" else ""
        note = f"  (landscape {r['landscape_s']:.0f} s)" if r.get("landscape_s") else ""
        print(f"{r['model']:<10}{r['setting']:<11}{r['step_ms']:>9.1f}{extra:>10}{note}")


if __name__ == "__main__":
    main()

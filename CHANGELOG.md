# Changelog

## 0.30.0 — 2026-12-20

For Kaimei API 1.24.0: requests on large models that take a minute or more, found uploading a VGG16 image classifier.
Works with older APIs as 0.29.0 does; `analyses.cancel` needs 1.24.0.

### Added

- **`analyses.cancel(id)`** stops an analysis that is queued or running; its `status` becomes `canceled`, and it
  keeps the insights it stored before then. `analyses.wait` returns at `canceled` as at `completed` and `failed`.
- **`compare_methods(..., idempotency_key=...)`** names a comparison: each method's explanation is sent with
  `<key>-<method>`, so calling it again with the same key after a timeout gets the explanations already made back,
  uncharged, and makes only the rest.
- **`Kaimei(keyed_patience=240)`**: how long a keyed POST may keep waiting for the server to finish it.

### Fixed

- **A keyed POST waits for its answer.** One that met Cloudflare's 524 (the API still working after 100 seconds, as
  LIME on a large CNN could) was not retried, and one whose first copy was still running (409
  `idempotency_key_in_use`) was asked for again at most three times within a few seconds, then raised. Both are now
  asked for again, with the same key, until the answer comes (honouring `Retry-After`), for up to `keyed_patience`
  seconds. On an API that names a dated version (1.20.0 and later), a POST to a route that has honoured keys since
  1.10.0 is retried before that route has echoed a key. Cloudflare's 520–523 are retried as 502–504 are.
- **`models.upload` answers the model as it is.** A model large enough to be registered from its summary first, or
  uploaded with reference rows, came back as it was registered: drawn, not runnable, with no explanation methods
  and no rows. It is read again once its weights, structure and rows are up.
- **The behaviour chart of a multiclass model** is labelled "confidence (probability of the class given)", in
  percent, as its histogram is (`payload.quantity == "confidence"`); it was labelled with the first class's
  probability, "P(BACTERIA)". A binary model's is labelled with the class the analysis was about.

## 0.29.0 — 2026-12-13

For Kaimei API 1.22.0: outcomes, performance, analyses and explanations for every task. Works with older APIs as
0.28.2 does; there they refuse what they always refused.

### Added

- **`readout=` on `analyses.create` and `explanations.create`**: which one number an analysis or explanation is
  about when the model answers with something else (labels, a text, boxes, a mask, a group, an embedding, a tensor),
  e.g. `readout={"kind": "share", "class": "scratch"}` for a segmentation or `{"kind": "slot", "slot": 17}` for one of
  a detector's boxes. It goes in `options["readout"]`; the model's profile lists the kinds it offers.
- **Outcomes in a task's own form** go through `predictions.log_actuals` and `predictions.create(actual=...)` as they
  are: a list of labels, a text, a list of boxes, a mask, a group, a tensor. A NumPy array (a mask, a tensor) is sent
  as nested lists.
- **Large tensors go in parts.** A tensor whose compressed bytes pass 32 MB is sent as slices of its first axis, each
  in its own request, to an API that keeps a tensor in parts (1.22.0), so a language model with a large embedding
  table uploads through Cloudflare's 100 MB and 100-second limits. An older API gets it whole, as before.
- **The new measures in notebooks and tables**: `display` and the performance cards name and format each task's
  measures (micro F1, ROUGE-L, mAP@0.5, mean IoU, adjusted Rand, nearest-neighbour accuracy, RMSE and the rest), and
  a performance series' table has their columns.

## 0.28.2 — 2026-12-13

A classifier's checkpoint is read as a classifier, so it can be registered without saying its task. Works with any
Kaimei API, like 0.28.1.

### Fixed

- **A classifier's checkpoint was read as a regression.** `run.checkpoint(model, upload="structure")` read a network
  it wasn't told the task of as a regression. Kaimei can't run a regression of several outputs, so the checkpoint
  was drawn, not run, and `run.register_checkpoint` refused it (`checkpoint_not_runnable`); one with a single logit
  reported raw scores. When the run knows the model is a classifier, its checkpoint is now read as one, and kept
  that way only if Kaimei can run it. The run knows from:
  - the loss `kaimei.autolog()` saw in a PyTorch backward pass (cross-entropy or negative log-likelihood:
    multiclass; binary cross-entropy: binary; mean squared, smooth L1 or Huber error: a regression, left as it is);
  - a Keras model's compiled loss, or a loss module the model keeps (`loss`, `loss_fn` or `criterion`);
  - a loss module given to `run.landscape(loss=...)`;
  - a probe set given its classes.
  `structure={"task": ...}` still decides when given, and a checkpoint whose weights are summarised (the default
  `upload="auto"`) is read as before.

## 0.28.1 — 2026-12-11

An artifact's file types, the same on every computer. Works with any Kaimei API, like 0.28.0 (API 1.21.1 adds a
report's runs-table values, which the console reads).

### Fixed

- **An artifact's files had the type another program registered on Windows.** `run.log_artifact` took each file's
  type from `mimetypes.guess_type`, which reads Windows' registry, so with Excel installed a `.csv` was listed as
  `application/vnd.ms-excel` in the console's file list. The client now reads Python's own table, the same on every
  computer: a `.csv` is `text/csv` wherever it is logged. Versions already logged keep the type they were given.

## 0.28.0 — 2026-12-11

For Kaimei API 1.21.0 and its Training Studio (contract §18, §20, §22). Any API works: an older one keeps a plane's grid and leaves its
insets and third coordinate out, shows a run's expected length among its summary values only, and has no route for
probe embeddings, which the client says once and stops sending.

### Fixed

- **Landscapes of models with batch norm read losses the run never had.** This changes the numbers of every
  landscape of a PyTorch model with batch norm. A landscape evaluated the model in `eval()` mode, so its batch-norm
  layers used their running statistics: those of the final weights, while a trajectory's snapshots and a grid's far
  points have other weights. On a ResNet-18 run a snapshot whose training loss was about 0.9 came out at 1471, and
  earlier snapshots and half the grid were not finite. A layer that keeps running statistics (batch norm, or
  instance norm made to track them) is now evaluated on each evaluation batch's own statistics, as it was while the
  weights were trained, with everything else in evaluation mode (dropout off): `batchnorm="batch"`, the new default
  of `run.landscape`, `kaimei.train.landscape.calculate`, `as_model` and `kaimei landscape --model`
  (`--batchnorm`). `batchnorm="running"` is the old behaviour. It holds for every kind (planes, lines, Hessians,
  sharpness, step probes, the noise scale): all of them evaluate through the same code. A layer you froze (in eval
  mode while the model trains) stays on its running statistics, as it trains, and so does a batch of one example,
  which has no statistics of its own. Which layers are frozen is read at the optimizer's steps, so a landscape of a
  run computed after a validation left the model in eval mode still knows, and a model trained wholly in eval mode
  is read on its running statistics throughout; a landscape computed outside a run (`calculate`,
  `kaimei landscape`) goes by the modes the model is in, and takes none as frozen when the whole model is in eval
  mode (`batchnorm="running"` says otherwise). A loss function that calls `model.eval()` itself still gets the running
  statistics, and is told so once: leave the mode to the landscape. Each landscape's `stats.batchnorm` says which
  were used (`"batch"` or `"running"`; absent for a model with no such layer, whose numbers are unchanged). Keras
  models are evaluated on their moving statistics as before, recorded as `"running"` and said once: Keras takes
  `training=` for the whole call, so batch statistics would turn dropout on with them. A `SyncBatchNorm` of a
  distributed job stays on its running statistics too (in training mode it would wait for the other ranks).
- **A landscape or a probe evaluation un-froze layers.** Both put the model back with `model.train()`, which sets
  every module to training mode: a layer kept in eval mode inside a training model (frozen batch norm) came back
  training. Every module's own mode is now put back, beside the parameters and buffers (running means and variances,
  `num_batches_tracked`), bit for bit. A module in another mode is still asked through its own `train()` first, so
  one that does more there than keep a flag (a LoRA layer that merges its weights for `eval()`, a layer that caches
  for evaluation) is left as a training loop leaves it.
- **A landscape of a model whose `train()` moves its weights left them moved.** A landscape copied the weights back
  and then called `model.train()`: a loralib-style LoRA layer, merged by the landscape's `eval()`, took its low-rank
  product out of weights that no longer held it. The modes are now put back first and the weights copied back after,
  so they are exactly what they were.
- **Probe sets of a compiled model were never evaluated.** `run.probe(..., model=torch.compile(net))` recorded no
  evaluation and said nothing: choosing the model asked the compiled module for its truth value, which it answers
  with its length, and most modules have none. A model only given to `run.watch` got one evaluation and then none.
  The model is now chosen by whether there is one. With `embed=True` the layer of a compiled or data-parallel model
  is read by running the module itself for the probe's pass (a compiled module's graphs know nothing of a hook put
  on later, and replicas each see a part of the batch), and is named without the wrapper (`fc`, not
  `_orig_mod.fc`).
- **A landscape computed between two training steps could be recorded as the step's.** At `detail="full"` and
  `"max"` the hooks `run.watch` arms for a capture step took the first pass they saw: a landscape's own pass (its
  batch norms now in training mode), its loss and its gradients could become that step's batch-norm drift,
  per-example losses and gradient noise scale. Kaimei's own passes (landscapes and probe evaluations) are now left
  out of them, on whichever thread PyTorch runs them (a GPU's backward pass has a thread of its own).

### Added

- **Zoom levels of a plane.** `run.landscape("trajectory", at="end", levels=2)` (2 is the default; `levels=1` is the
  single grid as before) adds `insets` to the landscape: finer grids on the same plane and directions, at the same
  resolution, centred on the final point. Each is sized to hold the last quarter of the snapshots (the next level
  the last sixteenth) with 35% of room, in the main ranges' proportions, between 1/64 and 1/3 of their span and
  never past them, and labelled (`"last 25% of the path"`). A path too short for a level, or one that ends where it
  stands, gets fewer; never an error. `random-plane` takes `levels` too (default 1; inset `i` spans the main ranges
  over `4**i`). At most 8 insets, and 1,048,576 cells with the grid. `stats.levels` says how many levels a plane has.
  Also `kaimei landscape --levels N`, and `kaimei.train.landscape.path_zooms`, `range_zooms` and `zoom_levels`. A
  trajectory plane now takes about twice as long to compute by default.
- **A trajectory's third coordinate.** When the path has a third principal direction (an eigenvalue above 1e-12 of
  the total), each trajectory point carries `z`, its coordinate along it, and `explained_variance` three shares.
  `pca_plane(...)["coords"]` then holds `(x, y, z)`; the grid stays on the first two directions.
- **Probe embeddings.** `run.probe(examples, labels, embed=True)` records, in the same forward pass as the
  predictions, what the model's last `nn.Linear` reads for each example; `embed="<module name>"` records that
  module's output. More than two dimensions are averaged over all but the examples and the features (`[N, T, D]` to
  `[N, D]`, a convolution's `[N, C, H, W]` or `[N, C, L]` to `[N, C]`: the kind of the layer, or of the last layer
  in a named block, says where the features are), and a layer wider than 64 is projected to 64 by a fixed
  Gaussian matrix (seed 0, scaled by 1/√64; `kaimei.train.probes.projection`), the same at every evaluation. The
  set's first 5,000 examples are sent as 16-bit floats to `POST /v1/runs/{id}/probe-embeddings`, for at most 200
  evaluations of a run: a journal record of their own (type 19), sent after the evaluation's predictions under an
  `Idempotency-Key`, compressed, retried like the rest, and by `kaimei sync` for an offline run. On a PyTorch model
  the layer is read by a forward hook that is on the model only during the probe's own forward pass, and the tensors
  leave the device on the journal thread. Keras models built from layers (Sequential or functional) answer the layer
  beside their predictions. A layer that can't be read is said once and the predictions go on; an API without the
  route is said once, sent no more, and the probe sets stop reading the layer.
- **A run's expected length.** `kaimei.init(total_steps=N)` and `run.expect(steps=N)` say how many steps the run
  is to take, for Kaimei's progress and time left. It is the summary value `total_steps`, sent with the next batch
  and again when it changes. The adapters say it where their framework knows and you have not: Lightning
  (`trainer.estimated_stepping_batches`, with one optimizer in automatic optimization), Hugging Face
  (`state.max_steps`), Keras (a fit's batches times its epochs to come, when Keras can count them), XGBoost and
  CatBoost under `autolog` (the rounds asked for), LightGBM (where its iterations end) and Stable-Baselines3
  (`total_timesteps`). scikit-learn is left out: its `max_iter` is a cap its fits often stop short of, and their
  curves are logged after the fit.
- **`client.runs.story(run_id)`, `client.runs.probe_dynamics(run_id, probe_set=None, examples=None)` and
  `client.runs.probe_embeddings(run_id, probe_set=None, examples=None)`** read what the console's Studio draws:
  the story of a run (phases, moments, a headline and a verdict, worked out by Kaimei from the run's own numbers),
  a probe set's predictions at every evaluation with accuracy, confusion and calibration, and a layer's
  representations projected on three fixed axes. They need the API release after 1.18.0 (an older one answers
  404).
- **`client.runs.delete_landscape(run_id, landscape_id)`** removes a landscape, so one this release computes can
  take the place of a wrong one on a plan that keeps a single landscape a run (the API release after 1.18.0).

## 0.27.0 — 2026-12-11

For Kaimei API 1.20.0, which dates its versions. The client asks for the version it is written for, `2026-12-09`, with
every request; an older API ignores that, and every call works against it as with 0.26.0.

### Added

- **Dated API versions.** Every request sends `Kaimei-Version: 2026-12-09` (`kaimei.API_VERSION`), so the client is
  answered the same way whatever version its workspace is pinned to. `Kaimei(api_version="2026-12-08")` asks for
  another, and `api_version=None` sends none, so the workspace's pinned version answers. `client.last_api_version`
  is the version the latest answer was given under, and an error's `api_version` the one it was given under.
  `organization.api_version()` reads the workspace's pinned version and `organization.set_api_version(version)` moves
  it (owners and admins).
- **Test traffic apart from live traffic.** The reads built from logged predictions take `environment="live"`,
  `"test"` or `"all"`: `predictions.list`, `decisions.list`, `models.stats`, `performance`, `pr_curve`, `monitoring`,
  `population`, `alpha`, `compare` (with `source="predictions"`), `similar`, `organization.overview`,
  `projects.list` and `projects.retrieve` (with `include="summary"`) and `projects.overview`. It is sent only when
  given; left out, the API reads the traffic of the caller's own kind of key.
- **Model aliases.** `models.aliases(model)` lists a lineage's aliases, `models.set_alias(model, name, target)` points
  one at a version (making it if new), `models.rollback_alias(model, name)` points it back where it was, and
  `models.delete_alias(model, name)` removes it. `"credit-risk@prod"` names the version an alias points at anywhere
  a model is asked for.
- `predictions.delete(prediction_id, reason=None)` deletes a logged prediction, as `decisions.delete` does.
- `models.list(sort=...)`: `"-updated_at"` (the default), `"created_at"`, `"-created_at"`, `"name"` or `"-name"`.
- `api_keys.list(limit=..., offset=...)`.

### Changed

- **`api_keys.list()` returns a page** (`keys.data`, `keys.total`, `keys.has_more`, `keys.auto_paging_iter()`), as
  every other list does, instead of a list of keys; under 2026-12-09 the API answers a page. An API that answers
  every key at once (an older one, or a workspace pinned to 2026-12-08 with `api_version=None`) comes back as one
  page. Code that iterated the list should iterate `keys.data` or `keys.auto_paging_iter()`.
- **Under 2026-12-09 a test key reads test traffic.** Counts, monitoring, performance and the other reads of logged
  traffic show what keys of the caller's own kind logged: a `km_test_` key's calls no longer show live traffic, nor
  a live key's test traffic. Pass `environment="all"` for both, or `api_version="2026-12-08"` for the old behaviour.
- **Under 2026-12-09 an unknown filter value is an error** (`422 invalid_filter_value`, naming the values there are)
  instead of an empty page: an analysis `status`, an explanation `method`, an insight `type` or `severity`, a
  prediction `source` and an invitation `status`. The client itself sends only values the API knows.
- `models.upload_reference_data(..., mode="append")` sends the rows to `POST /v1/models/{model}/reference-data/rows`,
  as `PUT` with `mode="append"` is deprecated in 1.20.0; against an API without that route it sends the `PUT` as
  before. Uploading a model's reference data in pieces appends this way.
- An error's `request_id` is read from its body (`error.request_id`, API 1.20.0) when the `X-Request-Id` header is
  missing, as when a proxy drops it.

## 0.26.0 — 2026-12-11

For Kaimei API 1.19.0: training runs linked to registered models. Against an older API, `kaimei.init(model=)` links the
run with a `PATCH` instead and `run.register_checkpoint` is refused, as the API lacks the route.

### Added

- **Runs linked to registered models.** `kaimei.init(..., model="credit-risk")` (a slug, an id or a model object)
  links the run when it is created: `model` goes in the create body the journal keeps, so `sync="after"`, offline
  runs and `kaimei sync` link it too, and a resumed run given another model is relinked. A model the workspace lacks
  is said once and the run is recorded unlinked; against an API from before `model` on create, the client links the
  run with a `PATCH` instead. `run.link_model(model)` links it at any time (`None` unlinks), through the journal like
  `run.name = ...`, and `run.finish(model=)` takes a model object too.
- **`run.register_checkpoint(checkpoint, *, name=None, slug=None, project=None, description=None, link=True)`**
  makes a checkpoint's model (what `run.checkpoint(...)` returned, or a `ckp_…` id) a registered model and returns
  it: listed, counted in the plan's models and kept when the run is deleted, linked to the run by default. It waits
  (`timeout=120`) for the uploader to have sent the checkpoint and its structure; a `sync="after"` run sends them when
  it finishes, so it is called after `run.finish()` there. Kaimei must be able to run the checkpoint, so record it
  with `upload="structure"` (and a classifier's task, `structure={"task": ...}`, or it is read as a regression that
  doesn't match the model's own answers); one recorded with the default `upload="auto"` has its weights summarised and
  is refused (`checkpoint_not_runnable`). Unlike logging it raises: the API's refusal as a `KaimeiError` with its `code`, and
  `RuntimeError` offline, without an API key, or when the checkpoint wasn't sent in time.
  `client.runs.checkpoints(run_id)` and `client.runs.register_checkpoint(run_id, checkpoint_id, ...)` call the routes
  directly. The register route needs API 1.19.0.

### Fixed

- **Calibrated classifiers under scikit-learn 1.10.** scikit-learn 1.10 (2026-12-09) calibrates a member's
  probabilities when it has them, rather than its score, and gives a sigmoid calibrator their logit. The client read
  every `CalibratedClassifierCV` the old way, so one fitted under 1.10 was uploaded drawn, not run. It now reads the
  model the way the installed scikit-learn calibrates it and marks such a sigmoid `"logit": true`, which API 1.19.0
  runs; an older API ignores it, finds the model's answers differ and calls it drawn, not run, as before. The tests no
  longer need `PassiveAggressiveClassifier`, which 1.10 removed.

## 0.25.1 — 2026-12-10

For Kaimei API 1.18.0, like 0.25.0. scikit-learn 1.10 (released 2026-12-09) calibrates a `CalibratedClassifierCV`
member's probabilities rather than its score, so under it such a model is uploaded drawn, not run: the client's
check catches the difference. Client 0.26.0, for API 1.19.0, runs it.

### Fixed

- **A trajectory landscape no longer slows training down.** `run.landscape("trajectory")` takes a snapshot of the
  weights every 10 updates at first, and each one was copied, compared with the first and written to disk on the
  training thread: ResNet-50 on an RTX 5070 trained 24% slower (115 ms an update instead of 93) until the snapshots
  thinned out. Now the training thread only starts the copy and a writer thread does the rest. A PyTorch model's
  weights go to pinned host memory without waiting, the GPU copying them before the next update changes them. The
  same run trains at 93 ms an update, with the same 33 snapshots. The default schedule also stays under the 3%
  overhead budget the internals keep to. It doubles its interval when copying the weights costs the training thread
  more than that. It also doubles when the writer is still busy with the last snapshot; the next snapshot is then
  taken at the first update after the writer is free, and training does not wait. `every=<steps>` keeps its steps,
  waiting for the writer if it must. A model with over 1 GiB of weights is copied to ordinary host memory, which the
  training thread waits for (the default schedule then slows down to stay within the budget).

## 0.25.0 — 2026-12-09

For Kaimei API 1.18.0: sweeps, versioned artifacts, large files in object storage and checkpoint filmstrips, and
fixes from the training showcase. Against an older API every call works as it did; the new features say once that
the API lacks them and do nothing.

### Added

- **Sweeps.** `kaimei.sweep(config, project=)` makes a hyperparameter sweep from W&B's sweep configuration (`grid`,
  `random` or `bayes`) and returns its id; `kaimei.sweep_agent(sweep_id, function, count=)` runs `function` for each trial,
  whose `kaimei.init()` makes the trial's run with the trial's values in its config, linked to the sweep. A trial
  that raises is finished `failed` and the agent goes on. `kaimei.init(sweep=id)` links a run of your own;
  `client.sweeps` has `create`, `list`, `retrieve`, `next` and `stop`. `kaimei.compat.wandb.sweep` and `agent` map
  to these (`run.sweep_id` too), and the Optuna adapter links a study's trials with `sweep=`. Needs an API with
  `/v1/sweeps`; an older one makes `kaimei.sweep` return None with one warning, and a run's sweep is left out (also
  when the sweep isn't in the workspace), never its run.
- **Versioned artifacts.** `run.log_artifact(path_or_dir, name, type="dataset", aliases=(), metadata=None)` logs a
  file or folder as a new version of an artifact: the files are copied into the journal (`artifacts/<sha256>`) while
  they are hashed, a block at a time, and an `artifact` journal record is sent in the background like any other:
  the manifest (`POST /v1/artifacts`), then only the files Kaimei lacks (up to 16 MB to the API, larger ones through
  an object-storage upload URL), then the commit, carrying on from `upload.json` after a crash or with
  `kaimei sync`. `run.use_artifact("name[:vN|:alias]", download=True)` resolves the version, records the use, and
  downloads it into `<journal root>/.artifacts/<artifact id>/v<N>/`, checking each file's SHA-256 as it streams; a
  copy already there is reused. A manifest naming a path that could land outside that folder (`..`, an absolute
  path, a drive such as `D:evil.bat`, a backslash) gets `None` and a warning, and nothing of it is written. An API
  without the routes (`404`), without object storage for a large file (`501`),
  a quota or an unknown artifact is said once and nothing raises into training (`use_artifact` answers `None`).
  `kaimei.compat.wandb` maps `wandb.Artifact` (`add_file`, `add_dir`, `add_reference`), `run.log_artifact(artifact,
  aliases=)`, `run.use_artifact("name:alias")`, `artifact.download(root=)` and `artifact.file()` onto these; they
  used to warn and do nothing. Needs API 1.18.0 or later.
- **Run files over 16 MB, up to 5 GB, go to the API's object storage.** A file logged with a run (an image, a
  table, or `kaimei.train.RawFile`, now exported there) that is over 16 MB, or made with
  `RawFile(..., upload="object")`, asks the API for an upload URL (`POST /v1/runs/{id}/files/uploads`), PUTs the
  bytes there straight from the journal on disk, without the API key, and completes it
  (`POST /v1/runs/{id}/files/{file}/complete`). Where it got to is kept in `upload.json`, so a retry or
  `kaimei sync` after a crash carries on with the same file; a refused or expired URL is asked for again, and a file
  refused four times stays in the journal with one warning. An API without object storage (`501`, or `404` from one
  before the routes) is said once, and files go as before: up to 16 MB, larger ones staying in the journal. Files
  over 16 MB used to be skipped when logged; they are now kept in the journal (up to 5 GB) for this. Ending a run
  never waits on a PUT in progress: `run.finish(wait=False)` (and `kaimei.init()` finishing a run still open) leaves
  it to the background thread, and `finish(timeout=)` stops it between two chunks when the timeout passes, to be
  sent again by `kaimei sync`.
- **`run.probe(..., upload_inputs=True)`** uploads the probe set's inputs once, as an `.npz` run file (a dict's
  arrays or a DataFrame's columns by name, anything else as `x`; tensors on the host, text as text), and links it to
  the set (`PUT /v1/probe-sets/{id}/inputs`), for the API's checkpoint filmstrip and reliance
  (`GET /v1/runs/{id}/filmstrip`, `/reliance`) over checkpoints recorded with `upload="structure"`. Over 16 MB it is
  skipped with one warning; the same inputs already linked to the set are not uploaded again. Against an API without
  the route (its probe sets answer no `inputs`), nothing is uploaded and it says so once. Never raises into training.
- **Flax NNX modules have a structure of their own.** `run.checkpoint(model)` on an `nnx.Module` recorded no
  structure, because Kaimei's own readers had nothing for Flax. They now read its `nnx.Linear`, `nnx.Conv` (2-D),
  `nnx.LayerNorm`, `nnx.BatchNorm`, `nnx.Embed` and `nnx.Dropout` layers in the order the module set them, with their
  weights (or their shapes and statistics, as a checkpoint sends them); any other Flax module is drawn as one step
  with its parameters, and your own modules are walked into. NNX calls its activations as functions, which the
  module does not hold, so this reading is always drawn, never run (`approximate`). A convolutional module needs
  `input_shape=(height, width, channels)`.
- **`input_shape` and `feature_names` give a JAX model an example to be converted for.** Without `sample=`, a JAX
  function or NNX module is converted by `jax2onnx` for an all-zero example of `input_shape` (one example's shape,
  without the batch axis), or one row of `feature_names`. So `run.checkpoint(model, upload="structure",
  structure={"input_shape": [8]})` uploads a structure Kaimei runs, checked against JAX.

### Fixed

- **`kaimei.autolog(disable=True)` kept the options autolog was given.** With every framework unhooked, a later
  `autolog()` or Optuna trial still used them: an earlier `sync="offline"` kept trials from ever uploading. Unhooking
  every framework now forgets them.
- **Converting an NNX module changed it.** Its conversion was checked against it in the mode it was in: mid-training,
  the check moved its BatchNorm statistics and drew from its Dropout's random numbers, and a model with either was
  drawn, not run, because the check's answers were training ones. It is now converted and checked as it predicts,
  and every flag and variable is put back after.
- **The reason a JAX model was not converted names jax2onnx** (`pip install jax2onnx`), also when onnx is missing
  too: it said only `pip install onnx`.
- **A second run in the same process stayed at step 0.** `kaimei.autolog()` numbered PyTorch optimizers once per
  process, so while the first run's optimizer was alive (a notebook kernel, a script with two runs) the second run's
  optimizer counted as its second one: its steps never moved, every point and data-map evaluation was stamped step 0,
  and its losses went to `train/loss/opt1` and `opt/lr/opt1`. Each run now numbers its own optimizers.
- **ReLU layers dead from the start went unreported.** The `dead_units` check fired only when a layer's share of zero
  outputs rose during training, so a layer dead from its first capture (biases initialised far negative, say) never
  counted. It now does, and says the units never came alive. (The detectors are a copy of the API's; it changes too.)
- **The client's own health checks ignored the project's settings.** The five checks that can stop a run with no
  network judged at `normal` sensitivity whatever the project said. They now take the sensitivity, and each
  detector's own, that Kaimei answers with when the run is created.
- **An import into one Kaimei server made importing into another skip the runs.** `kaimei import` remembered what it
  had uploaded in one state file for every server, so a trial import into a test server made the real import report
  "already imported". A server other than Kaimei's own now keeps a state file of its own; production's is unchanged.
- **A random-plane landscape around a parameter vector was flat.** Filter normalisation leaves one-dimensional tensors
  (biases) still, as is usual, so a model that is only vectors, such as a SciPy fit's parameters, got two zero
  directions and a plane of one repeated value. Such a model now moves each number in proportion to its own size,
  and its plane spans ±10% unless `ranges=` says otherwise. Networks are unchanged.
- **Kaimei refused the structure of a PyTorch network on flat vectors.** With no feature names, the module reader
  gave the network one input, so a checkpoint of `nn.Sequential(nn.Linear(784, 256), ...)` was refused ("Weight
  shape (256, 784) does not accept 1 inputs"). The inputs now come from a one-dimensional `input_shape`, or from the
  first `Linear` layer when nothing before it but flattening, dropout or an identity changes the width. A network
  given a `sample` is still read from the sample, as before, so its labels and output still decide its task.

## 0.24.1 — 2026-12-07

For Kaimei API 1.15.1 (any API works as with 0.24.0). Distributed training's per-layer numbers, and a copy of the
API's health detectors.

### Fixed

- **Per-layer numbers were too large when several ranks held the same shard.** A sharded capture added every rank's
  shard sums together, so a shard held by several ranks was counted once per copy. This happens with HSDP (FSDP's
  HYBRID_SHARD, or FSDP2 on a 2-D mesh), tensor parallelism with data parallelism (and a tensor-parallel layer's
  replicated parameters), FSDP's NO_SHARD and DeepSpeed's MiCS. Gradient, weight, update and optimizer-state norms
  (and `opt/grad_norm`) came out √copies too large, and non-finite counts copies times too large. Ratios, shares and
  quantiles, such as `update_ratio`, `grad_zero_frac` and `eff_lr`, were right. Each rank now weighs its part by
  1 / copies, read from the parameter's mesh,
  its FSDP sharding group or its DeepSpeed partition group, so the sums are whole-tensor numbers again. FSDP's
  full sharding, FSDP2 on a 1-D mesh and ZeRO-3 were right before and are unchanged.
- **The mislabeled-examples finding about one example** read "1 example were never predicted as their label"; it
  now agrees in number. (The health detectors are a copy of the API's; the API changes with it.)
- **The health detectors' copy follows the API's**: once a run overfits, the mislabeled-examples check judges its
  examples up to where the validation loss was best, so wrong labels the model later learned by heart are still
  found (`kaimei.train.health._detectors.memorising_from`). That check runs in the API; the client's own checks are
  unchanged.

## 0.24.0 — 2026-12-07

For Kaimei API 1.15.0. Against an older API every call works as it did.

### Added

- `predictions.create_batch(..., echo=False)` asks for each logged prediction's `id`, `model_id` and `created_at`
  only, not its input and output back. An older API ignores it.

### Changed

- The background logger asks for ids only (`echo=False`): it reads only how many were logged or skipped.
- API 1.15.0 refuses a prediction time more than five minutes ahead of its clock. When this machine's clock is that
  far ahead, the logger sends a refused batch again without the times it gave, warns once, and from then on leaves
  the time of predictions logged without one to Kaimei. A time given with `timestamp=` is sent as given; if Kaimei
  refuses it, only that prediction is left out. A time without a time zone is read as UTC, so pass an aware one.

## 0.23.0 — 2026-12-07

For Kaimei API 1.14.0, which adds personal-data controls, undoable deletion and a sealed audit log. Against an older
API every call works as it did; the new ones answer 404 there (`auth.delete_account` 405).

### Added

- **Subjects.** `predictions.create(..., subject=...)`, an item's `subject` in `predictions.create_batch`, and
  `client.logger(model).log(..., subject=...)` say who a decision was about (a customer or applicant id of yours).
  Only a keyed hash is stored and it is never returned. `client.subjects.lookup(subject)` lists the decisions logged about them, and
  `client.subjects.erase(subject)` deletes those decisions with their explanations and what was recorded as decided.
  The subject travels in the request body, never the address. An older API ignores `subject`.
- **Your own data.** `auth.export()` returns your account, workspaces, sessions and personal workspace as one JSON
  document (`auth.export(path)` writes it to a file instead). `auth.delete_account(password=..., code=...)` deletes
  your account, and `auth.restore_account(email=..., password=...)` brings it back within 30 days.
- **Undoing an organization's deletion.** `organizations.deleted()` lists the organizations you deleted and can still
  restore, and `organizations.restore(organization_id)` brings one back within 30 days.
- **The audit log's chain and stream.** `audit_log.verify()` checks the hash chain every entry is sealed into.
  `audit_log.set_stream(url)` sends every entry to an HTTPS address of yours (Enterprise), with a signing `secret`
  shown once; `stream()`, `test_stream()` and `delete_stream()` read, try and stop it.
  `kaimei.verify_stream_signature(secret, header, body)` checks a delivery's `X-Kaimei-Signature` in constant time
  and refuses one signed more than five minutes from now.

### Changed

- `organization.delete(confirm=...)` takes `password`, and `code` or `recovery_code` when two-factor sign-in is on,
  which API 1.14.0 asks for. They are sent in a JSON body with `confirm`, which still goes in the query as well. A
  deleted organization can be restored for 30 days.
- Notebook cards show an input the API hid from you (named in `masked_inputs`: an input marked sensitive, which
  viewers and limited API keys without `sensitive-inputs:read` don't see) as "hidden", not as empty or missing.
- API 1.14.0 has new scopes for `api_keys.create(scopes=[...])`: `agents:read`/`agents:write`,
  `subjects:read`/`subjects:write` and `sensitive-inputs:read`. A limited key made from then on needs
  `agents:write` to run a model's agent; `models:write` no longer covers it.
## 0.22.0 — 2026-12-06

Kaimei Training: live monitoring of model training. Needs Kaimei API 1.13.0, which has the training
routes (`/v1/runs`); against an older one a run says so once and keeps its local journal for
`kaimei sync` later. `import kaimei` stays as light as before: none of this loads until it is used.

### Added

- **`kaimei.init(...)` → `Run`**, also a context manager (a block that raises marks the run `failed`, with the
  exception's type, message and last traceback lines), with `kaimei.log`, `kaimei.finish`, `kaimei.run` (the current
  run) and `kaimei.autolog()`. `run.log(dict, step=, epoch=, commit=)` takes Python and NumPy numbers, one-value
  PyTorch, JAX and TensorFlow tensors (kept as references and read on a background thread, never with `.item()` on
  the training thread), arrays (9 quantiles and a 64-bin histogram), and `kaimei.Image`, `Text` and `Table` (run
  files). Also `define`, `event`, `note`, `alert`, `config` (secret-looking keys masked; changes sent as updates),
  `summary`, `tags`, `notes`, `dataset(name, fingerprint)`, `watch(model)` (module tree), `checkpoint`,
  `probe`, `stop_requested`, `on_finding(callback)`, `policy(stop_on=[...])` and `finish(status=, model=)`.
- **A local journal** under `./kaimei-runs/<run id>/` (`dir=`, `KAIMEI_DIR`): append-only, length-prefixed,
  checksummed records with columns packed by the standard library, flushed every second. A torn or corrupt record is
  skipped on reading, so a journal survives `kill -9`.
- **An uploader** on a background thread: batches of at most 1,000 points every 2 seconds, one in flight per writer,
  each numbered and saved before it is sent so a resend after a timeout or crash is stored once; heartbeats every 30
  seconds; the stop flag and findings read from every answer. Outages, 429s, 500s and quota refusals are said once,
  backed off and caught up; training never sees an exception and never waits.
- **Three sync modes**: `sync="live"` (default), `"after"` (one request at start, the upload with a progress bar at
  the end) and `"offline"` (no network until `kaimei sync`). Runs still open at exit are finished.
- **Captured with no code**: Python, OS, CPU and GPU models, packages, git commit, branch, remote (no credentials)
  and dirty flag (`code="diff"` adds the diff), the command line with secrets masked, console output with tokens
  scrubbed, hardware load every 10 seconds (`psutil`, NVML; `pip install "kaimei[train]"`), and module trees of
  PyTorch, Keras and scikit-learn MLP models.
- **Adapters** for PyTorch loops, Lightning, Hugging Face Transformers, Accelerate, Keras, XGBoost, LightGBM,
  CatBoost, scikit-learn (one run per `*SearchCV` candidate), scipy.optimize (`run.scipy_callback()`), Optuna (one
  run per trial), Stable-Baselines3 and TensorBoard writers; each stops its loop when the run is asked to stop.
- **Client-side health checks** `non_finite`, `divergence`, `loss_spike`, `exploding_gradients` and
  `loss_scale_collapse` on the journal thread (a non-finite value within milliseconds), from a byte-for-byte copy
  of the API's detectors module (`kaimei.train.health._detectors`); no check but `non_finite` fires in a run's
  first 200 steps (or 2% of its steps). `run.policy(stop_on=[...], checkpoint_on_stop=)` stops
  the run offline (unknown detector names warn); `run.on_finding` hears the client's findings and Kaimei's; every
  adapter stops its loop on such a stop.
- **Checkpoints**: `run.checkpoint(model, label=None, upload="auto", step=None)` records the step's metrics and a
  `checkpoint` event; `"auto"` sends the structure with weights summarised as shapes and statistics,
  `"structure"` with every weight (both to a hidden checkpoint model, through `client.models.upload_structure`),
  `"results"` only probe predictions, `"none"` the metrics and `path=`. Quota refusals and unreadable models are
  said once and never reach training.
- **Probe sets**: `run.probe(examples, labels=None, ids=None, every="epoch", send_inputs=False)` registers ids,
  labels and an inputs fingerprint (inputs stay local unless `send_inputs=True`), and posts predictions computed
  here for PyTorch, Keras, scikit-learn, XGBoost and LightGBM at each epoch, evaluation, checkpoint or `N` steps;
  `run.evaluate_probes(model)` for custom loops. Checkpoints and probes are journal records: resumable, sent once
  (`Idempotency-Key`), and sent by `kaimei sync` for offline runs.
- **`kaimei.compat.wandb`**: `import kaimei.compat.wandb as wandb` maps `init`, `log`, `config`, `summary`,
  `define_metric`, `watch`, `alert`, `Image`, `Histogram`, `Table`, `finish` and `wandb.run` onto Kaimei;
  `install()` makes `import wandb` resolve to it (the Hugging Face trainer's `report_to="wandb"` feeds Kaimei);
  `tee=True` also writes to W&B. Unsupported calls warn once and do nothing.
- **`kaimei import`** from W&B (`wandb.Api`, full history), MLflow (a tracking server's REST API or a local
  `mlruns` folder), TensorBoard, Neptune exports, Comet, ClearML, Aim, and CSV or JSON Lines in a documented layout:
  original timestamps, `source: "import"` with `imported_from`, resumable with a local state file, skips runs
  already copied, paced to the source's rate limits.
- **The `kaimei` command**: `login`, `sync`, `runs ls [--local]`, `export --format jsonl|csv|parquet`, `gc`,
  `tensorboard [--follow]` and `import <source> <target>`.

- **Client-side health check** `non_finite` (NaN or infinity in a loss or the gradient norm), the hook for the
  mirrored detectors to come (`kaimei.train.health`).
- **The `kaimei` command**: `login`, `sync`, `runs ls [--local]`, `export --format jsonl|csv|parquet`, `gc` and
  `tensorboard [--follow]`.
- **Per-layer internals** (phase 4) at `detail="standard"` and up, from `run.watch(model, optimizer, layers=,
  detail=)` and, under `kaimei.autolog()`, the PyTorch (a plain loop's optimizer is matched to its module),
  Lightning, Hugging Face and Keras adapters: gradient and weight norms, update ratios (read from SGD, Adam or
  AdamW state; `update="exact"` copies the weights instead), zero and non-finite shares as `layers/<measure>`
  matrices; at `"full"` distributions (`dist/grad|weight|update|act/<tensor>`), activations, attention entropy,
  optimizer state, loss scale and batch-norm drift; at `"max"` per-example losses (`train/example_loss`, hardest
  examples as `hardest_examples` events, named by `run.batch_ids`) and the gradient noise scale. Every 10 steps to
  500, then every 50; an overhead governor (`overhead=0.03`) doubles the intervals past its budget and records a
  `governor` event. Statistics are computed on the device and read on a background thread. Rank 0 only under data
  parallelism; one all-reduce of per-shard sums under FSDP, FSDP2, tensor parallelism and ZeRO-3.
  `kaimei.keras.instrument(model)` (PyTorch backend through the PyTorch engine; JAX and TensorFlow inside the
  compiled step) and `kaimei.jax.monitor()` (an Optax transformation measuring inside `jit`). XGBoost and LightGBM
  add `layers/tree_gain` by feature; scikit-learn's `partial_fit` adds `layers/coef_norm`. The client's `non_finite`
  check names the tensor a non-finite gradient or weight first appeared in. `kaimei export` writes the matrices
  (`layers/<measure>.csv`) and landscapes.
- **Loss landscapes** (phase 5): `run.landscape(kind, every=, at=, ...)` for `random-plane` (filter-normalised
  directions), `trajectory`/`pca-plane` (up to 40 snapshots on disk in 16 bits, Gram matrix streamed in chunks,
  exact projections and explained variance), `line`, `hessian` (Lanczos top eigenvalues, Hutchinson trace, stochastic
  Lanczos quadrature density), `sharpness` with `landscape/stability_line` (2 / lr), `noise-scale` and `step-probe`,
  on fixed evaluation batches chosen by seed with a stored fingerprint, weights and buffers restored bit for bit.
  Grids, lines and spectra go to `POST /v1/runs/{id}/landscapes` through the journal (with an `Idempotency-Key`, so
  a resend is stored once; refused ones never hold up the rest); offline runs send them with `kaimei sync`.
  `kaimei.train.landscape` works without a run (`calculate`), with PyTorch, Keras, JAX, scikit-learn, scipy-style
  vectors or any object with `params()`, `set_params()` and `loss()`; `kaimei landscape` computes one from saved
  checkpoints. `client.runs.layers`, `distributions`, `landscapes`, `landscape` and `create_landscape`.
- `client.runs`: `list`, `iterate`, `get`, `update`, `stop`, `delete`, `export`, `series`, `points`, `events`,
  `logs`, `findings`, `compare`.

### Changed

- `Kaimei()` with no key given and no `KAIMEI_API_KEY` uses the key `kaimei login` stored
  (`~/.kaimei/credentials.json`, or `KAIMEI_CONFIG_DIR`).

### Fixed

- **FSDP and ZeRO-3 jobs could hang**: a sharded capture's all-reduce was issued by rank 0 alone when only rank 0
  watched the model (the Hugging Face and Lightning adapters), or by some ranks only when their governors or a
  failure parted their schedules. The ranks now agree at the first capture, through the job's store, whether
  every rank watches the model (if not, rank 0 records its own shards, with no collective, and says so); captures
  follow the step alone; and each capture's all-reduce carries every rank's verdict and governor vote, so all ranks
  stop, slow down or speed up together. The adapters take part on every rank.
- One refused value no longer loses its batch: refused parts are left out by series key (or content), never by
  index; a refused key is remembered for later batches; a refusal that names nothing halves the batch until only
  its one record stays behind.
- Update ratios copy no weights by default (that was a copy of every updated weight before each capture step,
  memory the size of the model). They are read from SGD, Adam and AdamW state; `update="exact"` is the opt-in for
  other optimizers. The SGD estimate is exact with weight decay.
- scikit-learn under autolog: git is read once per process, `finish(wait=False)` never waits for the environment,
  and `cross_validate`, `cross_val_score`, `cross_val_predict`, `learning_curve`, `validation_curve` and
  `permutation_test_score` are one run each (a fit went from 188 to about 6 ms).
- `kaimei import mlflow` read only inside the folder: an `artifact_uri` elsewhere, on another host or a UNC path,
  and links out of the folder, are never looked at (a shared folder could have your own files uploaded, and on
  Windows looking at `\\host\share` sends your credentials). The Neptune, CSV/JSON Lines and TensorBoard
  importers and `kaimei sync` (file records, checkpoint structures) read only inside their folder too.
- `kaimei sync` sends a crash as a request instead of a journal record, and judges a writer by its process on this
  machine, not only by its lock's age: a live run whose lock looked old was marked crashed and lost its later
  points.
- Plain `torchrun` (no `--rdzv-id`) made a run per rank; the ranks now share rank 0's run through torchrun's store
  (or the process group's). A rank with nothing to share an id by keeps its journal local and says to pass `id=`.
- `kaimei.compat.wandb.install()` no longer serves stubs to the real wandb's own imports (its `init` imports
  `wandb.sdk.lib.service_connection` on first use).
- The PyTorch adapter keeps at most 1,024 losses between optimizer steps, and the optimizer drives the run's step
  from its first step: a loop that updates its weights by hand kept every loss tensor and logged at step 0.
- Bodies are gzipped only on the routes Kaimei reads gzip on (records, landscapes, checkpoints, probe results,
  probe sets); a 415 elsewhere no longer turns gzip off for every later batch.
- A run on a local or self-hosted API no longer prints a link to Kaimei's dashboard: the link comes from the API's
  host (`KAIMEI_DASHBOARD_URL` names one for any other), and `run.url` is None when it isn't known.
- `run.watch(..., detail=)` at a more detailed level than the run's sends the level to Kaimei.
- Health: the API's detectors module, copied byte for byte (no `exploding_gradients` from tiny norms, no
  `non_finite` for steps a GradScaler skipped, prediction collapse and overconfidence from probe evaluations).

## 0.21.0 — 2026-12-06

For Kaimei API 1.12.0, whose lists, totals and histories stay fast at hundreds of millions of predictions.

### Changed

- A list shown in a notebook says "10,000+" when the API counted only that far (`page.total_capped`, which every
  page now documents). Against an older API, `total_capped` is absent and nothing changes.
- `decisions.list(q=...)` documents that API 1.12.0 matches ids that start with the text.


## 0.20.0 — 2026-12-05

For Kaimei API 1.11.0, which makes every sign-in a session that can be signed out and adds two-factor sign-in. API
keys work exactly as before. Against an older API every call works as it did; the new ones answer 404 there.

### Added

- `auth.verify_mfa(mfa_token=..., code=...)` (or `recovery_code=...`) finishes signing in to an account with
  two-factor sign-in on. For such an account, `auth.login` returns `mfa_challenge` with an `mfa_token` instead
  of a session.
- `auth.sessions()`, `auth.revoke_session(id)` and `auth.revoke_other_sessions()` list and sign out an account's
  sessions; `auth.mfa()` says whether two-factor sign-in is on.

### Changed

- With API 1.11.0, `auth.logout()` ends the session on the server, so its token stops working at once. A token
  from `auth.login` on an older API stops working when the API is upgraded: sign in again.

## 0.19.0 — 2026-11-29

For Kaimei API 1.10.0. Against an older API every call works as it did; the new ones answer 404 or 405 there.

### Added

- `predictions.log_actuals(..., missing="hold")` keeps an outcome whose prediction isn't logged yet, such as one
  still in a background logger's queue, and applies it when the prediction arrives. Those ids come back in `held`.
- `explanations.create_batch(model=..., items=[...])`: up to 100 explanations of one model in a request (25 when
  Kaimei computes them), with refused items in `errors`.
- `api_keys.update(key_id, name=..., scopes=[...])` renames a key or changes its scopes.
- `analyses.create` sends an Idempotency-Key, so a retried call starts the analysis once. A keyed POST is now
  retried only on a route that has itself echoed a key, so against API 1.9.0, which takes keys on logging but not
  on analyses, a timed-out `analyses.create` is still never sent twice.

## 0.18.0 — 2026-11-28

For Kaimei API 1.9.0: logging at production volume. Against an older API every call works as it did, and a POST is
never sent twice.

### Added

- **`client.logger(model)`, a background logger** (K1). `log.log(input, output)` puts a prediction in a bounded
  queue and returns at once with its id; a daemon thread sends batches of up to 1,000 with `on_conflict="skip"`,
  retries them through rate limits and outages, and sends what is left when the process exits. It never raises: a
  full queue drops predictions, and `log.stats` counts what was sent, skipped, dropped, sampled out and failed.
  `sample_rate` logs a share of them; `flush()` and `close()` wait for what is queued.
- **POSTs that log or explain are retried safely** (K3). `predictions.create`, `create_batch`, `log_actuals` and
  `explanations.create` send an `Idempotency-Key`: one made per call (per request of up to 1,000 for `log_actuals`), or yours with `idempotency_key=` on the other three. Once the API
  has shown it honours keys, one that timed out or met a 502, 503 or 504 is sent again with the same key, and the
  API applies it once. An older API never shows that, so there such a POST is still not retried.
- `predictions.create_batch(..., on_conflict="skip")`, and `skipped` in its answer.
- `cursor`, `since` and `until` on `predictions.list` and `explanations.list` (`since` and `until` take a
  `datetime`; one without a zone is UTC). `iterate()` follows `next_cursor` when the API gives one, so a long read
  neither repeats nor skips rows while others are logged.
- `api_keys.create(..., service=True)` for a key of the workspace, and `api_keys.rotate(key_id, overlap_hours=24)`.

## 0.17.0 — 2026-11-28

For Kaimei API 1.8.0; it works with older APIs too. A call no longer holds its thread for minutes when Kaimei is slow or unreachable.

### Changed

- **Opening a connection times out after 10 seconds** (`connect_timeout`), apart from the 120 seconds a response may take (`timeout`, which now also takes an `httpx.Timeout`). One timeout covered both, so each call against an unreachable host blocked for about 8 minutes across its retries.
- **A long `Retry-After` raises at once.** When the API asks to wait more than 30 seconds (an hourly limit asks for up to an hour), the call raises `RateLimitError` with `.retry_after` instead of sleeping 30 seconds three times and then raising anyway.
- **Waits are jittered and budgeted.** Backoff is random up to its cap, so clients an outage stopped together do not retry together, and one call waits at most `max_retry_wait` (60 seconds) in all.

### Added

- `KaimeiError.request_id`, the API's `X-Request-Id` for the request, and `KaimeiError.retry_after`.

## 0.16.1 — 2026-11-27

For Kaimei API 1.7.1. Against an older API every call works as it did.

### Added

- `client.organization.update(slug="...")` gives the organization a new slug, one no other organization has.
  Owners only, and it works for a personal workspace too. Sessions and API keys keep working; anything that names
  the workspace by its old slug, such as `client.auth.switch`, must use the new one. An older API ignores `slug`,
  so the slug stays as it was.

## 0.16.0 — 2026-11-27

For Kaimei API 1.7.0, where a model's task and framework are Kaimei's to say. Against an older API every call works
as it did.

### Changed

- `framework=` that is not the framework the model object is made in is refused before anything is read or sent
  (`StructureError`, `code="framework_mismatch"`), in `client.models.upload`, `upload_structure` and
  `extract_structure`. It is checked where the object says beyond doubt (a PyTorch module, a Keras or TensorFlow
  model, an XGBoost, LightGBM or CatBoost model), and `keras` and `tensorflow` are taken for each other. Leave it
  out and it is read from the model, as before. A wrong one used to be written into the structure, and from API
  1.7.0 a model takes its structure's framework.

### Added

- Documented on `client.models.update` and `upload_structure`: from API 1.7.0 a model's `task` and `framework` are
  its structure's or built-in model's, and lock once it has logged predictions or explanations (`409 task_locked`,
  `framework_locked`); a model's `detected_from` and `locked_fields` say which, and a new version starts unlocked.

## 0.15.0 — 2026-11-27

For Kaimei API 1.6.0. Against an older API every call works as it did; the new ones say what they need below.

### Added

- `days=0` reads a model's whole history, back to its first logged prediction, in `client.models.performance`,
  `monitoring`, `population`, `alpha` and `pr_curve` (Kaimei API 1.6.0; an older API refuses it with a
  `ValidationError`).
- `client.models.pr_curve(model, days=90)`: precision against recall at every threshold for a two-class model
  whose logged predictions carry a score. `points` hold the counts and measures at each threshold;
  `pandas.DataFrame(curve.points)` makes a table. It returns `None` where the API sends no curve.
- `kaimei.threshold_for(curve, min_precision=...)` or `min_recall=...`: the point that meets one target best
  (the most recall at that precision, or the most precision at that recall). It only reads the curve; the
  model's threshold changes only when you register a new one.
- `client.models.set_performance_metric(model, "precision" | "recall" | None)`, and `performance_metric` on
  `client.models.create`: what a classifier's performance checks and alerts watch in place of AUC or accuracy.
  An older API ignores the field: `set_performance_metric` then raises `KaimeiError` saying nothing changed, and
  `create` registers the model without it.
- `kaimei.display.rows` of a performance report or insight has `average_precision`, `macro_precision` and
  `macro_recall` columns, and a performance insight's card shows precision and recall beside the number its
  check watches, as shares.
- `client.models.monitoring` reads a history other ways: `compare="window"` (each window's check reads only the
  rows logged in it), `baseline_since` / `baseline_until` (compare with a stretch of logged traffic instead of the
  reference data), `segment` with `segment_value` or `segment_low` / `segment_high` (drift within one slice of the
  traffic, on both sides), and `bins` (how finely the drawn input's shape is counted). Only what differs from the
  API's defaults is sent, so an older API answers as it did.
- `client.models.monitoring(model, detail=True)` adds `detail`: per input and window the two-sample tests (KS for a
  number, chi-square for a category) with the `alpha` one input is held to, the size of the shift (Wasserstein,
  Jensen-Shannon, mean shift), the share outside the reference and the data quality of the rows logged; the drawn
  input's quantiles and its PSI bin by bin; what the model said and how right it was per window, by the metric its
  checks watch; and how the inputs move together (rank correlations between pairs, and a reconstruction error).
  An older API leaves `detail` out.
- `client.models.alpha(model, days=120, window=20, horizons=10, entity=None, date=None, segments=None,
  factors=True)`: how well a return forecast ranked each date's universe (`GET /v1/models/{model}/alpha`): each
  date's rank IC, the ICIR, a decay check against the earlier dates and the expected IC, the IC by horizon and its
  half-life, turnover, bucket returns, which inputs and families of inputs have weakened or flipped, and the IC
  within segments. `kaimei.display.rows(alpha)` and `alpha.to_frame()` give one row per date. Against an older
  API it raises `NotFoundError`.

### Changed

- **A model's case study is now its summary.** `client.models.summary(model)` and
  `client.models.summary_markdown(model)` call `GET /v1/models/{model}/summary` (Kaimei API 1.6.0);
  against API 1.5 they raise `NotFoundError`. `client.models.case_study` and `case_study_markdown` still work,
  against 1.5 as well, and now raise a `DeprecationWarning`. Its notebook card is headed "Summary" and links
  to the dashboard's Summary tab, for `object` `model_summary` and for 1.5's `model_case_study`.

## 0.14.0 — 2026-11-27

The new model calls below need Kaimei API 1.5.0; against an older API they raise `NotFoundError`.
`explanations.compare_methods` uses only calls that already existed, and everything else works as it did.

### Added

- `client.models.reference_data(model, sample=...)` gives each sampled row's stored label beside it, as
  `sample_labels` (API 1.5.0 sends it): one entry per row of `sample`, `None` where a row was stored
  without a label. Nothing changed in the call; the method now says what it returns.
- `client.models.monitoring(model, window="day", days=30, feature=None, trailing=500, points=1500)`: a model's
  logged traffic over time, with the drift a check would have found at the end of every hour, day or week, the
  PSI chance alone gives each input in a window of that size (`levels`), and one input drawn in full against the
  reference data.
  `kaimei.display.rows(history)` and `history.to_frame()` give one row per window, with each input's PSI as a
  `drift.<input>` column.
- `client.models.population(model, days=30, limit=2000)`: a model's logged predictions one by one, with the
  fields they can be grouped by (inputs, metadata keys, what was predicted, what happened) ranked by how far each
  separates the model's answers. `kaimei.display.rows(population)` and `population.to_frame()` give one row per
  prediction with a column per field, ready for `groupby`.
- `client.models.similar(model, input=None, prediction_id=None, k=10, source="reference")`: the rows Kaimei
  already holds that are most like one case (its inputs, or a logged prediction), from the model's reference rows
  or its newest logged predictions (`source="predictions"`), nearest first, with what is known about each (a
  reference row's label; a logged prediction's answer and recorded outcome), the inputs each differs on most, and
  a `summary` that counts them and says it in a sentence (`POST /v1/models/{model}/similar`, in the same API
  release). Nothing is run and nothing is stored. `kaimei.display.rows(similar)` and `similar.to_frame()` give one
  row per case with an `input:<name>` column per input.
- `client.models.holdings(model)`: what Kaimei holds for a model and what stays with you, read from what is
  stored (`GET /v1/models/{model}/holdings`, in the same API release): who runs the model, each thing Kaimei
  could hold (weights and structure, schema, reference rows, logged predictions, outcomes, explanations, insights,
  a credential for your endpoint) with `held`, a `count`, `bytes` and a `detail`, and what crosses between your
  network and Kaimei when a prediction, an explanation or an analysis is asked for.
  `kaimei.display.rows(holdings)` and `holdings.to_frame()` give one row per item.
- `client.models.case_study(model)`: a model written up as a case study from what Kaimei already holds about
  it (`GET /v1/models/{model}/case-study`, in the same API release): a `headline`, the key `facts`, ten `sections`
  each with a `summary` built from the numbers, a `status` (`ready`, `stale` or `missing`) and the data a chart
  needs, and `gaps`, what is not on file and what would add it. Nothing is run and nothing counts against a
  limit. `client.models.case_study_markdown(model)` returns the same as a Markdown document with no HTML.
  In a notebook a case study shows as a card, and `kaimei.display.rows(study)` and `study.to_frame()` give one
  row per section.
- `client.models.compare(model, other, source="reference", limit=500)`: two models that take the same inputs, run
  on the same rows (`GET /v1/models/{model}/comparison`, in the same API release): how often they decide alike,
  the correlation and gap between their answers, each one's accuracy and AUC (or MAE and R²) where the truth is
  known, the rows they differ on most and, when both have it stored, their global importance side by side.
  `kaimei.display.rows(comparison)` and `comparison.to_frame()` give one row per row compared, with each model's
  value and decision, the `gap` and an `input:<name>` column per input. It is a read, with an hourly allowance of its own.
- `client.explanations.compare_methods(model, input, methods=None)`: one input explained once with each method
  the model lists (`explain_methods`, without `auto`), and what the methods say together. It loops
  `explanations.create`, so each method is one explanation of the month's allowance; no prediction is logged
  (`prediction_id=` attaches them all to one already in the log, `options=` goes to every call). The answer has
  the `explanations`, an `agreement` (a `sentence` that follows the numbers, such as "All three put credit_score
  first and agree on the top three.", Spearman's `rank_correlation` averaged over the pairs of methods, the input
  each puts `first`, the inputs they push `opposed` ways), `rows` (one per input any method ranks in its top
  `top=5`, with each method's attribution and rank) and `costs` (each method's `n_evals`, `latency_ms` and whether
  it is `exact`). It works with any API that has the methods; nothing new is asked of the server.
- The records these calls return show as Kaimei cards when they end a notebook cell, as an explanation does. Each
  leads with the sentence a person would say about it, then the few numbers behind it, one small picture and a
  link to the model's page in the dashboard. Like the other cards they are plain elements styled inline (so they
  keep their layout on GitHub), escape every name the API or you gave, follow `kaimei.set_display("raw")`, and
  render what they can of an older or partial record.
  - A monitoring history: the latest window's reading in words (stable, within chance, moderate or significant
    drift) with the leading input's PSI beside its own chance level, one bar per window toned by its reading with
    a line at each threshold, and the inputs ranked by peak PSI. A model with no drift reading draws its traffic.
  - A population: how many predictions, the field that separates the answers most, and that field's groups with
    their rows and the classes predicted in each as a split bar (the mean answer as a bar for a regression).
  - A comparison of two models: how many rows they decide the same way (or how far their answers correlate), the
    mean and largest gap, each model's score with the rows it is measured on, and the three rows they differ on
    most with both answers drawn on one line.
  - Similar cases: the summary sentence, then each case with a similarity bar, what is known of it (its label, or
    what was predicted and the recorded outcome) and the inputs it differs on most beside the asked values.
  - What Kaimei holds: who runs the model, then "Stays with you" beside "Held by Kaimei" with counts and sizes.
  - A comparison of explanation methods: whether they agree, their rank agreement, and each method's top three
    inputs as bars on one shared scale with its model calls, its time and whether it is exact.

### Changed

- A model report's card leads with its headline in the same type as the other cards' opening sentence.
- A record whose card cannot be drawn shows its plain representation in the cell (`<Kaimei monitoring>`) instead
  of raising there. `kaimei.display.html(record)` still raises.

- A drift insight whose score the reference data's own sampling can reach (the API's `beyond_chance: false`, after
  1.3.1) is shown as `within chance` in a notebook, and its bars are drawn without a verdict's colour. Insights
  from an older API show as before.

## 0.13.0 — 2026-11-26

Everything below needs Kaimei API 1.4.0. Against an older API these calls raise `NotFoundError`; everything else
works as it did.

### Added

- **`client.decisions`**: decision records, for the people who answer for a model's decisions.
  `retrieve(decision_id)` returns one logged decision and how the model reached it, found by the id it was logged
  under: the outcome, each input's effect with the sentence that states it, what would have changed the outcome,
  how it was computed, what a record cannot show, and a SHA-256 `fingerprint` of the stored facts.
  `explain(decision_id)` explains a decision that is already logged, as it was logged, and returns its record.
  `list(model=, q=, explained=)` and `iterate()` find decisions; `pdf(decision_id)` returns the record as a PDF
  and `save_pdf(decision_id, path)` writes it. An id keeps its slashes in the address; everything else is escaped.
- **A decision record shows as a card in a notebook**, with the API's own sentences, and `to_frame()` gives one
  row per input's effect. A page of decisions shows as a table. A text model's record shows the text token by token,
  each token on the colour of its effect; a picture's record says where the model looked, and its PDF
  (`decisions.save_pdf`) holds the picture with the evidence drawn over it.
- **`client.models.evidence(model)`** returns what Kaimei holds for a model against the requirements its guides
  cover, requirement by requirement, with what would add the evidence that is missing. **`client.models.report`**
  returns the model documentation report as data, `report_pdf` as a PDF and `save_report_pdf` writes it. Both show
  as cards in a notebook, and `to_frame()` gives one row per requirement, or per finding.
- **`client.decisions.record_policy(decision_id, outcome=, rules=)`** records what was finally decided and the
  rules applied outside the model (a cut-off, an overlay rule, a person's review); `remove_policy` removes it. A
  decision record gains `policy` (the outcome and each rule in a sentence, as recorded), `holds` and `history`,
  and its card shows them. `record.explanation.reference.digest` is a SHA-256 of the reference rows an explanation
  of a table was drawn from.
- **`client.retention`**: `retrieve()` returns the retention schedule model by model, with what is due and what
  is held; `set(keep_days)`, `set_for_model(model, keep_days)` and `clear_for_model(model)` change it;
  `run(dry_run=)` applies it now or says what it would delete. `place_hold(decision= or model=, reason=, matter=)`
  keeps records whatever the schedule says, `holds()` lists them and `release_hold(id)` releases one.
- **`client.decisions.delete(decision_id, reason=)`** deletes a logged decision with its explanations, and
  **`client.explanations.delete(id)`** one explanation. Both are refused while a hold covers the record.
- **`client.audit_log`**: `list(action=, actor=, target_type=, target_id=, model=, since=, until=)` and
  `iterate()` read who did what in the organization; `csv()` and `save_csv(path)` export it. A page of entries
  shows as a table, and `to_frame()` gives one row per entry.
- **`client.reason_tables`**: the approved wording for why a model decided against someone. `save_draft(model,
  adverse_outcome=, entries=, never_state=)` creates or replaces a model's draft, `approve(table_id)` puts it in
  force (a signed-in reviewer, admin or owner), `in_force(model)` and `draft(model)` read them, `list` gives every
  version, and `discard` deletes a draft. A decision record's `reasons` holds the draft reasons drawn with the
  version in force when the decision was made; `decisions.retrieve(id, reason_table="draft")` previews a draft's
  wording on a real decision. Both show as cards in a notebook.
- **The `reviewer` role** can be given in `organization.invite` and `organization.update_member`: it reads
  everything, can call `decisions.explain`, and drafts and approves reason tables; nothing else that writes.

## 0.12.0 — 2026-11-25

What is new needs Kaimei API 1.3.0, which adds model graphs (structures of `family: "graph"`), tensors of whole
numbers, tokenizers, generation and agents: deploy the API first. The calls 0.11.0 had work as they did, against
API 1.1.0 or 1.2.0, with these differences:

- With `onnx` installed (and `skl2onnx`, for scikit-learn), `via="auto"` reads a model Kaimei's own readers refuse
  or only draw, and a PyTorch module they cannot call, as a graph, which those APIs refuse. Nothing is made on
  the API: `models.upload` then uploads the model as Kaimei's own readers read it, as 0.11.0 did (refused, or
  drawn and not run), with a warning that API 1.3.0 runs it. `via="onnx"`, an ONNX model given directly,
  `models.upload_structure`, and an upload described with `inputs`, `output`, `tokenizer` or `mask_layout` (which
  only a graph is read with) raise an error that names API 1.3.0 instead. So does an upload whose task, feature
  types or agent those APIs do not know, where the API's own validation error would have been raised.
- `upload_tensors` sends an array of whole numbers or flags in its own type (`i64`, `bool` and the like), which
  those APIs refuse with an error that names API 1.3.0. `dtype="f32"` sends it as 0.11.0 did.
- `on_unsupported="error"` refuses every reading Kaimei would only draw, on every route: also a network whose
  reading does not give the model's own outputs (a module that branches on its input, say), a classifier whose
  class Kaimei would report differently from its own `predict()`, and a summary of feature importances, which
  0.11.0 returned. `weights="summary"` is not refused for it. `models.upload(on_unsupported="error")` also refuses
  a model the API says it only draws: it deletes the model again before raising, and says so.
- Reading a PyTorch module with Kaimei's own readers (`via="auto"` or `"native"`) leaves each of its parts in its
  own training mode. 0.11.0 left the module in eval mode.
- With `weights="summary"`, the upload's warning says that no weights were sent and that an agent can run the
  model; it said the model was stored as a sketch or feature-importance summary.

### Added

- **Kaimei works out what a model is.** The task from `labels=`, a single sigmoid, or a Hugging Face model's class and
  config (classifiers with their `id2label`, multi-label ones, language models, encoder-decoders, segmenters,
  detectors, pooled encoders as embeddings); every input a feature of its own (texts with their masks by name, ids as
  integer columns ranged by their embedding tables, single numbers as columns, long runs and recordings as tensors or
  `audio`); a Hugging Face language model's cache turned off for its export; a diffusers pipeline's scheduler as its
  `sampler`. An example input the features cannot give back is refused (`param="inputs"`), and so are labels of the
  wrong count on the ONNX route. A scikit-learn classifier fitted on a table of yes-or-no answers (a
  `OneVsRestClassifier`, an `MLPClassifier`, a `RidgeClassifier`, alone or at the end of a pipeline) is a
  `multilabel_classification`, each label's probability as the model gives it (a ridge classifier's scores each
  through a sigmoid); a classifier with several outputs of its own (a `MultiOutputClassifier`, a forest or a k-NN
  whose `classes_` is a list) is refused with that reason. A `task=` that contradicts the model
  (`"multiclass_classification"` for a multi-label classifier) is refused on every route, saying what to pass.
- **More frameworks.** TensorFlow SavedModels and `.tflite` files (tf2onnx), JAX and Flax NNX (jax2onnx), `.gguf` files
  (opened by transformers), and Keras 3 models with recurrent layers (through `tf.function`). A JAX model is
  converted for one row, whatever the number of rows of `sample`, and a Keras model with several outputs is checked
  on the output `output=` picks.
- **Pipelines read exactly.** scikit-learn bag-of-words text pipelines, and pipelines that start with a
  `ColumnTransformer` (or an encoder straight into the model), are read with their preprocessing as part of the
  model, so the features are the text or the table's own columns.
  - **Bag of words.** `TfidfVectorizer`, or `CountVectorizer` and `TfidfTransformer`, then a model: a linear model
    or a naive Bayes is scored with its own coefficients, and any other model after the counts (a forest, an SVM,
    a linear `SVC`, a model made sparse with `sparsify()`), with steps between the counts and it (`TruncatedSVD`,
    `SelectKBest`, a scaler), is converted by `skl2onnx`, joined on and checked. `use_idf=False`, sub-linear
    scaling, norms, bigrams with stop words and a vocabulary of your own are followed. Texts (`X=`) may be a list,
    a pandas Series, a NumPy array or a table of one column, and are in the check as you wrote them.
  - **A bag of words is never read for the start of a text.** It counts every word, so the pipeline is read for
    4,096 tokens (`text_pipelines.DEFAULT_TEXT_TOKENS`), or twice the longest text given up to the API's 32,768, or
    `max_length=`, and its feature says `"longer": "refuse"`: Kaimei API 1.3.0 refuses a longer text with an error
    instead of cutting it. The summary says so.
  - **What is refused, with the reason:** a vectorizer with `strip_accents="ascii"` (it also deletes every
    character that is not ASCII, which Kaimei's word tokenizer keeps; refit with `"unicode"`), a character
    analyzer, a token pattern other than scikit-learn's default, a `HashingVectorizer` (it keeps no vocabulary), a
    vocabulary word longer than 256 characters, a pipeline whose last step is not a model, and any pipeline whose
    words Kaimei's tokenizer would find differently from the vectorizer on your texts and Kaimei's sample texts.
  - **Tables.** A `ColumnTransformer` of one-hot or ordinal encoders, scalers and `SimpleImputer`s, each kind of
    column in a `Pipeline` of its own or not, in front of any model the ONNX route reads. A column an encoder reads
    becomes a `categorical` feature with the encoder's categories (numbers and flags named by their text, `"3"`,
    `"True"`); infrequent categories (`min_frequency`, `max_categories`) and `drop` come out as scikit-learn groups
    and drops them. Columns may be chosen by name, position, a boolean mask or a slice. A missing value is sent as
    `null`: the model is given what the imputer fills in, the feature's `baseline`. Transformer weights,
    `MinMaxScaler(clip=True)`, scalers after an encoder and a transformer as the remainder are followed. A part
    Kaimei does not write down (`KBinsDiscretizer`, `PolynomialFeatures`, a `FunctionTransformer` of your own) is
    refused by name when columns are chosen by name, and converted whole by `skl2onnx` when they are chosen by
    position, as is a column read by two parts or `SimpleImputer(add_indicator=True)`.
  - **Numbers far from zero.** The columns are computed in double precision, as scikit-learn computes them, the
    pipeline is asked about your rows as the doubles they are, and made-up rows of the check are drawn from the
    range of the fitted data. The model after the columns is read in single precision only when that gives the
    pipeline's numbers on those rows, else in double (`metadata.model_precision`).
  - `feature_names=` names the columns of a pipeline fitted on an array (one name for each column of the array). Its
    structure says which column each feature is read from (`metadata.table_columns`), and `models.upload` stores
    reference rows from an array under the right features.
- **Tasks:** `multilabel_classification`, `object_detection` (`output={"boxes", "scores", ...}`), `segmentation`,
  `clustering` and `sequence_to_sequence`. `upload(sampler=...)`; `generate(seeds=..., draw=...)`.
- **A segmentation model's class axis is read off its graph.** The scores are followed back from the output to the
  step that makes the classes (a convolution's channels, a linear layer's last axis) through every step that keeps
  the axis where it is or moves it knowably: anything worked out value by value (a log-softmax, a skip sum, a
  scale, a clip), a resize, a pad, a crop, a transpose, a squeeze, an unsqueeze, and a reshape that leaves the axis
  whole. An argmax anywhere on the way makes the output class numbers, whatever follows it (a cast). When no step
  says, the labels do (the one axis as long as `labels`), and then the shape (of the three axes after the row axis,
  the one whose size differs from two equal others). Only an output none of these settles is refused, saying to
  pass `mask_layout="chw"` (class scores, then height and width), `"hwc"` (height, width, then class scores) or
  `"indices"` (a class number for each pixel), a new argument of `models.upload`, `models.upload_structure` and
  `extract_structure`. An output whose classes the graph puts where no mask keeps them (between the height and the
  width, or folded into another axis by a reshape that is not undone) is refused with that reason. A model with
  several outputs is read without `output=`: of the outputs that can hold a mask, the one whose height and width
  are the input picture's comes first, then one at a whole fraction or multiple of it, then the rest; among equals,
  floats come before whole numbers, then the file's order (torchvision's FCN and DeepLab give `out` and `aux`; the
  scores of each class for each of a hundred queries are not taken for the mask because they come first; a
  fraction of the picture is the same fraction down and across, so a hundred boxes are not taken for one either).
  A conversion from Keras, a TensorFlow file or JAX, which compares the library's own answer, reads the first
  output that can hold a mask. One class picked out of several with its axis dropped (a slice or a split to one
  class and a squeeze, or a `Gather` of one place, `x[:, 1]`) is one score for each pixel, read `chw`: its
  probability is cut at one half, and its raw score, which says nothing of where that class beats the others, is
  refused naming `threshold` and read where `threshold=` says. A height and a width of floats that no step explains is
  never taken for class numbers because one row's values are whole: every check row is asked, and floats that are
  whole on all of them are refused, naming `mask_layout`.
- **A segmentation of one score for each pixel is cut where the model's own probability is one half.** A model
  that ends in a sigmoid gives probabilities, cut at 0.5; one that gives raw scores (no sigmoid in the file, as
  most U-Nets are exported) is cut at 0, which is where a sigmoid would make them one half. Kaimei reads which it
  is off the graph: back from the output through the steps that only move scores (a resize, a transpose, a
  squeeze, a slice, a pooling), a sigmoid or a softmax means probabilities, and a convolution, a linear layer, a
  normalisation or a sum of those means raw scores; after any other step the model's own values on its check rows
  say. The structure's head carries the cut (`head.threshold`) and what the scores were taken for
  (`head.score_kind`), and the model's summary on Kaimei says it. The same scores give the same mask in every form
  a file writes them (`1 x 1 x H x W`, `1 x H x W`, `H x W x 1` and `H x W`), a score exactly at the cut being the
  foreground; a height and a width of whole numbers is a class number for each pixel. The scores of a model that ends
  in `squeeze(0)` as PyTorch writes it when the rows are left open are followed through that branch, so `C x H x W`
  and `H x W x C` outputs of pictures that are not square are read. Scores that are never negative and go above 1
  are neither raw scores nor probabilities, and the model is refused, naming `threshold`, with the range seen; a
  final product or quotient with a constant above nought moves the cut with it (a sigmoid times 255 is cut at
  127.5, with no `score_kind`). A constant added before a clip or a scale (a hard sigmoid written out,
  `relu6(x + 3) / 6`) leaves the cut to the model's own values. One column picked from a two-class classifier of
  an ONNX file is read as a margin only where the classifier gives margins (a linear model or a support vector
  machine without probabilities of its own); a column that is already a probability is read as the number it is.
- `threshold=` on `models.upload`, `models.upload_structure`, `extract_structure`, `graphs.from_onnx` and
  `graphs.via_onnx` (and `kaimei.onnx_graph.import_onnx`) says where the one score for each pixel of a segmentation
  is cut, in the model's own numbers: a pixel is the foreground at that score or more. Left out, it is found from the
  model, as above. It is refused, with `param="threshold"`, for a mask of several classes or of class numbers, for
  any other task, and when it is not a finite number (it settles a height and a width of whole-valued floats as
  one score for each pixel); `via="native"` refuses it as it refuses every argument only a
  conversion reads. It is the mask's `head.threshold`, not a classifier's: the class threshold a yes-or-no model is
  registered with stays `outputs={"threshold": ...}`.
- `task="segmentation"` and `task="object_detection"` send a PyTorch or Keras model through the conversion on
  `via="auto"`, with `input_shape` alone as with a `sample`: Kaimei's own readers read class scores and numbers,
  and a mask or boxes is read by a head only the conversion writes. `via="native"` refuses such a task, naming it.
- **Examples for text and image models** are in `examples/`: a scikit-learn text classifier
  (`text_sentiment.py`) and a small PyTorch segmenter (`image_segmentation.py`), each as a script and a
  notebook, from training to an upload, a prediction and an explanation or a mask.
- **Plans.** The Kaimei API limits by plan how many models your own agent runs and how many numbers one model
  graph keeps on Kaimei (`403 quota_exceeded`); every plan has every feature. `weights="summary"` sends a
  model's tensors as shapes, which are not counted.
- **The ONNX route, made stricter.** A model that draws at random, at its top level, in a branch or a loop or in a
  function the file defines, is checked against its seeded reading, not the unseeded original, so it is run, not
  drawn; its structure says what the check compares (`metadata["compared_with_original"]` is `false`, and
  `checked_against` ends ", with fixed seeds"). A NumPy sample is given to a PyTorch module in the module's own float
  type, on its device, and so are the numbers `preprocess=` normalizes with; converting a module leaves torch's
  random generators as they were. `on_unsupported="error"` refuses a graph that would only be drawn, and an upload
  the API says it only draws. On every route, a wrong `sample`, `inputs`, `output`, `tokenizer`, `labels` or
  `max_length` is an error that names the argument (`StructureError.param`), not a quiet fallback: a sample the
  model cannot be called with, an `inputs=` name the model does not have, a picture layout for an input that is not
  a picture, an output it does not give, a tokenizer for a model that takes no token ids, labels that are not a
  list of names (a classifier that gives one value for a row needs two, negative then positive), `feature_names`
  that do not fit the model on the conversion route. `inputs`, `tokenizer`, `mask_layout` and an `output` other
  than a module's first are read only from a model converted to ONNX: with any of
  them `via="auto"` converts the model first and refuses it when the conversion cannot be used, and `via="native"`
  refuses them. A conversion is never checked against itself: when nothing says which of a file's outputs is the
  library's answer, the reading is drawn. A scikit-learn tree fitted on rows with missing values, which `skl2onnx`
  never returns from converting, is refused before conversion wherever it sits in the model (inside a calibration,
  behind a target transform, in a stack or a vote); Kaimei's own readers read such trees. A Keras model that is not
  a table or a picture goes through ONNX instead of being refused for want of `feature_names` (without `tf2onnx`,
  or when its conversion cannot be used, it is uploaded as Kaimei's own readers draw it, as 0.11.0 uploaded it, with
  a warning that says why), and the warning for a model that is drawn gives the conversion's own reason, and what
  to pass.
- **Any model, through ONNX.** A model Kaimei has no reader of its own for (a recurrent network, a transformer, a
  model with several inputs, most scikit-learn estimators) is converted to ONNX in memory, on your machine, and
  uploaded as a graph of ONNX operators that the API runs. `models.upload`, `models.upload_structure` and
  `extract_structure` take `via="auto" | "native" | "onnx"` to pick the route, `sample=` (an example input),
  `inputs=` (what an input is), `output=` (which output is the prediction) and `labels=`. An ONNX model itself
  (a `.onnx` path, its bytes or an `onnx.ModelProto`) can be given in place of the estimator, and is read as a
  graph whatever `via` says; one that defines its own functions is read too (they are expanded with
  `onnx.inliner`, and an `onnx` package too old to have it is refused, saying to install a newer one). `task` may
  also be `text_generation`, `generation` or `embedding`. `labels=` takes a list, a tuple, a NumPy array or a pandas
  Index (`labels=encoder.classes_`) or a generator, which is read once and kept; `inputs=` names inputs of the model as converted (for a module whose `forward`
  takes more values than it names, `input_0`, `input_1`, ...); and `sample=` for a scikit-learn pipeline whose
  `ColumnTransformer` picks its columns by name is a table that holds those columns. `upload(model, X=frame)` with a
  frame of another width than the model was fitted on says so of `X` (`param="X"`), not of a `feature_names` the
  caller never gave.
- **An encoder-decoder kept as an ONNX file is read with its decoder's input hinted `{"generated": True}`.**
  `from_onnx(file, inputs={"decoder_input_ids": {"generated": True}})` (and `import_onnx`) writes a feature of token
  ids marked `generated` with the decoder's first token as its `baseline`, the input bound to that feature's ids
  (`{"feature": "decoder", "part": "ids", "pad_id": 0}`), the structure's `decoder` (`feature`, `start_token`,
  `eos_token`, `pad_token`, `max_length`), and the task `sequence_to_sequence`. The hint may also say `feature` (the
  feature's name, `decoder` by default), `pad_id` (what fills the input after the last token written, 0 by default;
  `None` is the same as leaving it out), `start_token` (the first id of the input's sample when one is given, else
  the padding token) and `eos_token`. The decoder's mask, positions or length that come with the ids by name
  (`decoder_attention_mask` beside `decoder_input_ids`) are bound to the same feature unless they have a hint of
  their own. A hint that cannot be written that way is refused, naming `inputs`: an input that does not hold whole
  numbers, two inputs marked generated, a task other than `sequence_to_sequence`, a hint that also says `value`,
  `zeros`, `features`, `layout` or a `part` other than `ids`, a `pad_id`, `start_token` or `eos_token` that is not a
  token id, a `feature` that is not a name or that another input reads, a sample that starts with something that is
  not a token id, and an input the model's output does not depend on. The importer's own check holds the model's
  scores at the last token the decoder's feature has in each row, which is where the API reads them.
- A classical classifier written without a ZipMap is read as its ZipMap file is: its classes are found behind a
  cast, in `classlabels_ints`, in the one column of a two-class linear SVM, and in the table a plain-step model's
  own label is looked up in at the argmax of its scores.
- Kernel models (SVC, SVR, NuSVC, and the wrappers around them) uploaded without rows are placed by their support
  vectors: far from zero they are read in double precision, or drawn when the converted model does not give the
  model's numbers there (ONNX keeps support vectors in single precision), and not called exact.
- **A classifier is exact only when its class is the model's own.** Besides its scores, the class Kaimei reports for
  a row is compared with the model's own `predict` on every row of the check, by the rule the API reports a class
  with. Where they differ, the reading that agrees is used: a `TunedThresholdClassifierCV` or
  `FixedThresholdClassifier` is uploaded with its own decision threshold (`outputs.threshold`, in the units Kaimei
  reports, and `outputs.positive_label` when its positive class is the first one), and a classifier whose `predict`
  goes by its scores where its probabilities tie (`SGDClassifier(loss="modified_huber")` of three classes or more,
  one-vs-rest wrappers of it) is read by its `decision_function`. When no reading agrees on every row, the model is
  uploaded drawn, not run, and its summary says on how many rows the class differs and why
  (`on_unsupported="error"` refuses it). Kaimei's own readers answer to the same rule, and so do scikit-learn
  pipelines and an ONNX file that gives its own label beside its probabilities. A model's own threshold
  (`TunedThresholdClassifierCV`, `FixedThresholdClassifier`) travels in its structure, and the API registers it
  under the model's own class names. `models.upload` sends in `outputs` only what the caller said, and
  `models.upload_structure` does not write a threshold to the model; both read the registered decision back and
  warn when it is not the model's own, naming the `client.models.update(...)` call that registers it. A
  `threshold` or `positive_label` passed in `outputs=` is the caller's own decision: it replaces the model's, is
  sent as it is, and warns with the number of checked rows on which it gives another class than `predict`. A
  decision registered by the customer is kept; a structure uploaded to an existing model changes the registered
  decision only when it was the default or the previous structure's.
- **An SVC or NuSVC says how its class is chosen.** With `probability=True` it is read by its probabilities when the
  most probable class of `predict_proba` is the class `predict()` gives on every row of the check; scikit-learn
  documents that the two can differ on other rows, so the upload warns and the structure says so in
  `metadata["predicted_class"]`. Where a check row disagrees, it is read by its `decision_function` instead, whose
  class is the model's own, and runs: on its own, behind a one-vs-rest wrapper and behind a table pipeline. Of more
  than two classes and read by its scores, Kaimei's class is the highest one-vs-rest score, where `predict()` counts
  one-vs-one votes and can differ where votes tie: the note and the warning say so, a model whose check holds a
  tie its scores settle another way is drawn, not run, and `break_ties=True` on the model makes the two agree. With
  `decision_function_shape="ovo"` and more than two classes its scores are for pairs of classes, not classes: it is
  refused, saying to set `decision_function_shape="ovr"` (which needs no refit).
- **A scikit-learn model read through ONNX is computed in the precision that gives its numbers.** Its check holds
  your rows as the doubles they are, and rows made up where the model's data lies (its first scaler's statistics,
  your rows, the points a nearest-neighbours or naive Bayes model keeps), not around zero. Single precision is kept
  only when it gives the model's numbers on those rows; otherwise the graph is in double precision
  (`metadata.model_precision`). Where nothing says where a column's values lie, a model that tells doubles apart is
  computed in doubles (a tree is not: scikit-learn rounds a tree's inputs itself), and the summary says to give
  rows of the table.
- The conversion is made by the framework's own converter: `torch.onnx.export` for a `torch.nn.Module`,
  `skl2onnx` for a scikit-learn estimator or pipeline, `tf2onnx` for Keras (the Keras route was not run for this
  release: TensorFlow was not installed where it was tested). `pip install "kaimei[onnx]"` installs `onnx`.
- The rows sent with a graph for the API to check itself on hold the outputs of the original library, not of
  the conversion. A conversion that differs from the library by more than 1e-4 of its outputs' size is marked
  `approximate`: drawn, not run. The conversion is compared on ONNX's own evaluator when ONNX Runtime has no kernel
  for one of its steps (a double-precision LSTM), and only then.
- **Text.** `tokenizer=` makes a token input a text feature. A Kaimei description (`char`, `word`, `wordpiece`,
  `bpe`), a Hugging Face WordPiece tokenizer (BERT) and a byte-level BPE tokenizer (GPT-2, RoBERTa) are written
  down as JSON and compared with the original on the sample texts of `kaimei.text.SAMPLE_TEXTS`:
  `kaimei.text.tokenizer_spec`. Any other
  tokenizer (SentencePiece, tiktoken, your own), and one that fails the comparison, is uploaded as its vocabulary
  alone (`"type": "pieces"`), with a warning: Kaimei names its tokens, and text is split by the model's agent.
- Special and added tokens written in a text (`[SEP]`, `<|endoftext|>`, tokens added to a tokenizer) are matched
  as Hugging Face matches them, and `_` and a final sigma are split and lowercased as Hugging Face does. These
  cases are among the sample texts the comparison uses, so a tokenizer that still differs on them is uploaded as
  `pieces`, with a warning. So are runs of 260 to 400 bytes with no break (Chinese and Japanese without
  punctuation, a long word, a long number, a run of symbols).
- **Words of any length are split as Hugging Face splits them.** Byte-pair merges are made as Hugging Face makes
  them, one at a time, lowest rank and leftmost first (a merge listed twice takes the rank of its last listing), so
  a run of more than 256 bytes with no break is split as the original splits it. Hugging Face's BPE options are
  followed: a character the vocabulary lacks is left out before merging, or is the unknown token (one for a run of
  them with `fuse_unk`), or its bytes with `byte_fallback`, and `ignore_merges` takes a word the vocabulary holds
  whole. A token added with `add_tokens` that a WordPiece vocabulary does not hold is only matched whole in a
  text, never as a piece of a word, and a tokenizer whose `max_input_chars_per_word` is above 256 splits longer
  words as it says. Tokenizers with these options are run by Kaimei, not uploaded as `pieces`. A tokenizer with two
  added tokens that are one text once normalized (`newtoken` and `NewToken` with an uncased normalizer) is
  uploaded as `pieces`, with a warning: Hugging Face takes one or the other from one run to the next. A byte-pair
  description whose merges name a piece its vocabulary lacks is refused when it is built, naming the piece, as
  Hugging Face refuses it.
- `max_length=` on `models.upload`, `models.upload_structure`, `extract_structure`, `graphs.via_onnx` and
  `graphs.from_onnx`: how many tokens a model that reads text is uploaded for. A graph's shapes are fixed, so
  without it the length of `sample` is the most tokens the model is ever given; a language model uploaded that
  way warns, because its prompt and what it writes share them. `max_length=` and `output=` take any whole number,
  NumPy's included.
- `models.generate` runs a language model's loop (or a model that draws), `models.tokenize` splits text or names
  token ids, `models.parameter_view` returns a picture of one tensor, and `models.agent_status` says whether a
  model's agent is connected.
- `models.generate(seeds=[...])` draws a model that answers in one pass once for each of up to 16 seeds, returned as
  `variations`, and `draw=[...]` names tensor or sequence features to draw from the seed although they have a
  baseline. `models.activations(channel_start=...)` sends the maps from that channel on, in their own order,
  `channels` at a time: how every head of an attention layer is read. Each is sent only when given.
- **Agents.** `kaimei.sweep_agent` runs a model where it lives: `serve(client, model, predict=...)` connects out to the
  API, waits for work and answers it. `predict_with(estimator)` makes the function for a scikit-learn-style
  estimator or a `torch.nn.Module`. With `module=` (PyTorch, forward hooks) or `onnx=` (the model's ONNX file,
  run with ONNX Runtime; `providers=` picks a GPU) the agent also answers trace and activations requests for a
  structure uploaded with `weights="summary"`. With `tokenizer=` it splits text for a model whose tokenizer
  Kaimei cannot run. From a shell: `python -m kaimei.agent --model ... --predict package.module:function`, or
  `--onnx model.onnx`. An agent answers an activations request the way the API does: the maps of a stage
  strongest first, or in their own order from `channel_start` (how the heads of an attention layer are asked
  for), up to 64 of them, and the heads of an attention layer ranked by their `focus`.
- An agent given an ONNX file, for a model with no structure on Kaimei, reads the prediction where the importer
  does: the first output of floats, and what a scikit-learn classifier gives beside its class (its probabilities,
  or its scores) in the tensor its `ZipMap` is made from, never its class label. A file none of whose outputs
  holds scores is refused, saying so. A converted classifier's probabilities are sent as they are. One without
  probabilities (an SVC, an `SGDClassifier`, a perceptron) gives scores, which are sent so that Kaimei reads from
  them the class the model predicts: one margin for two classes (its `decision_function`, positive for its second
  class), the scores for more, or the class itself where the scores do not give it (an SVC of three classes or more
  decides by votes, which can tie). What a file's numbers are is read from the steps that made them (a softmax or
  a sigmoid, a classifier's own transform, an SVC's probability model), not from its `ZipMap`.
- **An agent sends what a model computes, never the model.** The structure that names a model's steps comes from
  Kaimei, and an agent does not take its word for what a step is. A step is sent only where its values are
  computed from the row: a weight, a constant, and what is worked out from those alone (or from an input's shape
  alone, like the embedding of each position; or from an input that is given the same value for every row, like a
  text's segment ids) are the model's own numbers and are left out, whatever step the structure says they are.
  With `onnx=` that is read off the file's graph; with `module=` the run is followed one operation at a time
  (PyTorch 1.13 or later; before that, what the modules' hooks can tell). A prediction is read the same way: an
  output of a file that holds the model's own numbers is passed over for the first output of floats that is
  computed from the row. A step's values are laid out only as its tensor is: the shape the structure gives must be
  the tensor's own, and the order of its axes a true order of them. A step that is kept back is named, with the
  reason, under `withheld` in the answer to a trace or an activations job (at most 64 of them), and once in the
  agent's log; the job is answered all the same.
  A tensor a PyTorch module keeps as a plain attribute (not a parameter, not a buffer; itself, or in a list, tuple or
  dict that is the attribute) is the model's own from the start of every look, so a step that gives it, a part of
  it, or something computed from it alone is withheld at every look and not only at the look that made it; what the
  module is called with for the row is never taken for the model's own. A tensor kept deeper than that (in a module
  that is not registered, in a closure or a global, or in another kind of object) is not recognised unless the run
  computes it from parameters, buffers or such attributes, and before PyTorch 1.13 a tensor a module computes from
  its weights while called with the input is sent at the look that makes it.
- An agent started with the structure that was uploaded (`structure=`) goes by that structure: it says nothing of a
  step it does not hold, reads a file's steps from the tensors it names, and reads the prediction where its own
  head does, whichever step the structure on Kaimei points at.
- An agent leaves a PyTorch module as it found it: each part in its own training mode (a frozen backbone stays
  frozen), and no hook behind after a job that fails. `predict_with` gives a scikit-learn estimator fitted on
  named columns each where it was fitted to find it, whatever order `feature_names` names them in. An agent
  started with the uploaded structure feeds an input its fixed value; one a summary upload kept at home is refused
  with what to do (`weights="full"`, or `inputs={name: lambda row: ...}`, the input named as the model file names
  it). `Agent(inputs=...)` beside `structure=` feeds each input it names as it says and every other input as the
  structure says; a name in `inputs=` that is not an input of the model's file is a `ValueError` when the agent is
  made, which lists the inputs there are, and the structure's own name for one (`in.state`) is answered with the name
  that was meant (`state`).
- **An agent runs an encoder-decoder.** A `sequence_to_sequence` model's prediction is the scores of the next token,
  read after the last token its decoder has written so far (the feature marked `generated`, which Kaimei sends with
  every row and which starts as the decoder's first token). With `onnx=`, the inputs the file names for its decoder
  (`decoder_input_ids`, `decoder_attention_mask`) read that feature without being told, and an agent started with
  `structure=` feeds them the same way, also where the structure describes the input as `{"generated": true}`.
  `POST /generate` then writes through the agent as it does on Kaimei. Without `structure=`, with several text
  features (an encoder-decoder's two), whole-number inputs are bound by themselves only when `decoder` in a name
  sends it to the feature marked `generated` and every other name to the one text given, and each text's token ids
  are read by exactly one input (`input_ids`, `attention_mask`, `decoder_input_ids`, `decoder_attention_mask`);
  any other naming (`src` and `tgt`, two inputs for one text, one input for two texts) is refused, saying to give
  `inputs={...}`. A model whose only text feature is the one marked `generated` is bound whatever its input is
  called. A model on Kaimei without such a feature is refused with the reason, for each job. With `module=`, give
  `prepare=` a function from a row (`row["text"]`, `row["decoder"]`) to the module's arguments.
- An ONNX file whose nodes list inputs left out at their end under empty names (an opset-20 `DFT`), at its top
  level, in a branch, in a loop's body or in a function of its own, is read and run without them, which means the
  same: ONNX Runtime 1.32 stops the process on some such nodes.
- An agent says what its model's own output is (`"link"` in its answer), so a model with no structure on Kaimei
  is not squashed twice: `"none"` for probabilities (a module or file that ends in a softmax or a sigmoid, a
  converted classifier's probabilities, `predict_with` around `predict_proba`), `"softmax"` for a log-softmax. A
  module is read with `torch.fx`, or by which of its modules gave the output; a file by the node that makes the
  prediction; where neither says, by whether its rows are probabilities. Scores say nothing, and Kaimei reads
  them through a softmax or a sigmoid.
- A look inside a large model through `onnx=` reads its steps in several runs, and keeps a session of ONNX
  Runtime for each so the next look makes none of them again, as `session_memory=` allows
  (`Agent(session_memory=...)` in bytes, `python -m kaimei.agent --session-memory MIB`; 2 GiB unless said; a
  session holds about three copies of the weights). A look larger than the memory makes again only the sessions
  that do not fit, and the session that gives a prediction is always kept. Those sessions do without ONNX
  Runtime's memory arena, so each keeps its weights and not what its last run took. A run reads at most 256 tensors
  and 16,777,216 values (`kaimei.agent.FETCH_STEPS`, `FETCH_VALUES`), counted by what the file says each tensor
  holds (its declared shape with the row's sizes, a shape asked for in a run of its own where the file does not
  say, and what it was found to hold once read), never by the size the structure on Kaimei gives a step, and a
  tensor that several steps name is read once. A run's values are made into the frames or stages that are sent and
  let go before the next run, so a look inside a large model takes the memory of one run.
- An answer larger than the API takes (4,000,000 values or 128 MiB of JSON) is not sent: the job fails, saying how
  large it was. An answer the API refuses for any other reason than its job being gone, or that is lost on the
  way, is followed by a short failure, so whoever asked is told why rather than waiting out the timeout. Nothing
  a job does ends an agent: an answer that cannot be written as JSON is followed by a short failure too, a failure
  that cannot be sent either is said in the log, and the agent goes on to the next job. A step's statistics are
  numbers whatever its values: a length or a sum too large for a float is sent as the largest float there is.
  What cannot be written as JSON is said for what it is: "Infinity can't be sent" only for a number that is not
  finite; text that holds half of a surrogate pair is said to hold a character that cannot be written as UTF-8,
  with the character and what comes just before it; a list or a dict that holds itself is said to.
- `python -m kaimei.agent` stops on SIGTERM as on Ctrl+C and closes its session, so a stopped container leaves no
  session for jobs to be queued to.
- An agent holds a request for work open for less than the client's own timeout (7.5 seconds for
  `Kaimei(timeout=10)`), and pauses to the end of a second after one that comes back empty sooner (`wait=0`). An
  agent whose session the API has lost opens another at once the first time, and after a growing pause (1, 2, 4
  seconds and so on, up to 30) when the new one is lost too.
- `save_onnx=` on `models.upload` and `models.upload_structure` writes the converted ONNX model to a path, for
  the model's agent to run. `Extraction.onnx` holds the same bytes, and `graphs.to_onnx` converts a model again.
  The file is written only once the structure read from it is the model's: not when an older API refuses the
  graph and the model is uploaded as Kaimei's own readers read it (the warning says no file was written), not when
  `on_unsupported="error"` deletes the model, and not when `upload_structure` is refused. A path that cannot be
  written (a folder that is not there) is refused before anything is uploaded, with `param="save_onnx"`; a file that
  exists and can be written is accepted whatever its folder allows; a write
  that fails after the upload is a warning that names the model, whose id is returned.
- `weights="summary"` works for graphs, and sends what it always has: shapes and statistics, and no learned
  number however few (a bias, a class's mean, a converted classifier's coefficients). A graph keeps only the
  whole numbers its shapes are worked out from (shapes, axes, indices), the scales of a resize, and its
  operators' single settings (an epsilon, a slope). A float value an input is always given
  (`inputs={name: {"value": array}}`) is sent as its shape too, and the reading is drawn. Statistics are
  computed in pieces, without a double-precision copy of a tensor. The API no longer limits the size of a
  tensor or the number of parameters of a model sent this way.
- `weights="pictures"` is a summary that also sends a small picture of each float tensor of 256 values or more
  (`view`: at most 64 by 64 cells, the strongest value of each block, at 8 bits), which the dashboard draws
  where the weights would be. It is asked for, never the default: a tensor of 64 by 64 values or fewer is all
  there in its picture. A tensor is pictured as a matrix, its first axis down and the rest across, with leading
  axes of one left out (a recurrent layer's `(1, 4 × units, inputs)` weights are `4 × units` rows), as the API
  draws one it holds.
- Binary tensors upload in their own number type (`f16`, `f32`, `f64`, `i8`, `i16`, `i32`, `i64`, `u8`,
  `bool`); `upload_tensors(dtype=...)` still sets one for all.

### Changed

- `pip install "kaimei[onnx]"` also installs `onnxscript` (0.7.2 or later), which PyTorch's newer exporter needs:
  Hugging Face language models and encoders only convert through it. It needs `onnx` 1.17 or later, which the
  extra now asks for.
- Estimators that were refused (`SVC` with a non-linear kernel, k-nearest neighbours, naive Bayes,
  `IsolationForest`, pipelines with `PCA` or `PolynomialFeatures`) and ones that were drawn (`SVC` and `NuSVC`
  with `probability=True`) are uploaded through ONNX and run, when `skl2onnx` is installed (such an SVC says how
  the class Kaimei gives a row is chosen: see "An SVC or NuSVC says how its class is chosen" above). Without it they
  are refused or drawn as before, and the error says what to install. `via="native"` keeps the old behaviour.
- A PyTorch module the native reader could only draw (attention, exact GELU, a reshape) is converted through
  ONNX when `onnx` is installed. One it could not call (token ids, several inputs) is converted first.
- Reference rows (`X=`) are stored for tables and images. For a model that reads text, a series or a tensor
  they are left out, with a warning.
- `predict_with` answers for a classifier without `predict_proba` with its `decision_function`, marked as the
  model's own scores, where it used to answer with class labels.
- Three modules are copies of the API's, kept byte for byte: `kaimei/onnx_reader.py`, `kaimei/onnx_graph.py`
  and `kaimei/tokenizers.py`.

## 0.11.0 — 2026-11-25

Needs Kaimei API 1.2.0 for `organizations.confirm_join_domain`. Against 1.1.0, everything 0.10.0 did works as
before. Against 1.2.0 the calls are the same, and four answers change because the API changed them:
`organization.enable_join_domain()` emails a link and turns nothing on until it is opened, a transfer drops
endpoint credentials and can be refused with `403 quota_exceeded` for this month's usage, and `auth.signup`
without `accept_terms=True` is refused with `400 terms_not_accepted`.

### Added

- `auth.signup(..., accept_terms=True)` says the person agreed to the Terms of Use, which Kaimei API 1.2.0 requires
  to make an account and records with the Terms' version (`user.terms_version`, `user.terms_accepted_at`). Clients
  0.10.0 and older cannot send it, so their `auth.signup` is refused by 1.2.0. `auth.reset_password(...,
  accept_terms=True)` is for an account that was never confirmed, which the reset makes yours: 1.2.0 answers
  `400 terms_not_accepted` until it is passed, and the same link works then.
- `organizations.confirm_join_domain(token)` turns joining by email domain on with the token from the link the API
  now emails the admin who asks. Needs Kaimei API 1.2.0, where `organization.enable_join_domain()`
  emails that link and answers with `enabled` false and `pending` set, instead of turning it on at once.

### Changed

- The docstrings of `models.transfer` and `projects.transfer` say that, with Kaimei API 1.2.0, endpoint
  credentials are removed rather than moved and the destination needs room for this month's usage. Nothing in the client
  changes for either: both come back in the result or as `403 quota_exceeded`.

## 0.10.0 — 2026-11-21

The new calls need Kaimei API 1.1.0. Everything 0.9.2 did works as before, against 1.0.0 or 1.1.0.

### Added

- **Organizations.** An account has a personal workspace and can belong to organizations. `organizations.list()` and
  `organizations.create(name=...)` list and create them, and `auth.switch("acme")` makes the client work in one
  (`"personal"` goes back). These need a session from `auth.login`; an API key keeps working in the organization it
  was created in.
- `organization.members()`, `organization.update_member(user_id, role=...)` and `organization.remove_member(user_id)`
  manage who is in the organization: `owner`, `admin`, `member` or `viewer`.
- `organization.invite(email=..., role=...)` returns the invitation with its `invite_url`;
  `organization.invitations()`, `organization.resend_invitation(id)` and `organization.revoke_invitation(id)` manage
  them. The person invited uses `invitations.list()`, `invitations.accept(...)` and `invitations.decline(...)`.
- `models.transfer(model, organization=...)` and `projects.transfer(project, organization=...)` move work, with its
  history, to another organization. `models.fork(model)` and `projects.fork(project)` copy it, to your personal
  workspace unless `organization` says otherwise.
- `organization.delete(confirm=slug)` deletes a team organization.
- **Joining by email domain.** `organization.join_domain()`, `organization.enable_join_domain(role=...)` and
  `organization.disable_join_domain()` let anyone at an admin's own email domain join. Someone at that domain uses
  `organizations.joinable()`, `organizations.join(organization_id)`, which emails them a confirmation link, and
  `organizations.confirm_join(token)` with the token from that link.

## 0.9.2 — 2026-11-08

A 0.0.1 bump from 0.9.1. The calls are unchanged. Structure documents may include `verification`.

## 0.9.1 — 2026-11-08

Needs the API release with password reset: deploy that first.

### Added

- `auth.forgot_password` and `auth.reset_password` request a reset link and set a new password from it.

## 0.9.0 — 2026-11-08

Needs the API release with outcomes and the `performance` analysis: deploy that first.

### Added

- **Outcomes and performance over time.** `predictions.create(actual=...)` logs what really happened with the
  prediction; `predictions.log_actual(id, actual)` and `predictions.log_actuals(...)` attach it later, from a dict,
  a list of `{"prediction_id", "actual"}` items or a pandas Series indexed by prediction id. Batches of any size are
  sent 1,000 at a time; NaN and missing values are skipped, and an explicit `None` in a list clears an outcome.
  A classifier's outcome is its class name, its position, or `True`/`False` for a binary model; a regression's is a
  number.
- `models.performance(model, window="week", days=90)` measures the model against outcomes: AUC, accuracy, precision,
  recall, F1, Brier score and calibration for binary models; accuracy, macro F1, per-class numbers and a confusion
  matrix for multiclass; MAE, RMSE, bias and R² for regressions; overall and per day, week or month.
  `display.rows` turns its series into a table.
- `analyses.create(type="performance")` compares the newest outcomes with the ones before them (or with the
  labelled reference rows, `options={"baseline": "reference_data"}`) and raises a `high` insight when the drop is
  larger than chance explains. Full analyses include it.
- `predictions.list(has_actual=True)` lists only predictions with an outcome. Notebook cards show the outcome and the
  performance insight.

## 0.8.0 — 2026-11-07

Needs the API release that compiles `opaque` layers: deploy that first.

### Changed

- **Every PyTorch and Keras model uploads and is drawn.** A layer or operation Kaimei cannot replay (attention,
  `matmul`, a reshape to another rank, a channel shuffle, a module of your own) becomes an `opaque` step in the spec:
  the framework's own name for it, its attributes, its output shape and its tensors, which the dashboard draws and
  lists like any other layer. The model is then drawn, not run, and its summary says which steps and why. Before,
  such models were refused with `unsupported_layers`; `on_unsupported="error"` on `upload`, `upload_structure`,
  `extract_structure` and `estimator_to_spec` keeps that behaviour.
- Dense PyTorch models that `torch.fx` can trace keep their op-by-op reading even when a step is drawn, so a
  residual add or a functional activation next to it still runs the way the code says.
- `kaimei.structure.drawn_steps(spec)` lists the steps of a spec that are drawn but not replayed.
- **Every spec says where it came from.** `metadata` on the spec records the model's class, the framework and
  its version, the Python version, this client's version and when it was read; `extract_structure(metadata=...)`
  and `upload_structure(metadata=...)` add your own entries. The API keeps it on the structure document, and the
  dashboard shows it under Details. (`upload(metadata=...)` is still the model's own metadata.)
- Parameters in the structure document carry their stored precision (`dtype`: `f16`, `f32` or `f64`).

## 0.7.2 — 2026-11-07

Needs the API release that understands flat forests and composites: deploy that first.

### Changed

- **Uploads are checked more strictly, and some models are drawn instead of run.** A model is sent with a few rows and
  its own library's answers to them, and the API scores those rows with the engine that will run it. If they don't
  match, the model is drawn, not run. The rows aren't stored, and `weights="summary"` doesn't send them. That covers
  PyTorch and Keras models, convolutional ones included. `SVC` and `NuSVC` with `probability=True`, whose labels can
  disagree with their probabilities, and any subclass with its own `predict` are drawn too. **Models already uploaded
  keep their old label until they are re-uploaded**, because the server never holds the model itself to check it.
- Dense PyTorch networks are read op by op, as convolutional ones already were, so `F.relu`, `torch.sigmoid` and a skip
  connection from the inputs run correctly rather than being missed. Modules `torch.fx` can't trace still go through
  forward hooks and are drawn.
- `nn.GELU()`, `F.gelu` and Keras `gelu` are drawn, not run: they default to the exact form, and Kaimei runs the tanh
  form, which is too close for a check on convolutional models to tell apart. `approximate="tanh"` runs.
- Reference rows go up in pieces of about 32 MiB, so a large `X` no longer hits the API's limit on one request.
- `upload(X=...)` also checks the model on your rows, not only on rows around zero and its splits.
- Summaries and cards say what a base value is, and call a model's outputs scores when it has no probabilities.
- A plot of a very wide model has a row for what wasn't attributed to one input, so its last bar is the prediction.
- `upload` warns when reference rows were refused, instead of leaving them out silently.

### Fixed

- **Models could upload as something they aren't, and report wrong numbers as exact.** The extractor
  walked into fitted children and kept the first one that looked exact. A forest over 30 trees or
  4,000 nodes, sklearn's default `RandomForestClassifier()` included, ran as its first tree. A
  `VotingClassifier`, `BaggingClassifier` or a vendor's list of models ran as its first member, and
  `CalibratedClassifierCV` and `TransformedTargetRegressor` ran without the step they add. **Re-upload
  any model affected by this**: a stored spec keeps its old numbers.
- AdaBoost, and bagging over a subset of columns, no longer run as a plain average of their trees.
- Scaler pipelines apply every scaler as sklearn does. Only the last of several scalers was kept, and
  `StandardScaler(with_mean=False)` or `with_std=False` used the wrong centre or scale.
- Single trees and small forests compare inputs in single precision as sklearn does, which decides a
  row that sits exactly on a split.
- `XGBRegressor(objective="reg:logistic")` and `LGBMRegressor(objective="cross_entropy")` reported one
  minus their output. Bare XGBoost and LightGBM boosters now carry class labels and go through the check.
- `XGBClassifier(missing=0)`, or any other marker for missing values, now takes the branch XGBoost does
  for that value. Before, it scored those rows as ordinary numbers.
- A `CatBoostRegressor` no longer uploads as a multiclass classifier, whichever way its trees grow.
- A PyTorch layer called twice no longer fails with `Duplicate structure node`.
- `predictions.retrieve` encodes the id, so one holding `?` or `#` reads back.
- Models fitted on data with missing values can be uploaded. sklearn gives them infinite thresholds, which
  JSON can't carry, and those thresholds also made the check skip them.
- A model with several regression outputs is drawn but not run. It used to report its first output as the
  model's only output, as exact.
- `upload(X=...)`, or any call whose body held `NaN`, raised a raw `ValueError`. `NaN` now travels as `null`,
  which is how JSON writes a missing value.
- `predict`, `explanations.create` and `trace_structure` raise `ValueError` for a `NaN` on a feature that can't take
  a gap, after one extra request to read the model. As `null` it would have used the feature's baseline.
  Infinity in a request now says what's wrong.
- **`weights="summary"` sent real numbers.** Trees, small forests, starting scores, per-tree weights, calibration
  curves and scaler statistics all went up as they were, and the statistics of a small tensor gave away its values.
  Now a summary holds shapes, feature importances or how often each feature is split on, and statistics only for
  layers of 256 values or more. Those statistics still include a layer's largest and smallest value.
- A pipeline's `SimpleImputer` is no longer read as handling gaps, which was wrong for some rows. Its fill values
  become the features' baselines instead, so a `null` gets what the imputer would give it, and reference rows with gaps
  are kept. A `SimpleImputer(missing_values=-999)` raises `StructureError`: it replaces real numbers, so reading it as
  nothing was wrong for those rows, and the check didn't try them.
- PyTorch and Keras models ran as exact with wrong numbers when `forward()` held logic that wasn't read. They now run
  correctly when it can be read, and are drawn when it can't.
- A PyTorch classifier that ends in logits gets its sigmoid or softmax, as image models already did.
- A scaler in front of any tree model is exact on rows sitting on a split. A threshold is now moved into the input's
  units by searching with the scaler's own arithmetic and the library's own comparison, not by multiplying it back out.
  This also lets a scaler precede XGBoost, LightGBM and CatBoost.
- Multiclass `SGDClassifier(loss="log_loss")` and `OneVsRestClassifier` over anything with a margin (logistic regression,
  `LinearSVC`, `RidgeClassifier`, `Perceptron`, `LinearDiscriminantAnalysis`, a linear `SVC`, or those behind a scaler)
  decide by their margins, as scikit-learn does, where two classes' probabilities round to the same number.
- A model only counts as matching if it was actually compared. One whose `predict` needs a table is now asked with one,
  and one that refuses to answer at all is drawn, not run. It used to be called exact without being compared.
- A subclass with its own `predict`, or your own class, inside a vote, a bag or a stack is drawn, not run. Only the
  top of a model was looked at before.
- A hard vote or `OneVsRestClassifier` over `SVC(probability=True)` is drawn, not run: its members decide by their
  margins, and what's read of them is their probabilities.
- An imputer behind a scaler gives a `null` the fill value in the input's units, not the scaler's.
- A scaler in front of a stack with `passthrough=True` also reaches the features it passes through.
- XGBoost's `missing` marker behind a scaler is drawn, not run, because no one input number stands for it.
- A classifier with several outputs of different sizes is drawn, not run. It was read as two classes with odd names.
- A `PoissonRegressor` and the other log-link models run where their library overflows to infinity.
- Members that don't fit together, such as a multiclass `SVC` in a bag or a vote, are drawn. `upload` raised a raw
  `ValueError`.
- A pipeline inside a pipeline's preprocessing is read, and two scalers in a row no longer clash on a one-feature model.
- `TransformedTargetRegressor` runs with `MinMaxScaler` and `RobustScaler` as well as `StandardScaler`.
- A two-output PyTorch or Keras classifier with `task="binary_classification"`, and a Keras `Sequential` that ends in
  logits, run. So do Keras models with a softmax after `Add` or `Concatenate`, or dropout after their softmax.
- A layer or a reader's own step can share its name with a feature. `upload` used to refuse the model.
- LightGBM fitted on a table with spaces in its column names keeps them, and `X` is read before anything is created, so
  an `X` that doesn't fit leaves no model behind.
- `feature_names` that moves any name the estimator was fitted on is refused, even if others are new.
- A PyTorch model whose `forward()` feeds its layers in a way that can't be read gets a clear `unsupported_layers` error,
  not the API's complaint about a weight's shape.
- A Keras model ending in `Dense(n)` then `Softmax()` or `Activation("softmax")` is read as a classifier. It was refused.
- A skip connection from a Keras network's raw inputs runs. It was refused with an unhelpful message.
- CatBoost, LightGBM and XGBoost models fitted on a table keep its column names when `feature_names` isn't passed. The
  names a library makes up for a bare array (`0`, `Column_0`) are no longer taken for real ones, so `X`'s columns name
  the model.
- A multiclass `SVC` is drawn, not run. It votes across pairs of classes, which a linear reading can't do.
- `feature_names` in a different order from the estimator's `feature_names_in_` raises `StructureError`.
- The check against the estimator scales with the size of the outputs. Outputs around `1e-7` used to match anything.
- A `LightGBM` or `XGBoost` subclass keeps its class labels and its checks. The wrong number of `feature_names` is
  a `StructureError` for every kind of model. For trees it used to be accepted, or a raw `IndexError`.

### Added

- Tree models of any size now run: forests, gradient boosting, histogram boosting, AdaBoost, bagging,
  XGBoost, LightGBM and CatBoost. Large ones travel as flat binary arrays in full precision.
- Models made of other models now run: voting (soft, hard, weighted), stacking, calibration, bagging,
  one-vs-rest, and `TransformedTargetRegressor` with a scaler or a NumPy inverse.
- `PoissonRegressor`, `GammaRegressor`, `TweedieRegressor` with a log link, a binary linear
  `SVC(probability=True)` and multiclass `SGDClassifier(loss="log_loss")` run exactly.
- `RobustScaler`, `MaxAbsScaler`, any `MinMaxScaler` range and `SimpleImputer` work in pipelines, and a
  scaler can precede any tree model.
- Every scikit-learn, XGBoost, LightGBM and CatBoost upload is checked against the estimator's own output,
  including rows exactly on its splits and rows holding zeros. A spec that doesn't reproduce it is drawn but
  not run, with a warning. Keras and PyTorch models are scored against their own outputs too.
- XGBoost's `dart` booster runs, and AdaBoost runs inside a calibrator or a stack.
- **Rows with missing values run, on models that handle them.** The check also scores rows with gaps. Where the
  library accepts them and the reading matches, numeric features get `allow_missing` and a row can send `null`.
  Shapley methods explain such a row; LIME and counterfactuals return `missing_value_not_supported`.
- `LinearSVC`, `RidgeClassifier` and others without `predict_proba` are marked `uncalibrated`, because
  their 0..1 outputs are scores rather than probabilities.

### Changed

- `client.models.upload_tensors` sends double-precision arrays as `f64` unless you pass `dtype`.

### Changed in the API this release needs

These change results for models you already have, and they don't depend on the client version:

- **Rows with a missing value now count.** Analyses and reference averages used to leave them out, and KernelSHAP
  explained a missing value as if it were present. Stored insights and explanations of those models may differ.
- `inference.url` can't be a loopback, private-network or cloud metadata address (`invalid_inference_url`), and moving
  it to another host needs its credentials sent again (`inference_credentials_required`).
- A reply from an endpoint is limited to 64 MB and to `timeout_s` in all, and an organization can have 12 calls to
  endpoints in progress at once (`429 inference_busy`). Analyses wait for a free call instead of failing.
- An organization's analyses take turns, leaving a worker for other organizations, and a job still in line isn't
  reported as lost.
- Replacing a model's structure updates `allow_missing` to what the new structure does. Class labels follow the order
  of the outputs. A `target_class` analysis scores accuracy for that class, and rows with no label no longer count.
- A binary `target_class` analysis now names that class. It used to name the positive class while reporting the other
  class's share.
- A forest with no rule for missing values refuses a missing value (`missing_value_not_supported`), even when a feature
  declares `allow_missing`.
- A link from outside the dashboard asks before signing you in, and a confirmation link works once.
- JSON nested more than 64 levels deep is refused (`too_deeply_nested`), an image feature can hold at most 8,000,000
  values, and an address over 254 characters isn't an email. A `prediction_id` holding a slash can now be read back.
- An email address that signed up with a password and never confirmed it loses that password when its real owner
  signs in with Google or GitHub. Otherwise whoever signed up first would get in to the owner's account.
- **A multiclass explanation with no `target` now explains the predicted class.** It used to explain the
  first class while naming the predicted one, so stored explanations of those models may differ.
- A multiclass analysis says which class it covers, and takes `options.target_class`.
- Explaining a row with nothing to compare it with returns `no_reference_population`. It used to return
  all-zero attributions.
- `NaN` or infinity as an input is refused. It used to return a prediction, often of 0.
- An output that isn't a finite number returns `non_finite_output`. It used to be reported as 0.
- A network with several regression outputs also returns `values`, all of them. `value` is still the first,
  and explanations explain that one.
- Analyses run in a small pool of their own, so a burst waits in line (`status: queued`) rather than making other
  requests fail. A job lost to a restart reports `failed` after an hour rather than `running` forever. A busy
  database returns `503 database_busy` with `Retry-After`.

## 0.7.1 — 2026-11-01

### Fixed

- Notebook cards keep their layout on GitHub and in other viewers that drop `<style>` blocks from
  HTML outputs. Each element now repeats its resting style inline, reading the theme's colours with
  the light theme as the fallback, and the logo and charts carry size attributes. Before, GitHub
  showed the logo as wide as the page and the rest unstyled. The stylesheet still drives the dark
  theme, hover and open sections in Jupyter, VS Code and Colab.
- GitHub's viewer also removes `<details>` and `<summary>`, which unfolded every section. The
  sections still read well open, except the JSON dumps: those are now hidden where the stylesheet
  is missing and shown, folded, everywhere else.
- The what-if steps of an explanation card name the probability they report: `→ P(survived) 33.9%
  · died` rather than `→ 33.9% died`, which read as the probability of dying. The before/after line
  says `P(survived) 7.4% → 33.9%` instead of `Output`.
- List cards (pages of models, explanations, predictions or insights) are wider, so every column
  fits; before, the last columns of a model list scrolled out of view.
- mypy passes again on the card renderer (CI).

## 0.7.0 — 2026-10-31

### Added

- `client.models.activations(model, input=...)`: what every layer computed for one input
  (`POST /v1/models/{id}/structure/activations`). Every stage reports its intensity, active share and
  strongest channels or units; the detailed stages carry each channel's energy, the maps of the
  strongest channels, a saliency map and, for narrow vectors, every value. `nodes=` picks the stages
  to detail, `channels=` how many maps, `cam=[layer]` adds class attention (Grad-CAM) at a layer
  toward `target=`, within the API's time budget.
- `kaimei.activations`: `decode` for the byte-packed maps, `stage`, `feature_maps`, `saliency`,
  `unit_values`, `class_attention`, and `plot_activations` (matplotlib), which draws the dashboard's
  Sight strip: the picture, then each detailed feature map's saliency over it and its strongest
  channel maps.
- A record that ends a Jupyter cell (an explanation, an insight, a model, a prediction, an
  analysis, a page of any of them, or anything else with an `object` type) displays as a Kaimei
  card: the mark, the dashboard's colours and type, and the dashboard's numbers formatted by the
  same rules (`fmtSigned`, `pct`, `outputParts`, `compact`, ... ported name for name).
  - An explanation shows the prediction (`died · P(died) = 92.6%`), the method, base value, model
    calls and latency, a one-sentence summary, the diverging attribution bars with the input value
    beside each feature (hover for six decimals; the rest of the features fold away), the class
    probabilities, the counterfactual step by step, and the input and the JSON behind collapsible
    sections. An image explanation shows the photo, the evidence heatmap and the focus (NumPy and
    Pillow, when installed), the evidence check and its numbered regions.
  - An insight shows its severity and score, the summary, and the payload as the dashboard draws
    it: importance and interaction shares, drift by status with the PSI, behaviour curves, the
    output histogram around the threshold (hover a bin), robustness, the learned rules.
  - A model shows its task, framework, status, counts, outputs and features; a prediction its
    output and input; an analysis its status, progress and timings; a page a table of its items
    with the total and the window shown.
  - The cards are HTML and CSS only (no script), render in JupyterLab, classic Jupyter, VS Code and
    Colab, follow the host's dark theme, and link to the record in the dashboard
    (`KAIMEI_DASHBOARD_URL` for a self-hosted one). `kaimei.display.html(record)` returns the HTML.
- The plain data: `record.to_json()`; `record.to_frame()` (pandas) and `kaimei.display.rows(record)`
  (no pandas) give the record's main table: one row per feature of an explanation (the API's
  `top_features` rows as sent, then the remaining attributions ranked with `share` by the same
  formula; regions for an image explanation), an insight payload's table (importance, drift,
  interactions, fragile features, rules, one row per grid point of each behaviour curve, histogram
  bins), a model's features, one flattened row per item of a page (`output.label`,
  `attributions.Age`, ...).
- `kaimei.set_display("raw")` makes cells show the JSON instead (a collapsible tree in JupyterLab);
  `kaimei.display.using("raw")` does it for one block; `KAIMEI_DISPLAY=raw` sets the default.
  Nested values such as `explanation.output` keep their plain repr in every mode.

## 0.6.3 — 2026-10-25

### Fixed

- `kaimei.tabular` chart titles use bold, which every matplotlib install has. Newer matplotlib
  logged `findfont: Failed to find font weight semibold for DejaVu Sans` under each chart.

### Documentation

- README: an Examples section (the [Titanic example](https://github.com/KaimeiAI/titanic-kaimei-example), the scikit-learn and image examples); links to [kaimei.ai](https://kaimei.ai) and the [API reference](https://kaimei.ai/docs) instead of a repository that isn't public.
- Package metadata: the "API" link points at the public API reference, plus an "Examples" link.

## 0.6.2 — 2026-10-25

### Fixed

- `kaimei.tabular.plot_insight` on a drift insight: the "moderate" and "significant" labels of the
  PSI reference lines overlapped when one input had drifted far (the lines sit close together on a
  wide axis). Each label now sits on the outer side of its line.
- `plot_explanation` for regression-style outputs (for example TreeSHAP values in log-odds) labels
  every bar with one shared precision, three significant figures of the largest, so a tiny
  attribution reads `+0.00` rather than `+0.000554`.

## 0.6.1 — 2026-10-25

### Fixed

- A request that timed out after reaching the server was retried whatever its method. A slow
  `POST` could therefore run twice or more: a batch of predictions that outlived the timeout was
  logged four times. Requests are now retried after a network error only when they are safe to
  repeat (`GET`, `HEAD`, `OPTIONS`) or never reached the server (connection refused or timed out).
  Otherwise `APIConnectionError` says the request was not retried because the server may already
  have applied it. Retries after 429, and `GET` retries after 502/503/504, are unchanged.

## 0.6.0 — 2026-10-25

Tabular explanations and model insights, drawn and worded the way the dashboard shows them.

### Added

- `kaimei.tabular`, for models whose inputs are table rows:
  - `explanation_summary(explanation, model=None)` states the prediction against the model's average
    and names the inputs that moved it most, in percentage points of `P(target)` for classifiers and
    in output units for regressions.
  - `plot_explanation(explanation, model=None, max_features=10)` draws a waterfall from the average
    prediction (the base value) to this one. Bars push toward the explained class (blue) or away
    (pink); the smallest attributions fold into one row; a hairline marks a binary model's threshold.
  - `counterfactual_summary` and `plot_counterfactual` show the counterfactual search step by step:
    the changes it made, the prediction after each, and whether the decision flipped. Requires an
    explanation created with `options={"counterfactual": True}`.
  - `compare_explanations([e1, e2], ["Model A", "Model B"])` puts one input's attributions from up
    to three models side by side.
  - `plot_insight(insight)` / `plot_insights(page)` draw every insight type an analysis produces:
    - importance, interactions and robustness as ranked bars;
    - behaviour curves as small multiples with individual-row curves;
    - the prediction histogram around the threshold;
    - drift, with PSI coloured by status and labelled in words;
    - the learned rules.
  - Passing `model=` (from `client.models.retrieve`) adds feature units (`Age = 22 years`) and names
    the output (`P(survived)`).
  - The text helpers need only the client. The plots need matplotlib, which `import kaimei.tabular`
    does not load.

### Changed

- A nested object without an `object` type, such as `explanation.output` or an item of
  `explanation.top_features`, now prints as its data instead of `<Kaimei object ...>`.

## 0.5.0 — 2026-10-25

Image explanations are drawn the way the dashboard draws them, and read like a sentence.

The summary, the numbered regions, the focus region, the evidence check and blurred hiding read
fields that the matching Kaimei API release adds to image explanations (`options["summary"]`,
`regions[].anchor`, `focus`, `evidence`, `background`). Against an older API the helpers still
work from the heatmap alone: the summary is built from it, regions follow the patch grid, and the
evidence pictures are marked "not measured".

### Added

- `kaimei.images.render_explanation(image, explanation, mode="heatmap" | "spotlight" | "original")`
  renders an explanation record from its `method`, `heatmap` and `focus`, in the dashboard's
  palette: amber → orange → red where the photo is evidence *for* the explained class, light
  blue → indigo where it is evidence *against* it (the SHAP convention), at most 66% opaque so the
  features under the hot spot stay visible; a white outline around the focus region (the smallest
  region holding half of the evidence); or the photo dimmed outside that region. Grad-CAM maps are
  smoothed with half-pixel-centre bilinear upsampling; occlusion / LIME region maps stay blocky.
- `explanation_summary(explanation)` returns the API's plain-English `options["summary"]` (and builds
  one from the heatmap for older records; regression records speak of "the prediction" with three
  significant figures). `evidence_images(image, explanation)` returns the photo, the photo with its
  focus hidden and the photo with only the focus kept — the pictures behind `options["evidence"]`,
  hidden the way the API hid them: blurred when `evidence["fill"] == "blur"`, grayed otherwise.
- `gaussian_blur(image, sigma)`: the API's blur for hiding regions (radius `ceil(3σ)`, mirrored
  edges, separable, float64), NumPy only and identical to the server's to 1e-12.
- `numbered_regions(explanation, for_count=5, against_count=3)`: the regions to call out, numbered
  1..N across two groups — the strongest *for* the class, then the strongest *against* it (Grad-CAM:
  its strongest regions only) — each with its name, attribution and `anchor` (a point inside the
  region for a number badge).
- `focus_mask`, `region_mask(explanation, name_or_id, h, w)` and `focus_threshold` expose the masks;
  `upsample_heatmap`, `heat_color` and `heat_alpha` are the building blocks. All of it is NumPy +
  Pillow and byte-identical to the dashboard (`tests/fixtures/heatmap_render.json` pins the shared
  cases; blurred evidence thumbnails may differ from a JavaScript renderer by one byte), and
  `import kaimei.images` loads neither Pillow nor matplotlib.
- `plot_explanation(image, explanation, *, modes=("heatmap", "spotlight"), figure=None, title=None,
  for_regions=5, against_regions=3)` draws the dashboard's view with matplotlib (optional): the
  photo with the model's answer, the heatmap with numbered badges on the strongest regions, and the
  spotlight; below, the evidence check (full photo, focus blurred or hidden, only the focus) with
  the model's probability for each; on the right, spanning both rows, a bar chart of the same
  numbered regions ("For cat" in orange, "Against cat" in blue) with a plain sentence saying what a
  bar measures. The summary is the title, wrapped to the actual figure or subfigure width.
  `BAR_POSITIVE` / `BAR_NEGATIVE` (`#f97316` / `#5b5bf5`) and `SUPPORT_GRADIENT` /
  `AGAINST_GRADIENT` are the matching chart colours.
- `examples/photos/`: six Oxford-IIIT Pet test photos (three cats, three dogs) and a cat-and-dog
  composite, with credits. `examples/cats_dogs_gradcam.py upload` attaches them to the image feature
  as clickable dashboard examples, the new `examples` subcommand attaches them to a model that is
  already registered, and `explain` prints the summary, the evidence check and the numbered regions
  and saves the full figure.
- `examples/cats_dogs_explain.ipynb`: Grad-CAM on a cat and a dog, "why cat?" and "why dog?" with
  LIME on the cat-and-dog composite, Grad-CAM, occlusion and LIME side by side on the beagle (and
  why perturbation methods can disagree with Grad-CAM), and a Grad-CAM + LIME gallery of all six
  photos, with the narrative written from the executed outputs. Figures are inlined as JPEG so the
  notebook stays small.

### Changed

- `overlay_heatmap(image, heatmap)` keeps its signature but draws the new look (graded glow, focus
  outline) and gains `method`, `mode`, `threshold` and `outline`; `opacity` is accepted and ignored.
  `method=None` (the default) infers the upsampling from the values: a map with any negative value
  is a region map (nearest), anything else Grad-CAM (bilinear). Bytes are rounded half-up
  (`floor(x · 255 + 0.5)`) so every renderer agrees.
- The `dev` extra installs matplotlib, so CI runs the `plot_explanation` tests instead of skipping
  them. matplotlib stays optional for users.

## 0.4.0 — 2026-10-24

Convolutional image models upload exactly, from PyTorch and Keras, and photos load and explain
from Python.

### Added

- PyTorch CNNs are traced with `torch.fx` (forward hooks remain the fallback), so residual adds,
  `torch.cat`, squeeze-excitation gates, `torch.flatten` and functional activations are kept.
  `Conv2d` with any stride / padding / dilation / groups, `BatchNorm2d`, max / average /
  adaptive pooling, `ZeroPad2d`, `ReLU6`, `LeakyReLU`, `ELU`, `Hardswish`, `Hardsigmoid`.
  ResNet, MobileNet v2 / v3, EfficientNet, DenseNet, VGG and SqueezeNet replay to within 1e-7 of
  PyTorch. Pass `input_shape=(channels, height, width)`.
- Keras functional graphs (and nested base models, as in transfer learning) keep their branches:
  `DepthwiseConv2D`, `SeparableConv2D`, `BatchNormalization`, average and global pooling, `Add`,
  `Multiply`, `Concatenate`, `ZeroPadding2D`, `Rescaling`, `Normalization`, strided and dilated
  `Conv2D` with `"same"` padding. MobileNetV2, ResNet50 and EfficientNetB0 replay exactly.
- `preprocess={"mean": [...], "std": [...]}` bakes input normalization into the graph;
  `value_range=[0, 255]` declares the pixel units an image model reads.
- Classifiers that end in logits get a softmax / sigmoid appended so Kaimei scores probabilities.
- `upload(X=...)` accepts image batches, `(n, h, w, c)` or `(n, c, h, w)`, and keeps the reference
  set under the API's value budget.
- `client.projects.list(include="summary")` / `retrieve(..., include="summary")` return each
  project's roll-up (models, 30-day traffic, alerts), and `client.projects.overview(project)` returns
  the project dashboard: per-model traffic and drift, open alerts, the feature × model attribution
  matrix, and recent analyses and explanations.
- `kaimei.images.load_image(source, size=None, *, model=None)` reads a photo (a path, bytes, a PIL
  image or an array) into the nested list an image feature expects: the shorter side scaled to fit
  and the middle cropped, exactly as torchvision's `Resize` + `CenterCrop`, with the EXIF rotation
  applied and pixels in the feature's `value_range`. `model=` takes the size from a model record.
- `kaimei.images.overlay_heatmap(image, heatmap)` paints an explanation's `options["heatmap"]` over
  the image, as the dashboard draws it.
- `pip install "kaimei[images]"` installs NumPy and Pillow for these helpers.
- `examples/cats_dogs_gradcam.py`: train a MobileNetV2 cat/dog classifier on the Oxford-IIIT Pet
  photos, upload it, and run Grad-CAM on new photos.

### Changed

- An operation that cannot be replayed and changes the tensor shape raises
  `StructureError(code="unsupported_layers")` naming it, instead of an approximate graph that
  could not compile.
- Request bodies may contain NumPy arrays and scalars; they are sent as plain JSON lists and numbers.
- With the default `externalize_above`, a spec that would still be 2 MB of JSON or more (a CNN's
  many mid-sized kernels: MobileNetV2 was 16 MB) also lifts tensors above 4,096 values to binary,
  so it uploads as 1.4 MB. A threshold you pass is used as given.

## 0.3.0 — 2026-10-23

Models with millions of parameters and thousands of layers upload and render.

### Added

- Tensors with more than `externalize_above` values (default 65,536) leave the JSON spec and
  upload as zlib-compressed float32 blobs (`PUT /structure/tensors/{key}`), referenced from the
  spec as `{"$tensor": key}`. `client.models.upload()` registers the model from its shapes,
  streams the tensors, then sends the real spec; `progress=` reports each stage.
- `weights="summary"` uploads shapes and statistics only. The dashboard draws the architecture
  while the weights stay in your environment.
- `extract_structure()` returns an `Extraction` (spec plus tensors); `estimator_to_spec()` is
  unchanged and keeps everything inline.
- PyTorch and Keras layers carry their module `path`, so the API groups them into blocks and
  detects repeated blocks (`×N`).
- `client.models.tensors()`, `delete_tensor()`, `structure_parameter_values()` (binary window),
  `structure(root=, depth=, detail=)` and `trace_structure(detail="summary", nodes=)`.

## 0.2.2 — 2026-10-13

### Fixed

- mypy type-checks as Python 3.10 and resolves feature names to `list[str]` before
  reading a wrapped estimator.

## 0.2.1 — 2026-10-13

### Added

- `estimator_to_spec` unwraps wrappers around a fitted sklearn / Keras / Torch estimator
  (`model_`, `estimator_`, `best_estimator_`, `module`, and the same family) without
  special-casing vendor packages. Framework labels follow the core-library MRO.

## 0.2.0 — 2026-10-12

First release that can upload a fitted estimator from a notebook.

### Added

- `client.models.upload()` extracts sklearn / Keras / PyTorch structure and registers it in one call.
- `estimator_to_spec`, reference-data helpers, and a supported-estimator matrix in the README.
- Structure-backed inference on the API: executable uploads can be explained, predicted, and analysed without a remote URL.
- `client.health()`, `Page.auto_paging_iter()`, and `*.iterate()` helpers.
- Retries on 429 (and GET 502/503/504), honouring `Retry-After`.
- `auth.signup(..., turnstile_token=)` plus `verify_email` / `resend_verification`.
- Examples: `examples/upload_sklearn.py` and `examples/upload_sklearn.ipynb`.
- `PermissionDeniedError` (keeps `PermissionError` as an alias).

### Changed

- Version bump from 0.1.0. Default HTTP timeout is 120 seconds.
- `upload()` no longer PUTs `/structure` after `POST /v1/models` already stored it.
- Reference rows are capped at 5,000 with a warning. Large JSON specs warn at 2 MB and 16 MB.
- Non-executable uploads (importance summaries, approximate nets) warn that explain/predict need a remote URL.

### Packaging

- Extra `kaimei[models]` installs NumPy.
- CI runs Ruff, mypy, and Python 3.9–3.13.

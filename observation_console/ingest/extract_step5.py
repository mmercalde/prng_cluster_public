#!/usr/bin/env python3
"""Observation Console O2, lane T, item T1 (s157c): Step 5 observation-record extractor.

Offline and trusted. The only console code that opens a model artifact (contract rule 6):
  - neural net .pth: torch.load(weights_only=True), with a narrow allowlist of the numpy array
    rebuild globals the checkpoints use for their scaler arrays (nothing else is allowlisted);
  - CatBoost .cbm: catboost native loader (load_model(blob=...));
  - LightGBM model text and XGBoost model JSON: parsed as text / JSON.
Every artifact is read once into memory, hashed, compared with the preservation manifest and only
then parsed from those same bytes.

Writes, for each experiment x family, one contract o2.v1 record to
  <out>/records/<experiment_id>/<family>.json
plus <out>/cache_manifest.json, <out>/cache_manifest.json.sha256 and <out>/SHA256SUMS.
Reads only below --source-root (default /). Writes only below --out. No GPU (map_location cpu),
no training, no network, no database.

Run (VM101, ~/venvs/torch):
  python3 observation_console/ingest/extract_step5.py \
      --manifest /home/michael/distributed_prng_analysis/logs/o2_inputs/STEP5_EXPERIMENTS_SHA256SUMS.txt \
      [--source-root /] [--out DIR] [--config PATH] [--only POST_1] [--replace]

Import note: tests/test_observation_console_o1.py:643 requires every .py under observation_console/ to
import only the standard library at module level. The third-party loaders (torch, numpy, catboost)
are therefore imported at call time through importlib (_lib). Every contract rule and constant comes from
../o2_validate.py, loaded by file path: the same validator the server uses, run here before a record is written.
"""
import argparse
import datetime
import glob
import hashlib
import importlib
import importlib.util
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CONSOLE = os.path.dirname(HERE)
REPO = os.path.dirname(CONSOLE)
DEFAULT_CONFIG_PATH = os.path.join(HERE, "o2_ingest_config.json")


def _load_validator():
    mod = sys.modules.get("o2_validate")
    if mod is None:
        spec = importlib.util.spec_from_file_location("o2_validate", os.path.join(CONSOLE, "o2_validate.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules["o2_validate"] = mod
        spec.loader.exec_module(mod)
    return mod


o2v = _load_validator()

# Contract trust chain 1: the pinned preservation manifest. There is no command-line override.
MANIFEST_NAME = o2v.CONTRACT_MANIFEST_NAME
SCRIPT_REL = o2v.EXTRACTOR_SCRIPT
FAMILIES = o2v.FAMILIES
CHECKPOINT = o2v.CHECKPOINTS

# The eleven experiments (s154a_MISSING_MEASUREMENTS.md table; STEP5_REPLICATES_RESULT_20261208.md section 1).
# (experiment_id, run label, original folder, output prefix inside the folder, run log holding the commit)
_REP = "/mnt/scratch/step5_replicates_20261208"
EXPERIMENTS = [
    ("run06r2c", "run06r2c_20261206", "/home/michael/run06r2c_20261206", "",
     "logs/gate12_20261206_174731_provenance.txt"),
    ("seed42_rerun", "step5_rerun_20261208", "/mnt/scratch/step5_rerun_20261208", "repo",
     "logs/step5_rerun.log"),
] + [("PRE_%d" % i, "step5_replicates_20261208/PRE_%d" % i, "%s/PRE_%d" % (_REP, i), "repo", "logs/step5.log")
     for i in range(1, 5)] + \
    [("POST_%d" % i, "step5_replicates_20261208/POST_%d" % i, "%s/POST_%d" % (_REP, i), "repo", "logs/step5.log")
     for i in range(1, 6)]

# Code labels by commit (STEP5_REPLICATES_RESULT_20261208.md section 1: PRE = 75b4e8c, POST = 6b7f2c3).
CODE_LABELS = {"75b4e8ceb8c996005b9f49673eb19a75d54b96c4": "PRE",
               "6b7f2c3efc2b7a670fd1014254170248a39bebad": "POST"}
CODE_LABEL_SOURCE = "docs/drafts/step5_replicates_20261208/STEP5_REPLICATES_RESULT_20261208.md section 1"

# Where the never-captured items are recorded (s154a / s154c inventory).
S154A = "s154a_MISSING_MEASUREMENTS.md"
TRUNCATION_CODE = "training_diagnostics.py:516-517 (round_data_sample = last 10 rows)"
NN_LAYOUT_CODE = "models/wrappers/neural_net_wrapper.py:66-75 (Linear, BatchNorm1d, activation, Dropout per hidden layer)"


class ExtractError(Exception):
    pass


def _lib(name):
    """Import a third-party loader at call time (see the import note in the module docstring)."""
    return importlib.import_module(name)


def now_iso():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def status(value, st, source=None, reason=None):
    """A contract status block. value None is allowed only when st != recorded (with a reason)."""
    b = {"value": value, "status": st}
    if source is not None:
        b["source"] = source
    if reason is not None:
        b["reason"] = reason
    if value is None and (st == "recorded" or not reason):
        raise ExtractError("status block: null value needs a non-recorded status and a reason")
    return b


def na(reason):
    return status(None, "not_applicable", reason=reason)


def nr(reason, reference=None):
    b = status(None, "not_recorded", reason=reason)
    if reference:
        b["reference"] = reference
    return b


def strip_nulls(obj, where, dropped):
    """Copy obj without null values (null rule); every dropped key path is listed in `dropped`."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if v is None:
                dropped.append(where + "." + str(k))
            else:
                out[k] = strip_nulls(v, where + "." + str(k), dropped)
        return out
    if isinstance(obj, list):
        out = []
        for i, v in enumerate(obj):
            if v is None:
                dropped.append("%s[%d]" % (where, i))
            else:
                out.append(strip_nulls(v, "%s[%d]" % (where, i), dropped))
        return out
    if isinstance(obj, float) and not math.isfinite(obj):
        dropped.append(where + " (non-finite)")
        return repr(obj)
    return obj


def _as_dict(v):
    return v if isinstance(v, dict) else {}


def _as_list(v):
    return v if isinstance(v, list) else []


def text_or(v, default):
    """v as text, or default when it is absent or blank."""
    return str(v).strip() or default if v is not None else default


def stage_value(value, source, **extra):
    dropped = []
    v = strip_nulls(value, "value", dropped)
    b = status(v, "recorded", source=source)
    if dropped:
        b["null_keys_dropped"] = dropped
    b.update(extra)
    return b


# --------------------------------------------------------------------------- manifest and sources

def load_manifest(path):
    with open(path, "rb") as fh:
        data = fh.read()
    entries = {}
    for ln, line in enumerate(data.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        m = re.fullmatch(r"([0-9a-f]{64}) [ *](.+)", line)
        if not m:
            raise ExtractError("%s:%d is not a sha256sum line" % (path, ln))
        entries[m.group(2).lstrip("/")] = m.group(1)
    return entries, sha256_bytes(data)


class Sources:
    """Every file a record uses: read once, hashed, checked against the manifest (trust chain 1)."""

    def __init__(self, source_root, manifest, manifest_sha, manifest_ok, expected_sha):
        self.expected_sha = expected_sha
        self.root = source_root
        self.manifest = manifest
        self.manifest_sha = manifest_sha
        self.manifest_ok = manifest_ok
        self.used = []
        self._cache = {}

    def read(self, role, original_path):
        if original_path in self._cache:
            data, entry = self._cache[original_path]
            if not any(u is entry for u in self.used):
                self.used.append(entry)
            return data
        rel = original_path.lstrip("/")
        local = os.path.join(self.root, rel)
        with open(local, "rb") as fh:
            data = fh.read()
        sha = sha256_bytes(data)
        listed = self.manifest.get(rel)
        anchor = {"manifest": MANIFEST_NAME, "manifest_sha256": self.manifest_sha,
                  "listed_sha256": listed if listed else "not listed", "match": bool(listed) and listed == sha
                  and self.manifest_ok}
        if not self.manifest_ok:
            anchor["reason"] = "manifest sha256 differs from the contract value %s" % self.expected_sha
        elif not listed:
            anchor["reason"] = "file not listed in the manifest"
        elif listed != sha:
            anchor["reason"] = "sha256 differs from the manifest"
        entry = {"role": role, "source_path": original_path, "sha256": sha, "bytes": len(data),
                 "trust_anchor": anchor}
        self.used.append(entry)
        self._cache[original_path] = (data, entry)
        return data

    def json(self, role, original_path):
        return json.loads(self.read(role, original_path).decode("utf-8"))

    def verified(self):
        return bool(self.used) and all(u["trust_anchor"]["match"] for u in self.used)


def locate(source_root, folder, prefix, family):
    """Stage folder S and archive folder A for one family, found under the source root."""
    base = os.path.join(source_root, folder.lstrip("/"), prefix) if prefix else \
        os.path.join(source_root, folder.lstrip("/"))
    stage = sorted(glob.glob(os.path.join(base, "diagnostics_outputs", "s5-*", "cmp-" + family)))
    archive = sorted(glob.glob(os.path.join(base, "models", "reinforcement", "compare_models", "S88_*", family)))
    if len(stage) != 1 or len(archive) != 1:
        raise ExtractError("%s %s: expected one stage and one archive folder, found %d and %d"
                           % (folder, family, len(stage), len(archive)))
    root = os.path.normpath(source_root)

    def orig(p):
        rel = os.path.relpath(p, root)
        return "/" + rel.replace(os.sep, "/")
    return orig(stage[0]), orig(archive[0]), orig(base)


# --------------------------------------------------------------------------- run identity

def run_identity(src, exp_id, folder, run_log):
    log_path = folder.rstrip("/") + "/" + run_log
    text = src.read("run_log", log_path).decode("utf-8", "replace")
    head = "\n".join(text.splitlines()[:60])
    commit, seed = None, None
    m = re.search(r"commit=([0-9a-f]{40})\s+split_seed=(\S+)", head)
    if m:
        commit, seed = m.group(1), m.group(2)
    else:
        m = re.search(r"HEAD=([0-9a-f]{40})", head) or re.search(r"git_head=([0-9a-f]{40})", head)
        if m:
            commit = m.group(1)
    return commit, seed, log_path


# --------------------------------------------------------------------------- family loaders

def load_nn_checkpoint(data):
    torch = _lib("torch")
    np = _lib("numpy")
    mu = _lib("numpy.core.multiarray")
    allow = [mu._reconstruct, np.ndarray, np.dtype] + [type(np.dtype(t)) for t in
                                                       ("float32", "float64", "int64", "int32")]
    with torch.serialization.safe_globals(allow):
        ck = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    if not isinstance(ck, dict) or not isinstance(ck.get("state_dict"), dict):
        raise ExtractError("NN checkpoint has no state_dict")
    # s167a (attack s165d finding 7): a state_dict entry without a shape (e.g. "epoch": 10) is not a tensor and
    # is left out of the shapes, instead of failing the whole record.
    # s169a (finding 4): ignore non-string keys in state_dict instead of crashing re.match with TypeError.
    shapes = {k: tuple(int(x) for x in v.shape) for k, v in ck["state_dict"].items()
              if isinstance(k, str) and hasattr(v, "shape") and v.shape is not None}
    # s162t (contract v1.3): statistics of every Linear weight and bias tensor, saved state only.
    # s167a (finding 7): an allowlisted numpy array under network.N.weight/bias is a tensor too (tensor_stats
    # reads either), so it is not reported as absent.
    stats = {k: safe_tensor_stats(v, k) for k, v in ck["state_dict"].items()
             if isinstance(k, str) and o2v.TENSOR_KEY_RE.fullmatch(k)
             and (hasattr(v, "detach") or isinstance(v, np.ndarray))}
    meta = {}
    for k, v in ck.items():
        if k == "state_dict" or not isinstance(k, str):
            continue
        if hasattr(v, "shape"):
            meta[k] = {"array_shape": [int(x) for x in v.shape]}
        elif isinstance(v, (bool, int, float, str)) or v is None:
            meta[k] = v
        elif isinstance(v, (list, tuple)) and all(isinstance(x, (int, float)) for x in v):
            meta[k] = list(v)
        else:
            meta[k] = {"type": type(v).__name__}
    return shapes, meta, stats


WEIGHT_SCOPE = "saved state only (restored best epoch); one snapshot, not a history"


def tensor_stats(t, key):
    """Contract v1.3 statistics of one checkpoint tensor, computed in float64 on the CPU.

    Returns a dict of plain floats/ints (no status keys). Non-finite entries are counted, not dropped:
    the caller turns such a tensor into an `invalid` block. Bins: 32 equal-width bins over [min, max]
    (numpy.histogram; the last bin is closed). When min == max numpy widens the range to value +- 0.5 and the
    mean and standard deviation are exactly the value and 0 (summing would add rounding error)."""
    np = _lib("numpy")
    if hasattr(t, "detach"):
        a = t.detach().to("cpu").double().reshape(-1).numpy()
    else:   # s167a (finding 7): a numpy array from the allowlisted checkpoint globals
        a = np.asarray(t, dtype=np.float64).reshape(-1)
    finite = np.isfinite(a)
    out = {"tensor_key": key, "shape": [int(x) for x in t.shape], "dtype": str(t.dtype).replace("torch.", ""),
           "stats_dtype": "float64", "count": int(a.size), "nonfinite_count": int(a.size - int(finite.sum()))}
    if a.size == 0 or out["nonfinite_count"]:
        return out
    lo, hi = float(a.min()), float(a.max())
    # s167a / s169a / s172a (finding 4): clamp frexp exponent at 1023 and scale before binning when lo < hi
    # so extreme spans like [-1e308, 1e308] never overflow np.histogram and subnormals scale to normal floats.
    peak = max(abs(lo), abs(hi))
    scale = math.ldexp(1.0, min(math.frexp(peak)[1], 1023)) if peak > 0 else 1.0
    s = a / scale
    if lo < hi:
        counts, edges = np.histogram(s, bins=o2v.WEIGHT_BINS, range=(lo / scale, hi / scale))
        bins = [float(e) * scale for e in edges]
    else:
        counts, edges = np.histogram(a, bins=o2v.WEIGHT_BINS, range=(lo, hi))
        bins = [float(e) for e in edges]
    out.update(mean=float(s.mean()) * scale if lo < hi else lo, std=float(s.std()) * scale if lo < hi else 0.0,
               min=lo, max=hi,
               l2_norm=float(np.sqrt(np.dot(s, s))) * scale,
               bins=bins, counts=[int(c) for c in counts])
    out["std_kind"] = "population (ddof=0)"
    return out


def safe_tensor_stats(t, key):
    """s164t (attack s163a A-5): a tensor whose statistics cannot be computed (e.g. numpy.histogram refusing a
    constant 1e30 tensor or a 1-ULP range) becomes an `invalid` block for that tensor, not a failed record."""
    try:
        return tensor_stats(t, key)
    except Exception as exc:  # noqa: BLE001 - recorded in the block's reason
        shape = [int(x) for x in getattr(t, "shape", ())]
        n = 1
        for x in shape:
            n *= x
        return {"tensor_key": key, "shape": shape, "dtype": str(getattr(t, "dtype", "?")).replace("torch.", ""),
                "count": n, "nonfinite_count": 0, "error": "%s: %s" % (type(exc).__name__, exc)}


def weight_block(stats, key, ck_source, shape=None):
    """The contract v1.3 block for one tensor key: recorded, invalid (non-finite, empty or not of the expected shape)
    or not_recorded."""
    s = (stats or {}).get(key)
    if s is None:
        return nr("no %s tensor in the checkpoint state_dict" % key)
    src = "%s: checkpoint tensor %s, %s" % (ck_source, key, WEIGHT_SCOPE)
    def invalid(reason):
        b = status(None, "invalid", source=src, reason=reason)
        b.update({k: s[k] for k in ("tensor_key", "shape", "dtype", "count", "nonfinite_count")})
        return b
    if s.get("error"):
        return invalid("statistics of tensor %s could not be computed: %s" % (key, s["error"]))
    if s["count"] == 0 or s["nonfinite_count"]:
        return invalid("tensor %s has %s" % (key, "no elements" if s["count"] == 0 else
                                             "%d non-finite of %d values" % (s["nonfinite_count"], s["count"])))
    b = {"status": "recorded", "source": src, "scope": WEIGHT_SCOPE}
    b.update(s)
    # A block the validator would refuse (e.g. a 2-ULP range whose edges collapse) becomes invalid for this tensor
    # only, with the validator's words as the reason; the record is still written.
    probs = o2v.weight_block_problems(b, key, key if o2v.TENSOR_KEY_RE.fullmatch(key) else None, shape)
    if probs:
        return invalid("statistics of tensor %s fail the contract v1.3 check: %s" % (key, "; ".join(probs[:3])))
    return b


def nn_topology(shapes, meta, ck_source, wrapper_note, stats=None):
    lin = sorted(((int(m.group(1)), shapes[k]) for k in shapes
                  for m in [re.fullmatch(r"network\.(\d+)\.weight", k)] if m and len(shapes[k]) == 2))
    if not lin:
        raise ExtractError("no 2-D network.N.weight tensors in the checkpoint")
    bn = {int(m.group(1)): shapes[k][0] for k in shapes
          for m in [re.fullmatch(r"network\.(\d+)\.running_mean", k)] if m and len(shapes[k]) == 1}
    bn_var = {int(m.group(1)): shapes[k][0] for k in shapes
              for m in [re.fullmatch(r"network\.(\d+)\.running_var", k)] if m and len(shapes[k]) == 1}
    # s167a (attack s165d finding 7): a running_mean/running_var that is not 1-D makes the topology invalid.
    bad_bn = sorted((k, list(shapes[k])) for k in shapes
                    if re.fullmatch(r"network\.\d+\.(running_mean|running_var)", k) and len(shapes[k]) != 1)
    # A 1-D weight or bias belongs to the BatchNorm right after a Linear, or to nothing this reader knows.
    linear_at = {idx: out_w for idx, (out_w, _in_w) in lin}
    bn_width = {idx + 1: out_w for idx, out_w in linear_at.items() if (idx + 1) in bn or (idx + 1) in bn_var}
    bad_weight = []
    for k in sorted(shapes):
        mk = o2v.TENSOR_KEY_RE.fullmatch(k)
        if not mk or int(mk.group(1)) in linear_at:
            continue                     # a Linear's own weight and bias are checked below
        at, part = int(mk.group(1)), mk.group(2)
        if at not in bn_width:
            bad_weight.append("%s has shape %s and belongs to no Linear or BatchNorm layer" % (k, list(shapes[k]))
                              if part == "bias" else "%s has shape %s, not 2-D" % (k, list(shapes[k])))
        elif shapes[k] != (bn_width[at],):
            bad_weight.append("%s BatchNorm %s shape %s != expected (%d,)" % (k, part, list(shapes[k]), bn_width[at]))
        elif part == "bias" and "network.%d.weight" % at not in shapes:
            bad_weight.append("%s is a BatchNorm bias without its weight" % k)
    use_leaky = meta.get("use_leaky_relu")
    dropout = meta.get("dropout")
    layers = [{"name": "input", "width": lin[0][1][1], "evidence": "network.%d.weight shape %s" % (lin[0][0], list(lin[0][1])),
               "weights": na("the input layer holds no tensors"), "bias": na("the input layer holds no tensors")}]
    for n, (idx, (out_w, in_w)) in enumerate(lin):
        last = n == len(lin) - 1
        bias_key = "network.%d.bias" % idx
        has_bias = bias_key in shapes
        bias_shp = shapes.get(bias_key)
        bias_ok = has_bias and len(bias_shp) == 1 and bias_shp[0] == out_w
        bias_count = (bias_shp[0] if len(bias_shp) == 1 else 0) if has_bias else 0
        layer = {"name": "output" if last else "hidden_%d" % (n + 1), "width": out_w, "in_width": in_w,
                 "state_dict_index": idx,
                 "linear_params_incl_bias": out_w * in_w + (out_w if bias_ok else bias_count),
                 "evidence": "network.%d.weight shape %s%s" % (idx, [out_w, in_w],
                                                               ", bias shape %s" % list(bias_shp) if has_bias else "")}
        if stats is None:
            layer["weights"] = nr("weight statistics not computed (checkpoint tensors not passed to nn_topology)")
            layer["bias"] = nr("bias statistics not computed (checkpoint tensors not passed to nn_topology)")
        else:
            layer["weights"] = weight_block(stats, "network.%d.weight" % idx, ck_source)
            layer["bias"] = weight_block(stats, bias_key, ck_source, [out_w])
        if last:
            layer["activation"] = na("linear regression output; no activation after the last Linear (%s)" % wrapper_note)
            layer["normalization"] = na("no normalization after the output Linear")
            layer["dropout"] = na("no dropout after the output Linear")
        else:
            if isinstance(use_leaky, bool):
                layer["activation"] = status("leaky_relu(0.01)" if use_leaky else "relu", "recorded",
                                             source="%s key use_leaky_relu=%s; %s" % (ck_source, use_leaky, wrapper_note))
            else:
                layer["activation"] = nr("checkpoint has no use_leaky_relu key")
            if (idx + 1) in bn:
                layer["normalization"] = status("batchnorm1d", "recorded",
                                                source="checkpoint tensors network.%d.running_mean/running_var (width %d)"
                                                % (idx + 1, bn[idx + 1]))
                layer["normalization_params"] = 2 * bn[idx + 1]
            else:
                layer["normalization"] = nr("no running statistics tensors at network.%d" % (idx + 1))
            if "dropout" not in meta or dropout is None:
                layer["dropout"] = nr("checkpoint has no dropout key")
            elif o2v.finite(dropout) is not None and 0 <= dropout <= 1:
                layer["dropout"] = status(float(dropout), "recorded", source="%s key dropout" % ck_source)
            else:
                layer["dropout"] = status(None, "invalid", source="%s key dropout" % ck_source,
                                          reason="checkpoint key dropout is %r, not a number from 0 to 1" % (dropout,))
        layers.append(layer)
    hidden = [l["width"] for l in layers[1:-1]]
    # s161t / s169a: the widths must form one chain, and each bias and BatchNorm must match its Linear.
    breaks = []
    for n in range(1, len(lin)):
        if lin[n][1][1] != lin[n - 1][1][0]:
            breaks.append("network.%d.weight in_width %d != network.%d.weight width %d"
                          % (lin[n][0], lin[n][1][1], lin[n - 1][0], lin[n - 1][1][0]))
    for idx, (out_w, in_w) in lin:
        if out_w <= 0 or in_w <= 0:
            breaks.append("network.%d.weight shape %s has non-positive dimension" % (idx, [out_w, in_w]))
        bias_key = "network.%d.bias" % idx
        if bias_key in shapes and shapes[bias_key] != (out_w,):
            breaks.append("%s shape %s != expected (%d,)" % (bias_key, list(shapes[bias_key]), out_w))
        for part, widths in (("running_mean", bn), ("running_var", bn_var)):
            if widths.get(idx + 1, out_w) != out_w:
                breaks.append("network.%d running statistics width %d (%s) != network.%d.weight width %d"
                              % (idx + 1, widths[idx + 1], part, idx, out_w))
    for at in sorted(set(bn) | set(bn_var)):
        if at not in bn or at not in bn_var:
            breaks.append("network.%d has only one of running_mean and running_var" % at)
        if at not in bn_width:
            breaks.append("network.%d running statistics follow no Linear layer" % at)
    for k, shp in bad_bn:
        breaks.append("%s has shape %s, not one dimension" % (k, shp))
    breaks.extend(bad_weight)
    topo = {"status": "recorded", "evidence": "checkpoint_tensor_shapes", "source": ck_source, "layers": layers}
    if breaks:
        topo["status"] = "invalid"
        topo["reason"] = "checkpoint tensor shapes do not form one layer chain: " + "; ".join(breaks)
    return topo, hidden


def lgb_text(data):
    text = data.decode("utf-8", "replace").replace("\r\n", "\n")
    params = {}
    i = text.find("\nparameters:\n")
    j = text.find("\nend of parameters", i)
    if i >= 0 and j > i:
        for line in text[i:j].splitlines():
            m = re.fullmatch(r"\[([A-Za-z0-9_]+): ?(.*)\]", line.strip())
            if m:
                params[m.group(1)] = m.group(2)
    trees = len(re.findall(r"(?m)^Tree=\d+$", text))
    head = {}
    for line in text.splitlines()[:12]:
        if "=" in line:
            k, v = line.split("=", 1)
            head[k] = v
    return params, trees, head


def _num(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return v
    if math.isfinite(f) and f == int(f) and re.fullmatch(r"-?\d+", str(v).strip()):
        return int(f)
    return f if math.isfinite(f) else str(v)


# --------------------------------------------------------------------------- measurements

def series_identity(exp_id, family, state):
    return {"phase": "final_fit",
            "trial": na("final fit after the Optuna search, not an Optuna trial"),
            "fold": na("the final fit has no cross-validation fold"),
            "fit_id": "%s/%s/final_fit" % (exp_id, family), "checkpoint_state": state}


def point(step, kind, v, name=None):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return {"step": step, "step_kind": kind, "value": None, "status": "invalid",
                "reason": "not a number: %r" % (v,), "valid": False}
    if not math.isfinite(v):
        return {"step": step, "step_kind": kind, "value": None, "status": "invalid",
                "reason": "non-finite value %r" % v, "valid": False}
    bad = o2v.number_problems(name, v)
    if bad:
        return {"step": step, "step_kind": kind, "value": None, "status": "invalid", "reason": "; ".join(bad), "valid": False}
    return {"step": step, "step_kind": kind, "value": v, "valid": True}


def scalar(name, unit, scope, sid, value, source, st="recorded", reason=None, extra=None):
    if st == "recorded" and (value is None or (isinstance(value, float) and not math.isfinite(value))):
        st = "invalid"
        reason = "value %r is not a finite number" % (value,)
        value = None
    bad = o2v.number_problems(name, value) if st == "recorded" else []
    if bad:                                     # present but impossible (contract, Vocabularies): kept as recorded_value
        st, reason = "invalid", "; ".join(bad)
        if o2v.finite(value) is not None:
            extra = dict(extra or {}, recorded_value=value)
        value = None
    m = {"name": name, "kind": "scalar", "unit": unit, "scope": scope, "series_identity": sid,
         "points": [], "status": st}
    if st == "recorded":
        m["value"] = value
        m["source"] = source
    else:
        m["value"] = None
        m["reason"] = reason or "invalid value"
        m["source"] = source
    if extra:
        m.update(extra)
    return m


def _finite_scalar(name, unit, scope, sid, value, source, extra=None):
    if isinstance(value, bool) or (isinstance(value, (int, float)) and math.isfinite(value)):
        return scalar(name, unit, scope, sid, value, source, extra=extra)
    return scalar(name, unit, scope, sid, None, source, "invalid",
                  "value %r is not a finite number or boolean" % (value,), extra=extra)


def as_texts(v):
    """A Chapter 14 list of sentences; anything that is not text is written out as JSON."""
    return [x if isinstance(x, str) else json.dumps(x, sort_keys=True) for x in _as_list(v) if x not in (None, "")]


def as_table(m):
    """Turn a scalar measurement into a table; an empty table recorded nothing, a damaged one is marked so."""
    m["kind"] = "table"
    if m["status"] != "recorded":
        return
    if not m["value"]:
        m.update(status="not_recorded", value=None, reason="the report's table is empty")
        return
    bad = o2v.table_problems(m["name"], m["value"])
    if bad:
        m.update(status="invalid", value=None, reason="the report's table is not usable: " + "; ".join(bad[:3]))


def measurements(exp_id, family, diag, diag_src, sidecar, sidecar_src):
    out = []
    diag = _as_dict(diag)
    sidecar = _as_dict(sidecar)
    ts = _as_dict(diag.get("training_summary"))
    rows = _as_list(diag.get("round_data_sample"))
    kind = "epoch" if family == "neural_net" else "round"
    n_capt = ts.get("rounds_captured")
    if family == "neural_net":
        unit = "mse on the standardized target (the checkpoint stores y_mean/y_std; the report names no metric)"
    else:
        unit = "%s on the raw target (training_summary.loss_metric)" % ts.get("loss_metric", "loss")
    scope = ("last %d of %s captured %ss (round_data_sample; round_data_truncated=%s; %s); "
             "round_index_base=%s; round_stride=%s"
             % (len(rows), n_capt, kind, diag.get("round_data_truncated"), TRUNCATION_CODE,
                diag.get("round_index_base"), ts.get("round_stride", 1)))
    inter = series_identity(exp_id, family, "intermediate")
    series = [("train_loss", unit), ("val_loss", unit)]
    if family == "neural_net":
        series.append(("learning_rate", "optimizer learning rate"))
    for name, u in series:
        matched_rows = [r for r in rows if isinstance(r, dict) and name in r]
        m = {"name": name, "kind": "series", "unit": u, "scope": scope, "series_identity": inter, "points": [],
             "status": "invalid", "value": None, "source": diag_src + ":round_data_sample"}
        rounds = [r.get("round") for r in matched_rows]
        bad = [r for r in rounds if not o2v.is_int(r) or r < 0]
        pts = [point(r, kind, row.get(name), name) for r, row in zip(rounds, matched_rows)]
        if not matched_rows:
            m.update(status="not_recorded", reason="no %s in round_data_sample" % name, source=diag_src)
        elif bad:
            m["reason"] = "round_data_sample row has non-integer round %r" % (bad[0],)
        elif any(x >= y for x, y in zip(rounds, rounds[1:])):
            m["reason"] = "round_data_sample rounds repeat or run backwards: %r" % (rounds,)
        elif not any(p["valid"] for p in pts):
            m["reason"] = "no row of round_data_sample holds a usable number"
        else:
            m.update(status="recorded", points=pts)
            del m["value"]
        out.append(m)
    term = series_identity(exp_id, family, "terminal_epoch")
    sumsrc = diag_src + ":training_summary"
    for key, u, sid in (("final_train_loss", unit, term), ("final_val_loss", unit, term),
                        ("best_val_loss", unit, inter), ("best_val_round", kind + " index (round_index_base)", inter),
                        ("rounds_captured", "count of captured %ss" % kind, term),
                        ("rounds_run", "count of %ss run" % kind, term),
                        ("used_rounds", "count of %ss in the kept model" % kind, term),
                        ("used_round_number", kind + " number of the kept model", term),
                        ("best_val_round_number", kind + " number of the best validation loss", inter),
                        ("overfit_gap", unit + ", final val minus final train", term)):
        if key in ts and ts[key] is not None:
            v = ts[key]
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
                out.append(scalar(key, u, "whole fit, as summarised by the Chapter 14 report", sid, v, sumsrc))
            else:
                out.append(scalar(key, u, "whole fit", sid, None, sumsrc, "invalid", "value %r is not a finite number" % (v,)))
    ms = _as_dict(diag.get("model_specific"))
    dsettings = _as_dict(diag.get("diagnostics_settings"))
    if family == "neural_net":
        gh = _as_dict(ms.get("gradient_health"))
        for key in ("vanishing", "exploding", "dead_neuron_pct", "gradient_spread_ratio"):
            if key in gh:
                out.append(_finite_scalar("gradient_health." + key,
                                          "flag" if isinstance(gh[key], bool) else "as reported",
                                          "end-of-fit gradient probe (Chapter 14 report)", term, gh[key],
                                          diag_src + ":model_specific.gradient_health"))
        lh = _as_dict(ms.get("layer_health"))
        for layer_key, vals in sorted(lh.items(), key=lambda kv: int(re.sub(r"\D", "", str(kv[0])) or 0)):
            if not isinstance(vals, dict):
                continue
            for key in ("gradient_norm", "dead_pct"):
                if key in vals:
                    extra = {"layer": text_or(layer_key, "unnamed")}
                    if key == "dead_pct":
                        extra["definition"] = text_or(dsettings.get("dead_unit_definition"), "not stated")
                        extra["caution"] = "linear pre-activation zeros are not proof of permanently dead units"
                    out.append(_finite_scalar("layer_health." + key, "as reported", "end-of-fit probe, one layer",
                                              term, vals[key], diag_src + ":model_specific.layer_health." + str(layer_key),
                                              extra=extra))
        fg = _as_dict(ms.get("feature_gradients"))
        if isinstance(fg.get("top_10"), list):
            m = scalar("feature_attribution_top_10", "mean |input gradient|",
                       "eval probe of %s rows at %s %s" % (fg.get("probe_rows"), kind, fg.get("round")),
                       term, strip_nulls(fg["top_10"], "top_10", []), diag_src + ":model_specific.feature_gradients")
            as_table(m)
            m["caution"] = "attribution is not a causal performance guarantee"
            out.append(m)
    else:
        bi = ms.get("best_iteration", "absent")
        bsrc = diag_src + ":model_specific.best_iteration"
        if bi is None or bi == "absent":
            out.append(scalar("best_iteration", "round index", "kept model", term, None, bsrc, "not_recorded",
                              "best_iteration is %s in the Chapter 14 report" % ("null" if bi is None else "absent")))
        elif family == "lightgbm" and bi == 0 and ms.get("early_stopping_triggered") is True:
            out.append(scalar("best_iteration", "round index", "kept model", term, None, bsrc, "invalid",
                              "recorded 0 (LightGBM's 'not set' value) while early_stopping_triggered is true and "
                              "best_val_round_number is %s in the same report" % ts.get("best_val_round_number"),
                              extra={"recorded_value": 0}))
        elif isinstance(bi, (int, float)) and not isinstance(bi, bool) and math.isfinite(bi):
            out.append(scalar("best_iteration", "round index", "kept model", term, bi, bsrc))
        else:
            out.append(scalar("best_iteration", "round index", "kept model", term, None, bsrc, "invalid",
                              "value %r is not a finite number" % (bi,)))
        if "early_stopping_triggered" in ms:
            out.append(_finite_scalar("early_stopping_triggered", "flag", "final fit", term,
                                      ms["early_stopping_triggered"],
                                      diag_src + ":model_specific.early_stopping_triggered"))
        fi = _as_dict(ms.get("feature_importance"))
        if isinstance(fi.get("top_10"), list):
            m = scalar("feature_importance_top_10", text_or(fi.get("importance_kind"), "importance"), "kept model", term,
                       strip_nulls(fi["top_10"], "top_10", []), diag_src + ":model_specific.feature_importance")
            as_table(m)
            m["caution"] = "importance is not a causal performance guarantee"
            out.append(m)
    uf = _as_dict(diag.get("unused_features"))
    if "pct" in uf:
        out.append(_finite_scalar("unused_feature_pct", "percent of %s columns" % uf.get("columns"),
                                  "rule: %s" % uf.get("rule"), term, uf["pct"], diag_src + ":unused_features",
                                  extra={"by_class": {k: v for k, v in _as_dict(uf.get("by_class")).items()
                                                      if o2v.finite(v) is not None}}))
    cc = _as_dict(diag.get("column_classes"))
    if isinstance(cc.get("counts"), dict):
        m = scalar("feature_column_classes", "column count per class",
                   "computed from %s (%s rows)" % (cc.get("computed_from"), cc.get("rows")), term,
                   strip_nulls(cc["counts"], "counts", []), diag_src + ":column_classes.counts")
        as_table(m)
        out.append(m)
    dg = _as_dict(diag.get("diagnosis"))
    if "severity" in dg:
        sev = dg.get("severity")
        if sev in o2v.SEVERITIES:
            m = scalar("chapter14_diagnosis", "label", "Chapter 14 verdict on this fit, written at fit end", term,
                       {"severity": sev, "issues": as_texts(dg.get("issues")),
                        "suggested_fixes": as_texts(dg.get("suggested_fixes"))},
                       diag_src + ":diagnosis")
        else:
            m = scalar("chapter14_diagnosis", "label", "Chapter 14 verdict on this fit, written at fit end", term,
                       None, diag_src + ":diagnosis", "invalid",
                       "diagnosis.severity is %r, not one of %s" % (sev, o2v.SEVERITIES))
        m["kind"] = "label"
        out.append(m)
    tm = _as_dict(sidecar.get("training_metrics"))
    for key in ("r2", "val_mae", "train_mae"):
        if isinstance(tm.get(key), (int, float)) and not isinstance(tm.get(key), bool) and math.isfinite(tm[key]):
            out.append(scalar("sidecar." + key, "r2" if key == "r2" else "mae, raw target",
                              "as written by Step 5 in the sidecar (training_metrics); a model diagnostic, "
                              "not pool hit rate", term, tm[key], sidecar_src + ":training_metrics." + key))
    if "test_mae" in tm:
        v = tm["test_mae"]
        vm = tm.get("val_mae")
        num = isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
        if num and not (v == 0 and isinstance(vm, (int, float)) and not isinstance(vm, bool) and vm > 0):
            # s161t (attack finding 11): a usable test_mae is recorded, not dropped.
            out.append(scalar("sidecar.test_mae", "mae, raw target",
                              "as written by Step 5 in the sidecar (training_metrics); a model diagnostic, "
                              "not pool hit rate", term, v, sidecar_src + ":training_metrics.test_mae"))
        elif not num:
            out.append(scalar("sidecar.test_mae", "mae, raw target", "sidecar training_metrics", term, None,
                              sidecar_src + ":training_metrics.test_mae", "invalid",
                              "not a finite number: %r" % (v,)))
        else:
            out.append(scalar("sidecar.test_mae", "mae, raw target", "sidecar training_metrics", term, None,
                              sidecar_src + ":training_metrics.test_mae", "invalid",
                              "recorded exactly 0.0 while val_mae is %r on the same target; not a usable measured value"
                              % vm, extra={"recorded_value": v}))
    return out


def training_history(family, diag, diag_src):
    """The report's full training curves (row B128 c), or None when the run did not have that switch on. The block is
    carried over; only a null becomes a named gap round (null rule). A block that cannot be used is 'invalid', with the
    reason, and the record is still written."""
    block = _as_dict(diag).get("training_curves")
    if block is None:
        return None
    src = diag_src + ":training_curves"

    def series(v, rounds):
        gaps = [r for r, x in zip(rounds, v) if x is None]
        return {"values": [x for x in v if x is not None], "gap_rounds": gaps} if gaps else v
    try:
        h = dict({"status": "recorded", "source": src}, **block)
        for k in ("train_loss", "val_loss", "learning_rate"):
            if k in h:
                h[k] = series(h[k], h["round"])
        if "layers" in h:
            h["layers"] = {n: {k: series(v, h["layer_rounds"]) for k, v in layer.items()}
                           for n, layer in h["layers"].items()}
            hist = h["weight_histograms"] = dict(h["weight_histograms"])
            hist["counts"] = {n: {k: series(v, hist["rounds"]) for k, v in parts.items()}
                              for n, parts in hist["counts"].items()}
            if h["states"]["restored_best"] is None:
                h["states"] = dict(h["states"], restored_best=nr("no epoch had a finite validation loss"))
        probs = o2v.history_problems(h, family)
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        probs = ["%s: %s" % (type(exc).__name__, exc)]
    return h if not probs else status(None, "invalid", source=src, reason="; ".join(probs[:3]))


def missing_items(family, code_label, has_history_copy):
    out = [{"name": "full_round_history", "status": "not_recorded",
            "reason": "only the last 10 rows of the per-%s history were written (%s)"
                      % ("epoch" if family == "neural_net" else "round", TRUNCATION_CODE),
            "reference": S154A + " never-captured item 1"},
           {"name": "optuna_intermediate_values", "status": "not_recorded",
            "reason": "trial_intermediate_values has 0 rows in every study; no trial.report call",
            "reference": S154A + " never-captured item 2"},
           {"name": "split_indices", "status": "not_recorded",
            "reason": "the train+val/test permutation and CV fold indices were never written",
            "reference": S154A + " never-captured item 3"}]
    if family == "neural_net":
        out.append({"name": "per_trial_split_npz", "status": "not_recorded",
                    "reason": "exported for NN trials and deleted after use", "reference": S154A + " never-captured item 4"})
        for name, why in (("gradient_history", "no per-epoch gradient record; only the end-of-fit probe"),
                          ("activation_history", "no activation capture in this code version"),
                          ("weight_snapshots", "only the final (restored best) checkpoint is saved")):
            out.append({"name": name, "status": "not_recorded", "reason": why, "reference": S154A})
    else:
        out.append({"name": "per_trial_split_npz", "status": "not_applicable",
                    "reason": "the split NPZ export is used by NN trials only", "reference": S154A + " never-captured item 4"})
        for name in ("gradient_history", "activation_history"):
            out.append({"name": name, "status": "not_applicable", "reason": "tree ensemble; no layer gradients or activations"})
    if family == "xgboost":
        out.append({"name": "effective_training_config", "status": "not_recorded",
                    "reason": "save_model does not store training parameters and save_config is not called; "
                              "no final_fit_settings for XGBoost",
                    "reference": "B121; " + S154A + " never-captured item 5"})
    if code_label == "PRE":
        out.append({"name": "chosen_vs_built_record", "status": "not_recorded",
                    "reason": "final_fit_settings did not exist in the PRE code",
                    "reference": S154A + " never-captured item 6"})
    if not has_history_copy:
        out.append({"name": "chapter14_health_check_history", "status": "not_recorded",
                    "reason": "the health check did not run for this Step 5 fit",
                    "reference": S154A + " never-captured item 7"})
    return out


# --------------------------------------------------------------------------- one record

def count_or_missing(v, where):
    """A recorded count stays a bare integer (contract example); an absent or malformed one becomes a
    not_recorded / invalid status block with its reason (s161t, attack finding 5). Never a default 0."""
    if isinstance(v, int) and not isinstance(v, bool) and v >= 0:
        return v
    if v is None:
        return nr("%s absent" % where)
    return {"value": None, "status": "invalid", "reason": "%s is %r, not a non-negative integer" % (where, v)}


def usable_stage(block, family):
    """A settings stage with an impossible value is 'invalid', with the reason. A setting that is not on the closed
    list stays, so the record is refused before it is written and the run reports the name (o2_validate.SETTINGS)."""
    if block.get("status") != "recorded":
        return block
    bad = o2v.settings_problems(block["value"], family, "settings")
    if not bad or any(getattr(p, "code", "") == "contract_rule5" for p in bad):
        return block
    return dict(block, status="invalid", value=None, reason="; ".join(bad))


def step5_cross_check(effective, ffs, source, family):
    """Carry Step 5's own comparison of chosen and built settings into the effective stage, whatever could be read from
    the model file (Beta X-CONSOLE-O2-TRUST R4 Q2). A recorded mismatch is never dropped: the record is still written,
    with the reason, and the console leaves it out (o2_validate.self_check_problems)."""
    match, keys = ffs.get("match"), ffs.get("mismatched_keys")
    built = strip_nulls(ffs["built_with"], "built_with", []) if isinstance(ffs.get("built_with"), dict) else {}
    if match is None and not keys and not built:
        return                                  # Step 5 recorded no comparison
    unusable = sorted(k for k in built if o2v.settings_problems({k: built[k]}, family, "built_with"))
    effective["cross_check"] = {"source": source + ".built_with",
                                "built_with": {k: v for k, v in built.items() if k not in unusable},
                                "match_recorded_by_step5": match if isinstance(match, bool) else o2v.NO_ANSWER}
    why = []
    if match is False:
        why.append("Step 5 recorded that what it built does not match the settings it was given (%s%s)"
                   % (source, ", mismatched: %s" % json.dumps(keys) if keys else ""))
    for failed, check, found in (
            (match is not None and not isinstance(match, bool), "final_fit_settings.match is true or false",
             "match is %r, neither true nor false" % (match,)),
            (bool(keys) and match is not False, "final_fit_settings.mismatched_keys is empty unless match is false",
             "mismatched_keys is %s while match is %r" % (json.dumps(keys), match)),
            (bool(unusable), "every final_fit_settings.built_with entry is a known setting with a possible value",
             "left out: " + ", ".join(unusable))):
        if failed:
            effective.setdefault("checks", []).append({"check": check, "ok": False})
            why.append("%s: %s" % (source, found))
    if why:
        if effective.get("reason"):
            why.append(effective["reason"])
        effective.update(status="invalid", value=None, reason="; ".join(why))


def build_record(exp, family, src, source_root, extractor, extracted_at):
    exp_id, run_label, folder, prefix, run_log = exp
    S, A, base = locate(source_root, folder, prefix, family)
    ck_name = CHECKPOINT[family]
    s_ck, s_diag, s_ident = S + "/" + ck_name, S + "/%s_diagnostics.json" % family, S + "/identity.json"
    a_meta, a_ck = A + "/best_model.meta.json", A + "/" + ck_name

    ck = src.read("checkpoint", s_ck)
    try:
        diag = json.loads(src.read("chapter14_report", s_diag).decode("utf-8"))
        ident = src.json("stage_identity", s_ident)
        side = src.json("sidecar", a_meta)
    except (UnicodeDecodeError, ValueError) as exc:
        raise ExtractError("corrupt JSON artifact: %s: %s" % (type(exc).__name__, exc))
    if not (isinstance(diag, dict) and isinstance(ident, dict) and isinstance(side, dict)):
        raise ExtractError("diagnostics, identity, or sidecar is not a JSON object")
    a_ck_bytes = src.read("archived_checkpoint", a_ck)
    commit, seed_txt, log_path = run_identity(src, exp_id, folder, run_log)

    ck_sha = sha256_bytes(ck)
    rel = lambda p: p[len(base) + 1:] if p.startswith(base + "/") else p  # noqa: E731
    checks = [
        {"check": "identity.json checkpoint_sha256 == stage checkpoint",
         "ok": ident.get("checkpoint_sha256") == ck_sha},
        {"check": "identity.json report_sha256 == stage Chapter 14 report",
         "ok": ident.get("report_sha256") == sha256_bytes(src.read("chapter14_report", s_diag))},
        {"check": "identity.json model_type == family", "ok": ident.get("model_type") == family},
        {"check": "sidecar model_type == family", "ok": side.get("model_type") == family},
        {"check": "sidecar step5_identity.checkpoint_sha256 == stage checkpoint",
         "ok": _as_dict(side.get("step5_identity")).get("checkpoint_sha256") == ck_sha},
        {"check": "archived checkpoint == stage checkpoint", "ok": sha256_bytes(a_ck_bytes) == ck_sha},
        {"check": "Chapter 14 report model_type == family", "ok": diag.get("model_type") == family},
    ]
    if "checkpoint_sha256" in diag:
        checks.append({"check": "Chapter 14 report checkpoint_sha256 == stage checkpoint",
                       "ok": diag["checkpoint_sha256"] == ck_sha})
    code_label = CODE_LABELS.get(commit, "unknown")

    hp = side.get("hyperparameters")
    ffs = side.get("final_fit_settings")
    side_src = rel(a_meta)
    selected_extra = {}
    optuna_obj = side.get("optuna")
    if isinstance(optuna_obj, dict) and isinstance(optuna_obj.get("best_trial_number"), int) \
            and not isinstance(optuna_obj.get("best_trial_number"), bool):
        selected_extra["optuna_best_trial"] = optuna_obj["best_trial_number"]
    hp_clean = strip_nulls(hp, "value", []) if isinstance(hp, dict) else {}
    if isinstance(hp, dict) and hp_clean:
        selected = stage_value(hp, side_src + ":hyperparameters (Optuna best-trial choice)", **selected_extra)
    else:
        # s161t (attack finding 5): an absent or empty key is not a recorded empty choice.
        selected = nr("sidecar %s has no hyperparameters object (%s)"
                      % (side_src, "empty" if isinstance(hp, dict) else "absent" if hp is None else type(hp).__name__))
    if family == "xgboost":
        configured = nr("no record of the settings passed to the XGBoost trainer (no final_fit_settings for XGBoost)",
                        "B121; " + S154A + " never-captured item 5")
    elif isinstance(ffs, dict) and isinstance(ffs.get("chosen"), dict) and strip_nulls(ffs["chosen"], "value", []):
        cv = dict(ffs["chosen"])
        configured = stage_value(cv, side_src + ":final_fit_settings.chosen (settings handed to the final fit, R-22)")
        if isinstance(ffs.get("overrides"), dict):
            configured["overrides"] = strip_nulls(ffs["overrides"], "overrides", [])
    elif code_label == "PRE":
        configured = nr("the PRE code wrote no record of the settings it passed to the trainer "
                        "(final_fit_settings did not exist)", S154A + " never-captured item 6")
    else:
        configured = nr("sidecar has no final_fit_settings.chosen")

    topology = {"status": "not_applicable", "reason": "tree ensemble; no layer topology", "evidence": "none",
                "layers": [], "weights": na("tree ensemble; no layer weight tensors (contract v1.3)")}
    ck_src = rel(s_ck)
    if family == "neural_net":
        shapes, meta, wstats = load_nn_checkpoint(ck)
        wrapper_sha = src.manifest.get((base.rstrip("/") + "/models/wrappers/neural_net_wrapper.py").lstrip("/"),
                                       "not listed")
        wnote = "%s; manifest sha256 of that code copy %s" % (NN_LAYOUT_CODE, wrapper_sha[:12])
        topology, hidden = nn_topology(shapes, meta, ck_src, wnote, stats=wstats)
        eff = {"hidden_layers": hidden, "input_features": topology["layers"][0]["width"],
               "output_width": topology["layers"][-1]["width"]}
        for k in ("dropout", "use_leaky_relu", "normalize_features", "best_epoch", "feature_count"):
            if k in meta and meta[k] is not None:
                eff[k] = meta[k]
        ck_hidden = meta.get("hidden_layers")
        effective = stage_value(eff, ck_src + " (tensor shapes for widths; checkpoint keys for the rest)",
                                absent_from_artifact={"keys": ["learning_rate", "batch_size", "epochs", "optimizer",
                                                               "weight_decay", "early_stopping_patience"],
                                                      "reason": "a .pth holds weights and constructor arguments, "
                                                                "not optimizer or loop settings"})
        effective["checks"] = [{"check": "checkpoint key hidden_layers == widths from tensor shapes",
                                "ok": isinstance(ck_hidden, (list, tuple)) and list(ck_hidden) == hidden}]
        if "dropout" in eff:
            effective["checks"].append({"check": "checkpoint key dropout is a number from 0 to 1",
                                        "ok": o2v.finite(eff["dropout"]) is not None and 0 <= eff["dropout"] <= 1})
        if "feature_count" in eff:
            effective["checks"].append({"check": "checkpoint key feature_count == input width from tensor shapes",
                                        "ok": eff["feature_count"] == eff["input_features"]})
        failed = [c["check"] for c in effective["checks"] if not c["ok"]]
        if topology["status"] != "recorded" or failed:
            effective["status"] = "invalid"
            effective["value"] = None
            effective["reason"] = ("widths taken from a checkpoint whose topology is invalid: " + topology["reason"]
                                   if topology["status"] != "recorded" else "failed: " + "; ".join(failed))
        retained = na("a neural net has no trimming stage; the checkpoint is the restored best epoch "
                      "(effective.best_epoch)")
    elif family == "catboost":
        cb = _lib("catboost")
        model = cb.CatBoost()
        model.load_model(blob=ck)
        p = model.get_all_params()
        keys = ("iterations", "depth", "learning_rate", "l2_leaf_reg", "loss_function", "random_seed",
                "task_type", "use_best_model", "bootstrap_type", "border_count", "grow_policy")
        ev_cb = {k: p[k] for k in keys if p.get(k) is not None} if isinstance(p, dict) else {}
        if ev_cb:
            effective = stage_value(ev_cb,
                                    ck_src + " (catboost load_model + get_all_params, catboost %s)" % cb.__version__)
        else:
            effective = status(None, "invalid", source=ck_src, reason="catboost get_all_params returned no recognised keys")
        rv = {"tree_count": int(model.tree_count_)}
        bi = model.get_best_iteration()
        if bi is not None:
            rv["best_iteration_in_model"] = int(bi)
        retained = stage_value(rv, ck_src + " (tree_count_ after best-model trimming)")
    elif family == "lightgbm":
        params, trees, head = lgb_text(ck)
        keys = ("num_iterations", "max_depth", "learning_rate", "num_leaves", "bagging_fraction", "bagging_freq",
                "feature_fraction", "min_data_in_leaf", "lambda_l1", "lambda_l2", "objective", "seed",
                "device_type", "early_stopping_round", "boosting")
        ev_lgb = {k: _num(params[k]) for k in keys if k in params}
        if not params:
            effective = status(None, "invalid", source=ck_src, reason="no parameters: section in the LightGBM model text")
        elif not ev_lgb:
            effective = status(None, "invalid", source=ck_src,
                               reason="LightGBM parameters: section has no recognised hyperparameter keys")
        else:
            effective = stage_value(ev_lgb,
                                    ck_src + " (model text 'parameters:' section)",
                                    precision_note="the model text prints floats to 6 significant digits")
        retained = stage_value({"trees_in_model_file": trees}, ck_src + " (count of Tree= blocks)")
    else:
        try:
            x = json.loads(ck.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            x = None
            why = "model JSON could not be parsed (%s: %s)" % (type(exc).__name__, exc)
            effective = status(None, "invalid", source=ck_src, reason=why)
            retained = status(None, "invalid", source=ck_src, reason=why)
        # s167a (attack s165d finding 7): a model JSON with no learner section (e.g. "{}") records nothing.
        if x is not None and not (isinstance(x, dict) and isinstance(x.get("learner"), dict) and x["learner"]):
            x = None
            why = "model JSON has no learner section; nothing to read"
            effective = status(None, "invalid", source=ck_src, reason=why)
            retained = status(None, "invalid", source=ck_src, reason=why)
    if family == "xgboost" and x is not None:
        L = x["learner"]
        gb = L.get("gradient_booster") if isinstance(L.get("gradient_booster"), dict) else {}
        gb_model = gb.get("model") if isinstance(gb.get("model"), dict) else {}
        gbp = gb_model.get("gbtree_model_param") if isinstance(gb_model.get("gbtree_model_param"), dict) else {}
        lmp = L.get("learner_model_param") if isinstance(L.get("learner_model_param"), dict) else {}
        obj = L.get("objective") if isinstance(L.get("objective"), dict) else {}
        ver = x.get("version")
        ver_str = ".".join(str(v) for v in ver) if isinstance(ver, list) else ""
        ev = {"booster": gb.get("name"), "objective": obj.get("name"),
              "num_feature": _num(lmp.get("num_feature")), "base_score": _num(lmp.get("base_score")),
              "num_parallel_tree": _num(gbp.get("num_parallel_tree")),
              "xgboost_version": ver_str}
        ev_clean = {k: v for k, v in ev.items() if v not in (None, "")}
        if ev_clean:
            effective = stage_value(ev_clean, ck_src + " (model JSON learner section)",
                                    absent_from_artifact={"keys": ["max_depth", "learning_rate", "subsample",
                                                                   "colsample_bytree", "n_estimators", "tree_method",
                                                                   "device", "random_state"],
                                                          "reason": "save_model does not store training parameters "
                                                                    "(B121; %s never-captured item 5)" % S154A})
        else:
            effective = status(None, "invalid", source=ck_src,
                               reason="model JSON learner section has no readable booster or parameter fields")
        nt = _num(gbp.get("num_trees"))
        if isinstance(nt, int) and not isinstance(nt, bool) and nt >= 0:
            retained = stage_value({"num_trees": nt}, ck_src + " (gbtree_model_param.num_trees)")
        else:
            retained = status(None, "invalid", source=ck_src,
                              reason="model JSON has no valid gbtree_model_param.num_trees")
    selected, configured, effective, retained = (
        usable_stage(b, family) for b in (selected, configured, effective, retained))
    if isinstance(ffs, dict):
        step5_cross_check(effective, ffs, side_src + ":final_fit_settings", family)
    built = _as_dict(effective.get("value")).get(o2v.BUILT_ROUNDS.get(family))
    rv = _as_dict(retained.get("value"))
    kept, best = rv.get(o2v.KEPT_TREES.get(family)), rv.get("best_iteration_in_model")
    if o2v.is_int(built) and o2v.is_int(kept) and kept > built:
        retained = status(None, "invalid", source=ck_src, reason="the model file holds %d trees of %d built" % (kept, built))
    elif o2v.is_int(built) and o2v.is_int(best) and best >= built:
        retained = status(None, "invalid", source=ck_src,
                          reason="the model file names step %d as best, of %d built" % (best, built))

    # split and data identity
    sp = side.get("step5_split")
    if isinstance(sp, dict):
        sp_clean = strip_nulls(sp, "value", [])
        split = stage_value(sp, side_src + ":step5_split") if sp_clean else nr("sidecar %s has an empty step5_split object" % side_src)
        seed_val = sp.get("seed")
        if seed_val is None:
            split_seed = nr("sidecar %s step5_split has no seed" % side_src)
        elif isinstance(seed_val, bool) or not isinstance(seed_val, int) or not 0 <= seed_val < 2 ** 32:
            # The value is never copied into the reason: text here could carry a seed list (Beta R5 Q2).
            split_seed = status(None, "invalid", source=side_src + ":step5_split.seed",
                                reason="step5_split.seed is not an integer in [0, 2**32) (found %s)" % type(seed_val).__name__)
        else:
            split_seed = status(seed_val, "recorded",
                                source=side_src + ":step5_split.seed (%s)" % sp.get("seed_source", "not stated"))
    else:
        reason = "PRE code drew the split with the unseeded global RNG; no seed or indices written"
        if seed_txt == "<none>":
            reason += " (run log: split_seed=<none>)"
        split = nr(reason, S154A + " Split section")
        split_seed = nr(reason, S154A + " Split section")
    dc = _as_dict(side.get("data_context"))
    ti = _as_dict(dc.get("training_input"))
    sf_sha = ti.get("file_sha256")
    if isinstance(sf_sha, str) and o2v.HEX64_RE.fullmatch(sf_sha):
        surv_sha = status(sf_sha, "recorded", source=side_src + ":data_context.training_input.file_sha256")
    elif sf_sha is not None:
        surv_sha = status(None, "invalid", source=side_src + ":data_context.training_input.file_sha256",
                          reason="file_sha256 %r is not 64 hex" % (sf_sha,))
    else:
        surv_sha = nr("sidecar has no data_context.training_input.file_sha256")

    def _window_field(wkey):
        if wkey not in dc:
            return nr("sidecar has no data_context.%s" % wkey)
        wv = dc[wkey]
        if not isinstance(wv, dict):
            return status(None, "invalid", source=side_src + ":data_context." + wkey,
                          reason="data_context.%s is %s, expected object"
                          % (wkey, "null" if wv is None else type(wv).__name__))
        if not wv:
            return nr("sidecar data_context.%s is empty" % wkey)
        cleaned = strip_nulls(wv, wkey, [])
        if (not cleaned or any(k not in ("start_draw", "end_draw", "draw_count")
                               or not o2v.is_int(v) or v < 0 for k, v in cleaned.items())
                or cleaned.get("start_draw", 0) > cleaned.get("end_draw", cleaned.get("start_draw", 0))):
            return status(None, "invalid", source=side_src + ":data_context." + wkey,
                          reason="data_context.%s has malformed window fields (%r)" % (wkey, wv))
        return cleaned

    data_identity = {
        "survivor_file_sha256": surv_sha,
        "n_features": count_or_missing(_as_dict(side.get("feature_schema")).get("feature_count"),
                                       "sidecar feature_schema.feature_count"),
        "n_survivors": count_or_missing(_as_dict(dc.get("survivor_source")).get("survivor_count"),
                                        "sidecar data_context.survivor_source.survivor_count"),
        "training_window": _window_field("training_window"),
        "holdout_window": _window_field("holdout_window"),
        "split": split,
    }
    n_features = data_identity["n_features"]
    width = (topology["layers"][0]["width"] if topology["status"] == "recorded"
             else _as_dict(effective.get("value")).get("num_feature"))
    if o2v.is_int(width) and o2v.is_int(n_features) and n_features != width:
        data_identity["n_features"] = status(None, "invalid", source=side_src + ":feature_schema.feature_count",
                                             reason="the sidecar says %d features, the checkpoint's input layer "
                                                    "has %d" % (n_features, width))

    tinfo = _as_dict(side.get("training_info"))
    pub_at = ident.get("published_at")
    st_at = tinfo.get("started_at")
    if not (isinstance(pub_at, str) and pub_at.strip()):
        completed = nr("identity.json has no valid published_at")
    elif o2v.parse_iso(pub_at) is None or o2v.parse_iso(pub_at) > o2v.parse_iso(extracted_at):
        completed = status(None, "invalid", source=rel(s_ident) + ":published_at",
                           reason="published_at %r is not an ISO time with a zone before this extraction" % pub_at)
    else:
        completed = status(pub_at, "recorded", source=rel(s_ident) + ":published_at")
    time_block = {
        "measured_at": nr("the Chapter 14 rows carry no per-sample timestamps"),
        "artifact_completed_at": completed,
        "training_started_at_local": status(st_at, "recorded",
                                            source=side_src + ":training_info.started_at (local time, no zone)")
        if o2v.local_time(st_at) is not None else nr("sidecar has no valid training_info.started_at"),
        "extracted_at": status(extracted_at, "recorded", source="extractor clock"),
        "copied_at": nr("recorded outside the record, in copy_receipt.json, so the record hash stays fixed"),
    }
    has_hist = bool(glob.glob(os.path.join(source_root, base.lstrip("/"), "diagnostics_outputs", "history",
                                           family + "_*.json")))
    ms = measurements(exp_id, family, diag, rel(s_diag), side, side_src)

    rec = {
        "schema_version": o2v.SCHEMA,
        "classification": "historical",
        "experiment_id": exp_id,
        "family": family,
        "source_identity": {
            "run": run_label, "experiment_folder": folder,
            "code_commit": commit[:7] if commit else "unknown",
            "code_commit_full": status(commit, "recorded", source=rel(log_path))
            if isinstance(commit, str) and o2v.HEX40_RE.fullmatch(commit)
            else nr("no commit line in %s" % run_log),
            "code_label": code_label, "code_label_source": CODE_LABEL_SOURCE,
            "checkpoint_file": ck_name, "checkpoint_sha256": ck_sha,
            "step5_run_id": text_or(ident.get("run_id"), "unknown"),
            "model_id": text_or(ident.get("model_id"), "unknown"),
            "fit": status("final_fit", "recorded", source=rel(s_ident) + " (stage checkpoint of the compare run)"),
            "trial": na("final fit, not an Optuna trial"),
            "split_seed": split_seed,
        },
        "data_identity": data_identity,
        "time": time_block,
        "provenance": {
            "original_artifacts": src.used,
            "original_verified": src.verified(),
            "identity_checks": checks,
            "identity_consistent": all(c["ok"] for c in checks),
            "extractor": extractor,
        },
        "configuration": {"selected": selected, "configured": configured, "effective": effective,
                          "retained": retained},
        "topology": topology,
        "measurements": ms,
        "missing": missing_items(family, code_label, has_hist),
    }
    if has_hist:
        rec["available_not_ingested"] = [{"name": "chapter14_health_check_history",
                                          "path": base + "/diagnostics_outputs/history/",
                                          "reason": "present for this run; not read by extractor v1"}]
    history = training_history(family, diag, rel(s_diag))
    if history is not None:
        missing = rec["missing"]
        rec["training_history"] = history
        if history["status"] == "recorded":
            rec["missing"] = [m for m in rec["missing"] if m["status"] != "not_recorded"
                              or m["name"] not in o2v.HISTORY_MISSING]
        size = len(canonical(rec))
        if size > o2v.RECORD_MAX_BYTES:         # the history goes, the rest of the record stays
            rec["missing"] = missing
            rec["training_history"] = status(
                None, "invalid", source=rel(s_diag) + ":training_curves",
                reason="with it the record has %d bytes, over the record limit of %d" % (size, o2v.RECORD_MAX_BYTES))
        if rec["training_history"]["status"] != "recorded":     # the usual reasons speak of a run without the switch
            why = "the report holds a training history, but it is not taken: " + rec["training_history"]["reason"]
            rec["missing"] = [{"name": m["name"], "status": m["status"], "reason": why}
                              if m["name"] in o2v.HISTORY_MISSING and m["status"] == "not_recorded" else m for m in missing]
    return rec


# --------------------------------------------------------------------------- driver

def extractor_identity():
    with open(os.path.abspath(__file__), "rb") as fh:
        script_sha = sha256_bytes(fh.read())
    commit, dirty = "unknown", "unknown"
    try:
        commit = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True,
                                timeout=20).stdout.strip() or "unknown"
        st = subprocess.run(["git", "-C", REPO, "status", "--porcelain", "--", SCRIPT_REL], capture_output=True,
                            text=True, timeout=20).stdout.strip()
        dirty = "uncommitted changes to the script" if st else "script as committed"
    except (OSError, subprocess.SubprocessError):
        pass
    return {"script": SCRIPT_REL, "git_commit": commit, "script_state": dirty,
            "script_sha256": script_sha, "contract_version": o2v.CONTRACT_VERSION}


def resolve_out_dir(out_arg, config_path=DEFAULT_CONFIG_PATH):
    """Resolve --out from CLI, TFM_O2_BUILD_DIR env var, or JSON configuration (no hardcoded path)."""
    if out_arg is not None:
        cleaned = str(out_arg).strip()
        if not cleaned:
            raise ExtractError("--out must not be whitespace")
        return os.path.expanduser(cleaned)
    env_out = os.environ.get("TFM_O2_BUILD_DIR", "").strip()
    if env_out:
        return os.path.expanduser(env_out)
    try:
        with open(config_path, "rb") as fh:
            cfg = json.loads(fh.read().decode("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise ExtractError("no --out given and config %s unreadable: %s" % (config_path, exc))
    val = cfg.get("out_dir") if isinstance(cfg, dict) else None
    if not isinstance(val, str) or not val.strip():
        raise ExtractError("config %s missing non-empty 'out_dir' for --out default" % config_path)
    return os.path.expanduser(val.strip())


def canonical(rec):
    return (json.dumps(rec, indent=1, sort_keys=False, allow_nan=False, ensure_ascii=False) + "\n").encode("utf-8")


def run(args):
    manifest, man_sha = load_manifest(args.manifest)
    expected = o2v.CONTRACT_MANIFEST_SHA256
    man_ok = man_sha == expected
    if not man_ok:
        print("WARNING: manifest sha256 %s != contract value %s; every record will be original_verified=false"
              % (man_sha, expected), flush=True)
    exps = [e for e in EXPERIMENTS if not args.only or e[0] in args.only]
    if args.only and len(exps) != len(set(args.only)):
        raise ExtractError("unknown experiment in --only: %s" % sorted(set(args.only) - {e[0] for e in exps}))
    families = [f for f in FAMILIES if not args.family or f in args.family]
    cfg_path = getattr(args, "config", DEFAULT_CONFIG_PATH)
    out = os.path.abspath(resolve_out_dir(args.out, cfg_path))
    recdir = os.path.join(out, "records")
    if os.path.exists(recdir):
        if not args.replace:
            raise ExtractError("%s exists; pass --replace to rebuild it" % recdir)
        shutil.rmtree(recdir)
    for n in ("cache_manifest.json", "cache_manifest.json.sha256", "SHA256SUMS"):
        if os.path.exists(os.path.join(out, n)):
            os.remove(os.path.join(out, n))
    os.makedirs(recdir)
    extractor = extractor_identity()
    extractor["source_root"] = os.path.abspath(args.source_root)
    extractor["manifest_path"] = os.path.abspath(args.manifest)
    extractor["manifest_sha256"] = man_sha
    if not (args.out or "").strip() and not os.environ.get("TFM_O2_BUILD_DIR", "").strip() and os.path.isfile(cfg_path):
        with open(cfg_path, "rb") as fh:
            extractor["config_path"] = os.path.abspath(cfg_path)
            extractor["config_sha256"] = sha256_bytes(fh.read())
    extracted_at = now_iso()
    entries, failures = [], []
    for exp in exps:
        for fam in families:
            src = Sources(args.source_root, manifest, man_sha, man_ok, expected)
            try:
                rec = build_record(exp, fam, src, args.source_root, extractor, extracted_at)
            except Exception as exc:  # noqa: BLE001 - one bad artifact (incl. a weights_only refusal)
                # fails its own record only; it is reported and the run exits 1.
                failures.append("%s/%s: %s: %s" % (exp[0], fam, type(exc).__name__, exc))
                print("FAIL %s/%s: %s" % (exp[0], fam, exc), flush=True)
                continue
            probs = o2v.record_problems(rec, exp[0], fam)
            if probs:
                failures.append("%s/%s: contract: %s" % (exp[0], fam, "; ".join(probs[:5])))
                print("CONTRACT FAIL %s/%s: %s" % (exp[0], fam, probs[:5]), flush=True)
                continue
            data = canonical(rec)
            if len(data) > o2v.RECORD_MAX_BYTES:
                failures.append("%s/%s: %d bytes over the record limit" % (exp[0], fam, len(data)))
                continue
            rel = "records/%s/%s.json" % (exp[0], fam)
            os.makedirs(os.path.join(out, "records", exp[0]), exist_ok=True)
            with open(os.path.join(out, rel), "wb") as fh:
                fh.write(data)
            entries.append({"path": rel, "sha256": sha256_bytes(data), "bytes": len(data)})
            print("ok %-14s %-10s %7d bytes original_verified=%s identity_consistent=%s"
                  % (exp[0], fam, len(data), rec["provenance"]["original_verified"],
                     rec["provenance"]["identity_consistent"]), flush=True)
    man = {"schema_version": o2v.SCHEMA, "contract_version": o2v.CONTRACT_VERSION, "built_at": extracted_at,
           "builder": "%s @ %s (%s)" % (SCRIPT_REL, extractor["git_commit"][:12], extractor["script_state"]),
           "builder_script_sha256": extractor["script_sha256"],
           "source_manifest": {"name": MANIFEST_NAME, "sha256": man_sha, "matches_contract": man_ok},
           "records": entries}
    probs = o2v.manifest_problems(man)
    if probs:
        raise ExtractError("cache_manifest.json would break the contract: " + "; ".join(probs[:5]))
    mbytes = (json.dumps(man, indent=1) + "\n").encode("utf-8")
    with open(os.path.join(out, "cache_manifest.json"), "wb") as fh:
        fh.write(mbytes)
    msha = sha256_bytes(mbytes)
    with open(os.path.join(out, "cache_manifest.json.sha256"), "w") as fh:
        fh.write("%s  cache_manifest.json\n" % msha)
    with open(os.path.join(out, "SHA256SUMS"), "w") as fh:
        fh.write("%s  cache_manifest.json\n" % msha)
        for e in entries:
            fh.write("%s  %s\n" % (e["sha256"], e["path"]))
    total = sum(e["bytes"] for e in entries) + len(mbytes)
    print("records written: %d; failures: %d; cache bytes %d; cache_manifest sha256 %s"
          % (len(entries), len(failures), total, msha), flush=True)
    if total > o2v.CACHE_MAX_BYTES:
        failures.append("cache %d bytes over the 100 MB limit" % total)
    for f in failures:
        print("  " + f, flush=True)
    return 1 if failures else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="O2 Step 5 observation-record extractor (offline, read-only)")
    ap.add_argument("--manifest", required=True, help="path to " + MANIFEST_NAME)
    ap.add_argument("--source-root", default="/", help="read the originals below this root (default /)")
    ap.add_argument("--config", default=DEFAULT_CONFIG_PATH,
                    help="path to JSON config holding default out_dir")
    ap.add_argument("--out", default=None,
                    help="output build folder (default: TFM_O2_BUILD_DIR env or config out_dir)")
    ap.add_argument("--only", action="append", help="experiment id (repeatable)")
    ap.add_argument("--family", action="append", choices=FAMILIES)
    ap.add_argument("--replace", action="store_true", help="rebuild <out>/records if it exists")
    args = ap.parse_args(argv)
    try:
        return run(args)
    except ExtractError as exc:
        print("ERROR: %s" % exc, file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())

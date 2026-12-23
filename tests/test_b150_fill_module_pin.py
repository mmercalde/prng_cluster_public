"""[B150 s525a] Pin of the NN input fill code against the fill-policy identity (attack s518a F3; owner 2026-12-21 5:23 PM
block, item 2: "Land tests_s518a.py with the package and the test that pins the sha of utils/nn_nan_fill.py").

Why: the Step 5 fit identity (_s115_fit_identity) carries nn_nan_fill_policy = "<B150_NN_FILL_POLICY>@v<VERSION>"
(meta_prediction_optimizer_anti_overfit.py). A study is reused only when that value matches. Nothing in the code ties
the version to utils/nn_nan_fill.py, so a change to the fill code without a version bump would let a new run reuse a
study whose trials were scored under the old fill. This test makes that change visible: it pins the module's sha256
together with the policy name, the version and the module's own NAN_FILL_POLICY.

Reads source text only (ast); imports nothing from the tree. B150_ROOT=<dir> checks another tree (a mutant farm).
Nothing here measures hit rate.
"""
import ast
import hashlib
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ["B150_ROOT"]).resolve() if os.environ.get("B150_ROOT") else REPO

# ---- THE PIN. Update all four together, and only after following WHAT_TO_DO below. ----
PINNED_FILL_MODULE_SHA256 = "db75df1d5fdb60f1f384a53ac885477b7dc802b71a3901ba44afbd20cb525613"
PINNED_B150_NN_FILL_POLICY = "train_mean"
PINNED_B150_NN_FILL_POLICY_VERSION = 1
PINNED_NAN_FILL_POLICY = "train_mean"

WHAT_TO_DO = (
    "utils/nn_nan_fill.py or the B150 fill-policy constants changed since this pin was set. Before updating the pin:\n"
    "  1. Decide whether the change alters what a fold trains on (the filled values, the statistics, the zero "
    "columns, or which cells are filled).\n"
    "  2. If it does, bump B150_NN_FILL_POLICY_VERSION in meta_prediction_optimizer_anti_overfit.py (and the policy "
    "names if the policy itself changed), so no NN study scored under the old fill is reused.\n"
    "  3. Then update PINNED_* in tests/test_b150_fill_module_pin.py to the new sha256 and values.\n"
    "A version bump with the module unchanged also needs a pin update, with its reason in the commit."
)


def _module_constants(path, names):
    tree = ast.parse(path.read_text(), filename=str(path))
    found = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in names:
                assert node.targets[0].id not in found, f"{node.targets[0].id} assigned twice at module level"
                found[node.targets[0].id] = ast.literal_eval(node.value)
    missing = set(names) - set(found)
    assert not missing, f"{path.name}: module-level constants not found: {sorted(missing)}"
    return found


def test_fill_module_sha_and_policy_constants_are_pinned_together():
    fill_path = ROOT / "utils" / "nn_nan_fill.py"
    mpo_path = ROOT / "meta_prediction_optimizer_anti_overfit.py"
    now = {
        "sha256(utils/nn_nan_fill.py)": hashlib.sha256(fill_path.read_bytes()).hexdigest(),
        **_module_constants(mpo_path, ("B150_NN_FILL_POLICY", "B150_NN_FILL_POLICY_VERSION")),
        **_module_constants(fill_path, ("NAN_FILL_POLICY",)),
    }
    pinned = {
        "sha256(utils/nn_nan_fill.py)": PINNED_FILL_MODULE_SHA256,
        "B150_NN_FILL_POLICY": PINNED_B150_NN_FILL_POLICY,
        "B150_NN_FILL_POLICY_VERSION": PINNED_B150_NN_FILL_POLICY_VERSION,
        "NAN_FILL_POLICY": PINNED_NAN_FILL_POLICY,
    }
    changed = {k: (pinned[k], now[k]) for k in pinned if now[k] != pinned[k]}
    assert not changed, "B150 fill pin red: " + "; ".join(
        f"{k}: pinned {a!r}, now {b!r}" for k, (a, b) in changed.items()) + "\n" + WHAT_TO_DO


def test_identity_policy_name_is_the_fill_module_policy_name():
    mpo = _module_constants(ROOT / "meta_prediction_optimizer_anti_overfit.py", ("B150_NN_FILL_POLICY",))
    nf = _module_constants(ROOT / "utils" / "nn_nan_fill.py", ("NAN_FILL_POLICY",))
    assert mpo["B150_NN_FILL_POLICY"] == nf["NAN_FILL_POLICY"], (
        "the fit identity's policy name and utils/nn_nan_fill.NAN_FILL_POLICY differ\n" + WHAT_TO_DO)

"""[s475a measurement harness only; extends s470a's] (1) CatBoost on CPU (Step 5 asks for task_type GPU when its
device is cuda:0 and this run has CUDA_VISIBLE_DEVICES=''); (2) in train_single_trial.py processes only, a fixed
torch seed at start, so BASE and NEW NN fits on the same rows can be compared weight for weight. Same in every case."""
import sys as _sys
try:
    import catboost as _cb
    _orig = _cb.CatBoostRegressor

    class _CPUCat(_orig):
        def __init__(self, *a, **k):
            k["task_type"] = "CPU"
            k.pop("devices", None)
            super().__init__(*a, **k)
    _cb.CatBoostRegressor = _CPUCat
except Exception:
    pass
if _sys.argv and _sys.argv[0].endswith("train_single_trial.py"):
    try:
        import torch as _t
        _t.manual_seed(0)
        _t.set_num_threads(1)
    except Exception:
        pass

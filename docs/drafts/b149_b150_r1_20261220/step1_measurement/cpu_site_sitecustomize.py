"""[s470a measurement harness only] CatBoost on CPU: Step 5 asks for task_type GPU when its device is cuda:0 (the
compare children's default) and this run has CUDA_VISIBLE_DEVICES=''. Same patch for every case."""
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

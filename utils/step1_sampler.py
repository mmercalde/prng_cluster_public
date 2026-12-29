"""[STEP1 SAMPLER] Which Optuna sampler a Step 1 screen run uses (owner, 2026-12-03 21:12:
"Bayesian for the first run, and wire random in alongside it").

The study body is shared (window_optimizer_bayesian.run_optimization). The two operator-chosen
entrypoints are the ones in window_optimizer_bayesian.SAMPLER_ENTRYPOINTS:

    optuna_bayesian        TPESampler, the default; the bayesian route is unchanged
    optuna_random_control  RandomSampler(seed), uniform over the same declared bounds

Scope: the random sampler is accepted only on the Step 1 cheap-screen path (a screen
--step1-objective, which itself needs --derived-anchor-domain, --anchor-holdout-guard and
--screen-config, so every refusal of the screen and of Brief II applies). It is refused, never
ignored, everywhere else. Nothing here reads an advisor or WATCHER: the operator selects it.

ASCII only. No GPU, no I/O.
"""
from typing import List, Optional

STEP1_SAMPLER_DEFAULT = "optuna_bayesian"
STEP1_SAMPLER_RANDOM = "optuna_random_control"
STEP1_SAMPLERS = (STEP1_SAMPLER_DEFAULT, STEP1_SAMPLER_RANDOM)
# Optuna's RandomSampler (numpy RandomState) accepts seeds 0..2**32-1 only. A seed outside this
# range is refused by the validator, before fleet or dataset verification (fix s90df #1).
STEP1_SAMPLER_SEED_MAX = 2 ** 32 - 1

# label -> the optuna sampler class the label claims. run_optimization refuses a mismatch
# before the study is created (check_sampler_label).
EXPECTED_SAMPLER_CLASS = {
    STEP1_SAMPLER_DEFAULT: "TPESampler",
    STEP1_SAMPLER_RANDOM: "RandomSampler",
}


class Step1SamplerError(ValueError):
    """A Step 1 sampler setting refused before any study or dispatch."""


def validate_step1_sampler(name, seed=None, *, where: str = "step1_sampler") -> str:
    """The setting's one validator. Returns the name. The random sampler needs an explicit
    integer seed (recorded as sampler_seed); the default takes none, because the bayesian
    route constructs TPESampler(seed=None) and a seed would be ignored (refused instead)."""
    if not isinstance(name, str) or name not in STEP1_SAMPLERS:
        raise Step1SamplerError(f"{where}: step1_sampler={name!r} is not one of "
                                f"{', '.join(STEP1_SAMPLERS)}")
    if name == STEP1_SAMPLER_RANDOM:
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise Step1SamplerError(f"{where}: step1_sampler={name!r} needs an explicit "
                                    f"non-negative integer seed (got {seed!r}); an unseeded "
                                    f"random study cannot be reproduced or recorded")
        if seed > STEP1_SAMPLER_SEED_MAX:
            raise Step1SamplerError(f"{where}: step1_sampler={name!r} seed {seed} is above "
                                    f"{STEP1_SAMPLER_SEED_MAX} (2**32 - 1), the largest seed "
                                    f"the Optuna RandomSampler accepts")
    elif seed is not None:
        raise Step1SamplerError(f"{where}: a sampler seed ({seed!r}) is read only with "
                                f"step1_sampler={STEP1_SAMPLER_RANDOM!r} (refused rather "
                                f"than ignored)")
    return name


def step1_sampler_refusals(name: str, *, step1_objective: str, strategy_name: Optional[str],
                           resume_study: bool = False, step1_search_id: str = "",
                           config_file: Optional[str] = None) -> List[str]:
    """Why a non-default sampler is refused for this run; empty list = allowed. The default
    sampler is never refused here. Brief II's own edges (route, n_parallel, resume_checkpoint,
    config file) are enforced by Brief II, which every screen run needs. The config_file
    refusal below is a backstop for a direct caller that passes config_file: on the CLI,
    Brief II refuses --config-file first (window_optimizer.py main), so this line does not
    fire there, and hops 2 and 3 do not pass config_file at all."""
    if name == STEP1_SAMPLER_DEFAULT:
        return []
    why = []
    if step1_objective == "bidirectional_count":
        why.append("it is wired only through the cheap-screen path (needs a screen "
                   "--step1-objective)")
    if strategy_name != "bayesian":
        why.append(f"--strategy {strategy_name} (the random sampler runs inside the Optuna "
                   f"study route, selected by --strategy bayesian)")
    if resume_study:
        why.append("--resume-study (a resumed study may hold trials another sampler chose)")
    if step1_search_id:
        why.append("--step1-search-id (the Step 1 search record carries no sampler class; "
                   "refused rather than recorded as the default sampler)")
    if config_file:
        why.append("--config-file (that route runs no search)")
    return why


def build_sampler_entrypoint(name: str, seed, inner):
    """The Optuna entrypoint for `name`. Default: returns `inner` (the OptunaBayesianSearch
    that BayesianOptimization built), untouched. Random: an OptunaRandomSearch carrying the
    same pruning and n_parallel settings as `inner` and the operator's seed."""
    if name == STEP1_SAMPLER_DEFAULT:
        return inner
    validate_step1_sampler(name, seed, where="build_sampler_entrypoint")
    if inner is None:
        raise Step1SamplerError("build_sampler_entrypoint: no Optuna entrypoint was "
                                "constructed (optuna missing); refused before any study")
    from window_optimizer_bayesian import SAMPLER_ENTRYPOINTS
    cls = SAMPLER_ENTRYPOINTS[name]
    return cls(n_startup_trials=inner.n_startup_trials, seed=seed,
               enable_pruning=inner.enable_pruning, n_parallel=inner.n_parallel)


def _seed_state_matches(sampler, seed) -> bool:
    """True when the sampler's own RNG is in the state `seed` gives it before any draw.
    Optuna keeps the seed in a LazyRandomState (sampler._rng); its inner numpy RandomState
    is None when the sampler was built unseeded. Read without drawing."""
    lazy = getattr(sampler, "_rng", None)
    if lazy is None or not hasattr(lazy, "_rng"):
        return False
    state = lazy._rng
    if seed is None:
        return state is None
    if state is None:
        return False
    import numpy as np
    try:
        ref = np.random.RandomState(seed).get_state()
    except (ValueError, TypeError):
        return False
    got = state.get_state()
    return bool(np.array_equal(got[1], ref[1]) and got[2] == ref[2])


def check_sampler_label(sampler, sampler_metadata) -> None:
    """Refuse a record that does not describe the sampler object. Called by run_optimization
    before any study is created. A known entrypoint label must name its own sampler class
    (the optuna class itself; a subclass or a same-named class elsewhere is refused), carry
    sampler_class, and record the seed the sampler object holds (an unseeded sampler records
    None; the random label refuses an unseeded sampler). Any recorded sampler_class must
    equal the object's class name."""
    if not isinstance(sampler_metadata, dict):
        raise Step1SamplerError(f"sampler_metadata must be a dict, got "
                                f"{type(sampler_metadata).__name__}")
    actual = type(sampler).__name__
    label = sampler_metadata.get("strategy")
    recorded = sampler_metadata.get("sampler_class")
    if label in EXPECTED_SAMPLER_CLASS:
        import optuna.samplers as _optuna_samplers
        expected_cls = getattr(_optuna_samplers, EXPECTED_SAMPLER_CLASS[label])
        if type(sampler) is not expected_cls:
            raise Step1SamplerError(f"sampler label {label!r} names "
                                    f"{expected_cls.__module__}.{expected_cls.__name__} but the "
                                    f"sampler object is {type(sampler).__module__}.{actual}; "
                                    f"refused before the study is created")
        if recorded is None:
            raise Step1SamplerError(f"sampler label {label!r} carries no sampler_class; "
                                    f"refused before the study is created")
        rec_seed = sampler_metadata.get("sampler_seed")
        if label == STEP1_SAMPLER_RANDOM and (isinstance(rec_seed, bool)
                                              or not isinstance(rec_seed, int)):
            raise Step1SamplerError(f"sampler label {label!r} records sampler_seed="
                                    f"{rec_seed!r}; the random sampler must be seeded; refused "
                                    f"before the study is created")
        if not _seed_state_matches(sampler, rec_seed):
            raise Step1SamplerError(f"sampler label {label!r} records sampler_seed="
                                    f"{rec_seed!r} but the sampler object's RNG is not in that "
                                    f"seed's state; refused before the study is created")
    if recorded is not None and recorded != actual:
        raise Step1SamplerError(f"sampler metadata records {recorded} but the sampler object "
                                f"is {actual}; refused before the study is created")


def sampler_run_record(results, name: str, seed) -> dict:
    """The study's own sampler record for a non-default run, checked against the request.
    Refuses (no fallback record is made up) when the results carry no record, or a record
    whose label or seed is not the one asked for. Used after the search by optimize_window
    (hop 3) and when optimal_window_config.json is written (hop 2)."""
    rec = results.get("sampler") if isinstance(results, dict) else None
    if not isinstance(rec, dict) or not rec:
        raise Step1SamplerError(f"step1_sampler={name!r} seed {seed} requested but the study "
                                f"returned no sampler record; refused, no fallback label is "
                                f"written")
    if rec.get("strategy") != name or rec.get("sampler_seed") != seed:
        raise Step1SamplerError(f"step1_sampler={name!r} seed {seed} requested but the study "
                                f"recorded {rec!r}")
    return rec


# ---------------------------------------------------------------------------------------------
# [STEP1 SAMPLER] fix pass 2 (Beta X-RANDOM-SCREEN R1 Q1): the study carries its sampler identity
# ---------------------------------------------------------------------------------------------
# A fresh study opened under a non-default known label (the random control) records its identity
# as a study user attribute, before its first trial. A default (TPE) study records nothing: the
# default path writes nothing new into a default study. A study with no identity is a legacy or
# default TPE study.
STUDY_IDENTITY_ATTR = "step1_sampler_identity"
# Fix pass 3 (attack s92x #2, lead decision): the one reason text for every refusal of a study
# that carries a sampler identity, on both resume routes.
RANDOM_STUDY_NEVER_RESUMED = ("a study made by a random screen is never resumed, by any "
                              "sampler or seed; a random screen starts a new study")


def study_identity_for(sampler_metadata) -> Optional[dict]:
    """The identity a FRESH study records for this request, or None (the default label, or a
    label this module does not know, records nothing)."""
    label = sampler_metadata.get("strategy") if isinstance(sampler_metadata, dict) else None
    if label == STEP1_SAMPLER_DEFAULT or label not in EXPECTED_SAMPLER_CLASS:
        return None
    return {"strategy": label,
            "sampler_class": sampler_metadata.get("sampler_class"),
            "sampler_seed": sampler_metadata.get("sampler_seed")}


def record_study_identity(study, sampler_metadata) -> Optional[dict]:
    """Write the identity into a fresh study (no-op for the default label). Returns it."""
    ident = study_identity_for(sampler_metadata)
    if ident is not None:
        study.set_user_attr(STUDY_IDENTITY_ATTR, ident)
    return ident


def resume_identity_conflict(study_user_attrs, sampler_metadata) -> Optional[str]:
    """Why a study with these user attributes may not be resumed by this request; None = it may.
    A study that carries a sampler identity (a random screen study) is never resumed, by any
    sampler or seed, the same seed included (fix pass 3, attack s92x #2; lead decision): Optuna
    rebuilds RandomSampler(seed) with a fresh RNG, so a resumed random study replays its first
    trials, and the CLI already refuses --resume-study with the random control. A study with no
    identity (legacy or default TPE) is resumed by the default label and by labels this module
    does not know, exactly as before; a known non-default label may not adopt it."""
    attrs = study_user_attrs or {}
    have = attrs.get(STUDY_IDENTITY_ATTR)
    want = study_identity_for(sampler_metadata)
    label = sampler_metadata.get("strategy") if isinstance(sampler_metadata, dict) else None
    if have is None:
        if want is None:
            return None
        return (f"the study records no sampler identity (a legacy or {STEP1_SAMPLER_DEFAULT} "
                f"study) and this run is {label!r}")
    return (f"the study records sampler identity {have!r} and this run is {label!r} "
            f"(sampler_class {sampler_metadata.get('sampler_class')!r}, sampler_seed "
            f"{sampler_metadata.get('sampler_seed')!r}); {RANDOM_STUDY_NEVER_RESUMED}")


# ---------------------------------------------------------------------------------------------
# [STEP1 SAMPLER] fix pass 2 (Beta X-RANDOM-SCREEN R1 Q3): the provisional config file
# ---------------------------------------------------------------------------------------------
PROVISIONAL_RECORD_KEY = "step1_sampler"


def provisional_record_for(sampler_metadata) -> Optional[dict]:
    """The record every provisional optimal_window_config.json write carries under a non-default
    known label: the study body's own sampler metadata, after check_sampler_label passed. None for
    the default label (the default file is unchanged)."""
    if study_identity_for(sampler_metadata) is None:
        return None
    return dict(sampler_metadata)


def check_provisional_file(config: dict, expected_record: dict, path: str) -> None:
    """Refuse to mark `path` complete unless it carries exactly the verified sampler record."""
    got = config.get(PROVISIONAL_RECORD_KEY) if isinstance(config, dict) else None
    if got != expected_record:
        raise Step1SamplerError(f"{path}: carries sampler record {got!r}, not the verified "
                                f"record {expected_record!r}; not marked complete")


_SQLITE_PREFIX = "sqlite:///"


# Fix pass 4 (attack s92x #3, lead decision): the three answers a store read can give.
STORE_ABSENT = "absent"          # no store file; not opened, not created
STORE_READ = "read"              # the study was loaded; its identity (or None) is known
STORE_UNREADABLE = "unreadable"  # the store exists but the study could not be loaded


def _read_only_url(storage_url: str) -> str:
    """The same sqlite store, opened read-only (SQLite URI mode=ro): the read can never write,
    never takes a write lock, so it cannot block a live writer beyond the reads themselves."""
    import urllib.parse
    path = storage_url[len(_SQLITE_PREFIX):]
    return f"{_SQLITE_PREFIX}file:{urllib.parse.quote(path)}?mode=ro&uri=true"


def driver_error(e) -> str:
    """The database driver's own error under Optuna's (which may speak of a commit where a read failed), one line."""
    root = e.__cause__ or (None if e.__suppress_context__ else e.__context__) or e  # [Beta R4 Q2]
    root = getattr(root, "orig", None) or root
    return " ".join(f"{type(root).__name__}: {root}".split())[:300]


def read_study_identity(storage_url: str, study_name: str):
    """(state, identity, reason) for a stored study. Reads only.

    STORE_ABSENT: a sqlite store file that does not exist is not opened (Optuna's RDBStorage
    would create it; fix pass 3, attack s92x #1). STORE_READ: the study was loaded; identity is
    its sampler identity or None (a legacy or default TPE study). STORE_UNREADABLE: the store
    exists but the study could not be loaded (locked by a live writer, damaged, or no study of
    that name); reason says why. A sqlite store is opened read-only with table creation skipped;
    a lock is waited on for the sqlite driver's default timeout only (5 s), as before."""
    import os
    url = storage_url
    if isinstance(storage_url, str) and storage_url.startswith(_SQLITE_PREFIX):
        try:  # only a confirmed absence is "no store file" (os.path.isfile answers False on EIO)
            os.stat(storage_url[len(_SQLITE_PREFIX):])
        except FileNotFoundError:
            return STORE_ABSENT, None, "no store file"
        except OSError as e:
            return STORE_UNREADABLE, None, f"the file could not be checked, {type(e).__name__}: {e}"
        url = _read_only_url(storage_url)
    try:
        import optuna
        storage = optuna.storages.RDBStorage(url=url, skip_table_creation=True)
        st = optuna.load_study(study_name=study_name, storage=storage)
        ident = (st.user_attrs or {}).get(STUDY_IDENTITY_ATTR)
    except Exception as e:                                          # noqa: BLE001
        return STORE_UNREADABLE, None, driver_error(e)
    return STORE_READ, ident, ""


def _store_path(storage_url: str) -> str:
    return (storage_url[len(_SQLITE_PREFIX):] if isinstance(storage_url, str)
            and storage_url.startswith(_SQLITE_PREFIX) else str(storage_url))


def default_resume_pick(named: str, candidates, storage_url_for) -> Optional[str]:
    """[n_parallel > 1 route] The study a DEFAULT (TPE) resume may open. Reads only; writes
    nothing.

    Named (`named` non-empty): refused if it carries a sampler identity, and refused if its store
    exists but cannot be read (fix pass 4, attack s92x #3: a study whose identity is unknown is
    never handed to TPE workers as legacy). A named study whose store does not exist passes
    through and the route creates it, as before (fix pass 3, #1).
    Automatic (`candidates`, study names newest first): the first whose identity was read and is
    absent; a store that was read and holds no study of its name is skipped with one printed line;
    a store that cannot be read refuses the automatic choice, so no older or new study takes the
    place of one that is only out of reach (owner 2026-12-29, 7:56 AM); None if none qualifies."""
    if named:
        url = storage_url_for(named)
        state, have, why = read_study_identity(url, named)
        if state == STORE_UNREADABLE:
            raise Step1SamplerError(f"resume of study {named!r} refused before any worker starts: "
                                    f"its store {_store_path(url)} could not be read "
                                    f"({why}); its sampler identity is unknown, so it is not "
                                    f"treated as a legacy study; nothing was written to a study")
        if have is not None:
            raise Step1SamplerError(f"resume of study {named!r} refused before any trial: the "
                                    f"study records sampler identity {have!r} and this run is "
                                    f"{STEP1_SAMPLER_DEFAULT!r}; {RANDOM_STUDY_NEVER_RESUMED}; "
                                    f"nothing was appended")
        return named
    for name in candidates:
        url = storage_url_for(name)
        state, have, why = read_study_identity(url, name)
        if state == STORE_UNREADABLE and not why.startswith("KeyError:"): # KeyError: read, no study of this name
            raise Step1SamplerError(f"automatic resume refused before any worker starts: study {name}: store "
                                    f"{_store_path(url)} could not be read ({why}); no other study is "
                                    f"taken or opened in its place; nothing was written to a study")
        if state == STORE_UNREADABLE:
            print(f"   [n_parallel] Study {name}: store {_store_path(url)} could not be read "
                  f"({why}) -- skipping")
            continue
        if have is None:
            return name
        print(f"   [n_parallel] Study {name}: random screen study (never resumed) -- skipping")
    return None

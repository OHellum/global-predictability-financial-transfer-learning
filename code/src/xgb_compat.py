"""Reading xgboost artifacts pickled by a different platform's build.

An `XGBRegressor` pickles its booster through `XGBoosterSerializeToBuffer`,
whose output is a UBJSON document of two parts: `Config` (runtime state) and
`Model` (the trees). That buffer is xgboost's *checkpoint* format and is
explicitly not a portable one -- only `save_model`/`load_model`, which write
the `Model` part alone, are.

The difference is not academic here. Inside `Config`, `generic_param.rng_state`
is the C++ random engine's state written as text, and the two builds of
xgboost 3.4.0 that produced this repository's artifacts disagree on the base:

    windows build   "d85f444d 1f45b18f d16d9535 ..."     (hex)
    linux build     "2443250962 1093594115 1878467924 ..."  (decimal)

Each build reads back only what it writes, so a booster serialized on one and
unpickled on the other fails in `XGBoosterUnserializeFromBuffer` with

    XGBoostError: input stream corrupted

which reads like a damaged file and is nothing of the kind: the bytes are
clean and the `Model` half is untouched.

So `Model` is extracted and loaded through the supported path.

New fits are saved as `estimators.XGBPanelModel`, which pickles the portable 
document in the first place, and `repack` converts artifacts that predate it 
without refitting them.
"""
import contextlib
import os

# The `Model` key is last in the serialized buffer, so its value runs to the
# byte before the outer object's closing brace.
_MODEL_KEY = b"Model"


def is_unserialize_error(error):
    """Whether `error` is the cross-build booster failure this module repairs.

    Matched on the class name rather than on the class, so that callers do not
    have to import xgboost just to decide whether an exception is interesting.
    """
    return (type(error).__name__ == "XGBoostError"
            and "input stream corrupted" in str(error))


def _model_document(buffer):
    """The `Model` sub-document of a serialize-to-buffer blob."""
    key = buffer.find(_MODEL_KEY)
    if key == -1 or not buffer.endswith(b"}"):
        raise ValueError("not an xgboost serialization buffer: no Model section")
    return bytearray(buffer[key + len(_MODEL_KEY):-1])


@contextlib.contextmanager
def booster_recovery():
    """Unpickle boosters via `load_model` when `__setstate__` cannot.

    Patching `Booster.__setstate__` is the only hook available: it is what
    pickle calls, and the failure happens inside it. The patch is scoped to the
    block and restored afterwards, including on error, so nothing leaks into
    code that is not reading an artifact.

    The native path is still tried first, so an artifact written by this build
    is loaded exactly as before and recovery never runs speculatively.
    """
    from xgboost.core import Booster

    original = Booster.__setstate__

    def setstate(self, state):
        buffer = state.get("handle")
        if buffer is not None:
            try:
                original(self, state)
                return
            except Exception as error:
                if not is_unserialize_error(error):
                    raise
            recovered = Booster()
            recovered.load_model(_model_document(bytes(buffer)))
            # Move the handle across rather than copying it: two Boosters
            # holding one handle would free it twice.
            state = dict(state, handle=recovered.handle)
            recovered.handle = None
        self.__dict__.update(state)

    Booster.__setstate__ = setstate
    try:
        yield
    finally:
        Booster.__setstate__ = original


def _is_bare_regressor(obj):
    """A raw xgboost sklearn estimator, i.e. one that pickles unportably.

    Matched by name so that this module stays importable without xgboost, and
    so that an estimator unpickled under a different class path is still
    recognised.
    """
    return (type(obj).__name__ == "XGBRegressor"
            and type(obj).__module__.split(".")[0] == "xgboost")


def repack(model):
    """`model` with any bare `XGBRegressor` wrapped in `estimators.XGBPanelModel`.

    Two shapes occur in `Data/Models/XGB`: the base fits, which are the
    estimator itself, and the transfer fits, which are an `ENBoost` holding one
    as `base_model`. Anything else is returned untouched, so this is safe to
    call on an artifact of unknown kind.

    Returns `(model, changed)`.
    """
    from . import estimators

    if _is_bare_regressor(model):
        packed = estimators.XGBPanelModel(model,
                                          params=getattr(model, "params", None),
                                          tuned_params=getattr(model, "tuned_params", None))
        return packed, True
    base = getattr(model, "base_model", None)
    if base is not None and _is_bare_regressor(base):
        model.base_model = repack(base)[0]
        return model, True
    return model, False


def repack_tree(root, verify=None):
    """Rewrite every pickle under `root` that holds a bare `XGBRegressor`.

    The trees themselves are untouched-—-this re-serializes the same fitted
    model through the portable format, so it is a change of container, not of
    content, and the tuned hyperparameters are carried across.

    `verify`, if given, is called as `verify(path, before, after)` with the
    model loaded from the old bytes and from the new ones, so a caller can
    prove the rewrite changed no prediction before accepting it.

    Returns the list of paths rewritten.
    """
    import pickle

    from . import artifacts, data_io

    rewritten = []
    for directory, _, files in os.walk(root):
        for name in sorted(files):
            if not name.endswith(".pickle"):
                continue
            path = os.path.join(directory, name)
            model = data_io._unpickle(path)
            packed, changed = repack(model)
            if not changed:
                continue
            if verify is not None:
                verify(path, model, pickle.loads(pickle.dumps(packed)))
            artifacts.save_pickle(packed, path)
            rewritten.append(path)
    return rewritten

"""Where fitted artifacts live on disk, and how they are written.

This module is the single source of path construction: both the fitter that
writes an artifact and the loader that reads it back go through `model_path`,
so the two can never drift apart.

Writes are atomic. Every save goes to `<path>.tmp` in the destination
directory and is then moved into place with `os.replace`, mirroring the
download step in data_build. This matters for resumability: `fit_models.py`
decides what still needs fitting by asking whether the output file exists, so
a run interrupted mid-write must never leave a truncated file behind that
would be mistaken for finished work.
"""
import os
import pickle
import tempfile

import numpy as np

from . import config

# Models fitted once per country, keyed by the name used on the command line.
COUNTRY_MODEL_DIRS = {
    "Local": config.LOCAL_MODEL_DIR,
    "Soft": config.SOFT_MODEL_DIR,
    "2Stage": config.TWO_STAGE_MODEL_DIR,
    "2StageLate": config.TWO_STAGE_LATE_MODEL_DIR,
    "JointTune": config.JOINT_TUNE_MODEL_DIR,
}

# Tables 7 and 8: the restricted-characteristic 2stage models. Their tree is
# the notebook's, in which Mispricing/ holds per-country pickles beside the
# three sub-group directories; config.restricted_dir is the one place that
# nesting is expressed.
COUNTRY_MODEL_DIRS.update(
    {model: config.restricted_dir(model) for model in config.RESTRICTED_MODELS})

# Models fitted once in total.
POOLED_MODEL_PATHS = {
    "Global": config.GLOBAL_MODEL_PATH,
    "Joint": config.JOINT_MODEL_PATH,
}


def model_path(kind, country=None, family=None):
    """Path of a fitted model artifact.

    `kind` is a per-country model name plus its country ('Local', 'Soft',
    '2Stage', 'JointTune', or one of config.RESTRICTED_MODELS), a pooled model
    name on its own ('Global', 'Joint'), a subsample global model key from
    config.GLOBAL_SAMPLES, or 'Backcast' with 'us'/'world_ex_us'.

    `family` selects a nonlinear family ('RFF' or 'XGB'), whose tree repeats
    the linear one a level down. Only Local, Soft, 2Stage and Global exist per
    family; Hard is Local/USA there too, and the joint/Bayes machinery is
    linear-only.
    """
    if family is not None:
        if family not in config.NONLINEAR_FAMILIES:
            raise ValueError(
                f"unknown model family: {family} "
                f"(expected one of {', '.join(config.NONLINEAR_FAMILIES)})"
            )
        root = config.nonlinear_dir(family)
        if kind == "Global":
            if country is not None:
                raise ValueError(f"{family}/Global is a single pooled fit; it takes no country")
            return os.path.join(root, "global.pickle")
        if kind in config.NONLINEAR_KINDS:
            if country is None:
                raise ValueError(f"{family}/{kind} is fitted per country; pass a country code")
            return os.path.join(root, kind, f"{country}.pickle")
        raise ValueError(
            f"{kind} has no {family} variant "
            f"(expected Global or one of {', '.join(config.NONLINEAR_KINDS)})"
        )
    if kind == "Backcast":
        return os.path.join(config.BACKCAST_MODEL_DIR, f"{country}.pickle")
    if kind in COUNTRY_MODEL_DIRS:
        if country is None:
            raise ValueError(f"{kind} is fitted per country; pass a country code")
        return os.path.join(COUNTRY_MODEL_DIRS[kind], f"{country}.pickle")
    if kind in POOLED_MODEL_PATHS:
        if country is not None:
            raise ValueError(f"{kind} is a single pooled fit; it takes no country")
        return POOLED_MODEL_PATHS[kind]
    if kind in config.GLOBAL_SAMPLE_KEYS:
        return os.path.join(config.GLOBAL_SAMPLES_DIR, f"{kind}.pickle")
    raise ValueError(f"unknown model kind: {kind}")


def save_pickle(obj, path):
    """Pickle `obj` to `path` atomically, creating the directory if needed."""
    def write(f):
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)

    _atomic_write(path, write, "wb")


def save_npy(array, path):
    """Save a numpy array to `path` atomically."""
    _atomic_write(path, lambda f: np.save(f, array, allow_pickle=True), "wb")


def save_text(text, path):
    """Write `text` to `path` atomically, UTF-8."""
    _atomic_write(path, lambda f: f.write(text), "w", encoding="utf-8")


def _atomic_write(path, write, mode, encoding=None):
    """Write via a temporary file alongside `path`, then move it into place.

    The temp file has to sit next to its destination: os.replace is only
    atomic within one filesystem. On failure the temp is removed, so a crashed
    run leaves neither a truncated artifact nor litter for the next one.

    The temp name is unique per call, not `<path>.tmp`. Two workers writing the
    same destination is rare but real -- every process fitting an RFF model
    calls `fitting.rff_projection`, and on a cold start they all find no
    projection and all save one. With a shared temp name they overwrite each
    other's partial file and then race on the rename, which surfaces as a
    scatter of unrelated-looking failures that moves around between runs.
    """
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=directory,
                               prefix=os.path.basename(path) + ".",
                               suffix=".tmp")
    os.close(fd)
    try:
        with open(tmp, mode, encoding=encoding) as f:
            write(f)
        os.replace(tmp, path)
    except BaseException:
        # BaseException, not Exception: KeyboardInterrupt is the case this
        # exists for.
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def is_complete(paths):
    """True when every path in `paths` exists.

    Used for artifacts that only make sense as a set, so that an interrupted
    run rebuilds the whole group rather than resuming into a half-written one.
    """
    return all(os.path.exists(p) for p in paths)

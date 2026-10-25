"""
md_compat.py — make MegaDetector load regardless of environment quirks.
=======================================================================
Two portability problems bite on modern Python installs:

1. **Package layout changed between MegaDetector versions.**
     megadetector >= 6.x  ->  megadetector.detection.run_detector
     megadetector 5.0.x   ->  detection.run_detector   (top-level packages)

2. **setuptools >= 81 removed `pkg_resources`.**
   yolov5's `utils/general.py` still does `import pkg_resources as pkg`, so the
   import explodes and MegaDetector reports the misleading message
   "Could not import YOLOv5 functions." The *only* thing yolov5 actually uses
   from it is `pkg.parse_version`, so a tiny shim is enough — no downgrade of
   setuptools required.

Import this module and call `load_megadetector()` instead of touching
megadetector directly.
"""

import contextlib
import sys
import types


def ensure_pkg_resources():
    """
    If `pkg_resources` is missing (setuptools >= 81), install a minimal stub
    providing what yolov5 touches. Returns True if a stub was installed.
    """
    try:
        import pkg_resources  # noqa: F401
        return False
    except ImportError:
        pass

    # Real version parsing if available; crude numeric fallback otherwise.
    try:
        from packaging.version import parse as _parse
    except ImportError:
        import re

        class _V(tuple):
            def __str__(self):
                return ".".join(map(str, self))

        def _parse(v):
            return _V(int(x) for x in re.findall(r"\d+", str(v))[:3] or [0])

    stub = types.ModuleType("pkg_resources")
    stub.parse_version = _parse

    # Defensive extras — not used on the inference path, but present so that
    # any incidental attribute access doesn't crash.
    class DistributionNotFound(Exception): ...
    class VersionConflict(Exception): ...

    stub.DistributionNotFound = DistributionNotFound
    stub.VersionConflict = VersionConflict
    stub.working_set = []

    def _missing(*a, **k):
        raise DistributionNotFound(
            "pkg_resources is stubbed by md_compat; this call is unsupported")

    stub.get_distribution = _missing
    stub.require = _missing
    stub.parse_requirements = _missing
    stub.Requirement = object

    sys.modules["pkg_resources"] = stub
    return True


def alias_yolov5_modules(verbose=True):
    """
    The MDv5a checkpoint was pickled from the YOLOv5 *repo*, so it references
    top-level modules `models.yolo` and `utils.*`. The pip `yolov5` package
    namespaces these as `yolov5.models` / `yolov5.utils`, so unpickling fails
    with "No module named 'models'". Aliasing them fixes it.
    """
    aliased = []
    for top, sub in (("models", "yolov5.models"), ("utils", "yolov5.utils")):
        if top in sys.modules:
            continue
        try:
            mod = __import__(sub, fromlist=["*"])
            sys.modules[top] = mod
            aliased.append(f"{top} -> {sub}")
        except Exception:
            pass
    if aliased and verbose:
        print(f"[md_compat] aliased for checkpoint unpickling: {', '.join(aliased)}")
    return aliased


@contextlib.contextmanager
def torch_load_unrestricted():
    """
    PyTorch >= 2.6 defaults `torch.load(weights_only=True)`, which refuses to
    unpickle the `models.yolo.Model` object stored in the MDv5a checkpoint.

    The weights come from the official MegaDetector release, so loading them
    fully is safe. This temporarily restores the old behaviour and restores
    the original `torch.load` afterwards.
    """
    import torch
    original = torch.load

    def patched(*args, **kwargs):
        kwargs["weights_only"] = False
        return original(*args, **kwargs)

    torch.load = patched
    try:
        yield
    finally:
        torch.load = original


def load_megadetector(model="MDV5A", verbose=True):
    """
    Load a MegaDetector model, handling both package layouts and the missing
    `pkg_resources`. Raises ImportError listing every attempt on failure.
    """
    if ensure_pkg_resources() and verbose:
        print("[md_compat] pkg_resources missing (setuptools >= 81) — "
              "installed compatibility shim")
    alias_yolov5_modules(verbose=verbose)

    errors = []
    for path in ("megadetector.detection.run_detector", "detection.run_detector"):
        try:
            mod = __import__(path, fromlist=["load_detector"])
            if verbose:
                print(f"[md_compat] importing via '{path}'")
            # PyTorch >= 2.6 blocks the checkpoint's pickled model object.
            with torch_load_unrestricted():
                return mod.load_detector(model)
        except Exception as e:
            errors.append(f"    {path} -> {type(e).__name__}: {e}")

    raise ImportError(
        "Could not load MegaDetector from any known path:\n"
        + "\n".join(errors)
        + "\n\n  Try:  pip install megadetector\n"
          '  If it mentions YOLOv5/pkg_resources:  pip install "setuptools<81"\n'
          "  If it mentions weights_only/UnpicklingError: PyTorch is newer than\n"
          "  this MegaDetector expects — md_compat already patches that, so\n"
          "  report the message above.")

import warnings


def warn_replaced(old, new):
    """
    Warns that `old` is deprecated and that `new` replaces it. Called by the deprecated
    function, so that the warning points to the line that calls it.
    """
    warnings.warn(f"{old}() is deprecated and will be removed in a future version of pynanigans. "
                  f"Use {new}() instead, which takes the same arguments.",
                  FutureWarning, stacklevel=3)

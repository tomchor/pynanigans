
def get_coords(topology="PPN"):
    """
    Constructs the coords dict to be passed to xgcm.Grid
    Flat dimensions (F) are treated the same as Periodic ones (P)
    """
    x_per = dict(left="x_faa", center="x_caa")
    y_per = dict(left="y_afa", center="y_aca")
    z_per = dict(left="z_aaf", center="z_aac")

    x_nper = dict(outer="x_faa", center="x_caa")
    y_nper = dict(outer="y_afa", center="y_aca")
    z_nper = dict(outer="z_aaf", center="z_aac")

    per  = dict(x = x_per,  y = y_per,  z = z_per)
    nper = dict(x = x_nper, y = y_nper, z = z_nper)

    coords = { dim : per[dim] if top in "FP" else nper[dim] for dim, top in zip("xyz", topology) }

    return coords


def get_metrics(coords):
    """ 
    Constructs the metric dict based on `coords`.
    """
    metrics = {
        ("x",): [ "Δ" + coords["x"][key] for key in coords["x"].keys() ], # X distances
        ("y",): [ "Δ" + coords["y"][key] for key in coords["y"].keys() ], # Y distances
        ("z",): [ "Δ" + coords["z"][key] for key in coords["z"].keys() ], # Y distances
    }
    return metrics


def get_grid(ds, coords=None, metrics=None, topology="PPN", **kwargs):
    """ Gets xgcm grid for ds """
    import inspect
    import xgcm as xg

    if coords is None:
        coords = get_coords(topology)
    if metrics is None:
        metrics = get_metrics(coords)

    periodic = [ dim for (dim, top) in zip("xyz", topology) if top in "PF" ]
    grid_parameters = inspect.signature(xg.Grid.__init__).parameters

    # Since 0.9, xgcm also looks for the grid in the dataset's metadata, and refuses `coords`
    # when it does (even if it finds nothing there). The coords here come from the names of
    # the dimensions, so that parsing is turned off.
    if "autoparse_metadata" in grid_parameters:
        kwargs.setdefault("autoparse_metadata", False)

    # xgcm 0.10 replaced `periodic` with `padding`: "periodic" for the periodic dimensions and
    # "fill" for the others, which is what a dimension left out of `periodic` got before.
    if "padding" in grid_parameters:
        kwargs.setdefault("padding", { dim : ("periodic" if dim in periodic else "fill") for dim in coords })
    else:
        kwargs.setdefault("periodic", periodic)

    return xg.Grid(ds, coords=coords, metrics=metrics, **kwargs)

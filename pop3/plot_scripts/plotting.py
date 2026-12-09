"""

Plotting helper functions.

"""


def figure_size(
    width_pt: float,
    fraction: float = 1.0,
    subplots: tuple[int, int] = (1, 1),
    aspect_ratio: float | None = None,
) -> tuple[float, float]:
    r"""
    Sets figure dimensions according to LaTeX pt size, avoiding post rescaling in Overleaf.

    Parameters
    ----------
    width_pt: float
        The desired width of the figure in pt. This can be found with the ``\showthe`` command.
    fraction: float, default: 1.0
        The fraction of the total width which you would like the figure to occupy.
    subplots: tuple[int, int], default: (1, 1)
        Accurately scales multi-panel figures to (n_rows, n_cols).
    aspect_ratio: float, optional
        Override the golden ratio with a pre-set aspect ratio.

    Returns
    -------
    fig_dim: tuple[float, float]
        The dimensions of the figure in inches for matplotlib.

    Notes
    -----
    It is recommended to use layout="constrained" on figures. This routine is purely geometric and does not account
    for colourbars, axis labels, etc. so the constrained layout may slightly affect the golden ratio.

    Credits
    -------
    This function is taken from https://jwalton.info/Embed-Publication-Matplotlib-Latex/
    """
    # width of figure
    fig_width_pt = width_pt * fraction

    # convert from pt -> inches
    inches_per_pt = 1 / 72.27

    # use the golden ratio for aesthetic figure height
    golden_ratio = (5**0.5 - 1) / 2  #  https://disq.us/p/2940ij3 r.e. the minus sign
    height_ratio = golden_ratio if aspect_ratio is None else aspect_ratio  # with optional aspect_ratio override

    # figure width in inches
    fig_width_in = fig_width_pt * inches_per_pt
    # figure height in inches
    fig_height_in = fig_width_in * height_ratio * (subplots[0] / subplots[1])

    fig_dim = (fig_width_in, fig_height_in)

    return fig_dim

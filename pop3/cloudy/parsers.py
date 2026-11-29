"""

Functionality for writing and parsing .lin files.

"""

import re
from pathlib import Path

import numpy as np
import polars as pl

CLOUDY_FAILURE: re.Pattern[str] = re.compile(  # Cloudy stops due to physics/numerical failure
    r"^\s*Failed:\s*(?P<reason>.+?)\s*$", re.MULTILINE
)
CLOUDY_CRASH: re.Pattern[str] = re.compile(  # Cloudy actually just crashes
    r"^\s*(?:PROBLEM|ABORT)\s+DISASTER\b.*?(?P<file>[\w./]+\.cpp:\d+)", re.MULTILINE
)
CLOUDY_STOP: re.Pattern[str] = re.compile(
    r"^\s*(?:W-)?Calculation stopped because\s*(?P<reason>.+?)\s* Iteration (?P<iteration>\d+) of (?P<n_iterations>\d+)",
    re.MULTILINE,
)

PRIMORDIAL_XH = 0.752  # primordial value as assumed by Cloudy


def read_line_list(line_path: Path) -> dict[str, float]:
    """
    Reads an output .lin file, returning a dict containing the intensities keyed by species name.
    """
    table = pl.read_csv(line_path, separator="\t")
    table = table.rename({name: name.strip() for name in table.columns})  # strip 4 character minimum

    results = table.row(-1, named=True)  # return as dict
    results.pop("#lineslist")

    return results


def read_continuum(continuum_path: Path) -> dict[str, np.ndarray]:
    """
    Reads an output .con file, returning a dict of wavelengths and the combined spectrum.

    - wavelengths in angstrom
    - combined in erg s**-1 AA**-1
    - incident in erg s**-1
    - line-subtracted continuum in erg s**-1 AA**-1
    """
    column_names = ["wavelength_angstrom", "incident", "net_transmitted", "line_emission"]

    table = (
        pl.read_csv(
            continuum_path,
            separator="\t",
            has_header=False,
            skip_rows=1,
            columns=[0, 1, 4, 8],
            new_columns=column_names,
        )
        .with_columns(
            (pl.col("net_transmitted").truediv(pl.col("wavelength_angstrom"))).alias("combined"),
            (pl.col("net_transmitted").sub(pl.col("line_emission")).truediv(pl.col("wavelength_angstrom"))).alias(
                "combined_line_subtracted"
            ),
        )
        .drop("net_transmitted", "line_emission")
    )

    # convert to dictionary so pl.series becomes ndarray
    results = {name: series.to_numpy() for name, series in table.to_dict().items()}

    return results


def read_overview(overview_path: Path) -> dict[str, np.ndarray]:
    """
    Reads an output .ovr file, returning a dict of the result columns.
    """
    table = pl.read_csv(overview_path, separator="\t")
    table = table.rename({name: name.strip().lstrip("#") for name in table.columns})
    results = {name: table[name].to_numpy() for name in table.columns}

    return results


def read_out_log(out_text: str) -> str | None:
    """
    Reads the Cloudy .out file text, returning `None` if all was well, and a string with the error message if not.
    """
    if not out_text:
        return ".out file is empty"

    if "Cloudy exited OK" in out_text.splitlines()[-1]:  # if successful this is on the final line
        return None

    # regexs for failures in the Cloudy code
    if (failure_match := CLOUDY_FAILURE.search(out_text)) is not None:
        return f"failed due to {failure_match['reason']}"

    if (crash_match := CLOUDY_CRASH.search(out_text)) is not None:
        return f"crashed in source code file {crash_match['file']} "

    return "unknown error"


def read_stop_reason(out_txt: str) -> str | None:
    """
    Reads the stop reason from the text output of the Cloudy .out file (pass in Path.read_text)
    """
    matches = list(CLOUDY_STOP.finditer(out_txt))
    stop_match = matches[-1] if matches else None

    if stop_match is not None:
        return f"Stopped due to {stop_match['reason']} on iteration {stop_match['iteration']} of {stop_match['n_iterations']}"

    return None


def read_nomoto_table(nomoto_path: Path) -> dict[str, float]:
    """
    Reads the Nomoto+2006 table into a dict of floats for each element corresponding to the second RHS
    term in my derivation.
    """
    metals_table = pl.read_csv(nomoto_path, separator="\t")
    element_names: list[str] = metals_table["element_name"].to_list()
    log_f_over_a = np.log10(metals_table["mass_fraction_over_mass_number"].to_numpy() / PRIMORDIAL_XH)

    results: dict[str, float] = {name: val for name, val in zip(element_names, log_f_over_a, strict=True)}

    return results

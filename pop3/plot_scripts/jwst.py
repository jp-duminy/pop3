"""

Get JWST-relevant info.

"""

from astropy import units as u


def get_nircam_limits(redshift: float, unit: str = "AA") -> tuple[float, float]:
    """
    Get JWST nircam wavelength range for making plots.

    https://jwst-docs.stsci.edu/jwst-near-infrared-camera#gsc.tab=0
    """
    nircam_lo = 0.6 * u.um
    nircam_hi = 5.0 * u.um

    limits = tuple((wavelength / (1.0 + redshift)).to(unit).value for wavelength in [nircam_lo, nircam_hi])

    return limits


IONISING_BANDS = {
    "LW": (11.2 * u.eV).to("AA", equivalencies=u.spectral()).value,
    "H": (13.6 * u.eV).to("AA", equivalencies=u.spectral()).value,
    "HeI": (24.6 * u.eV).to("AA", equivalencies=u.spectral()).value,
    "HeII": (54.4 * u.eV).to("AA", equivalencies=u.spectral()).value,
}

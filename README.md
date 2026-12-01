<div align="center">
<pre>
░█▀█░█▀█░█▀█░▀▀█
░█▀▀░█░█░█▀▀░░▀▄
░▀░░░▀▀▀░▀░░░▀▀░
</pre>

# `pop3`: Searching for the First Stars

</div>

Welcome to `pop3`: my codebase for my MPhys project in which I am developing novel, intricate photoionisation models of Population III stars. I am using outputs from the high-resolution _Pop2Prime_ simulation to run the microphysics code [`cloudy`](https://gitlab.nublado.org/cloudy/cloudy/) to synthesise spectra. These models provide rich diagnostics for the observational signatures of Population III stars, a theoretical curiosity which the JWST has brought closer to observational reality.

Population III (PopIII) stars were the first generation of stars: their light was the first to illuminate the early Universe, ending the cosmic dark ages. Thought to be much larger than their present-day counterparts, in their lifetimes they spurred cosmic reionisation; in death, their supernovae were the first to enrich the intergalactic medium. PopIII stars are the ancestors of our Universe and are crucial for understanding how it evolved to the present-day state. However, they continue to elude observers, having died billions of years ago. Nonetheless, it is thought the JWST might be powerful enough to detect them. Thus, my project seeks to provide a detailed prediction of their observational signature which can confront coming JWST data. 

## Using the Code

To install, first clone the project, then install it into your environment. The dependencies are standard but pinned to the relatively new versions I am working with.

```bash
git clone https://github.com/jp-duminy/pop3.git
cd pop3
pip install .
```

### Outputs

To analyse the HDF5 catalogues produced by the pipeline, use the `OutputCatalogue` object, which is currently the only public export.

```python
from pathlib import Path
from pop3 import OutputCatalogue

cat = OutputCatalogue(Path("path/to/catalogue.hdf5"))

# some basic properties (many more available!)
print(cat)  # basic catalogue info
snapshot_path = cat.snapshot_path  # which Pop2Prime snapshot this came from
n_rays = cat.n_rays  # how many models ran
sed = cat.sed  # the incident SED luminosity array (use cat.sed_type for the name)

line_df = cat.read_lines()  # saved Cloudy lines from the models
overview_df = cat.read_overview()  # Cloudy's overview of quantities in the zones it solved
continuum_df = cat.read_continuum()  # continuum properties from Cloudy
continuum_wavelengths = cat.continuum_wavelengths  # corresponding wavelength grid for SEDs/lines
```

Most outputs come back as [`polars`](https://docs.pola.rs/api/python/stable/reference/index.html) dataframes, which are tremendously convenient for analysing all of the data.

> [!NOTE]
> I built this for my convenience in analysis, but it is not intended to be a proper API. I have nonetheless extensively documented the code in the 
> hopes it is self describing.

---

Last updated by JP, 01/12/26.
"""Sphinx configuration: build with `uv run --group docs sphinx-build -W docs docs/_build`."""

import importlib.metadata

project = "collide2v"
copyright = "2026, the authors"
release = importlib.metadata.version("collide2v")

extensions = ["myst_nb", "numpydoc", "sphinx.ext.autosummary", "sphinx.ext.intersphinx"]
exclude_patterns = ["_build", "jupyter_execute"]

nb_execution_mode = "off"  # the tutorial needs EOS: show its saved outputs
myst_heading_anchors = 3  # README section links
numpydoc_show_class_members = False
autosummary_generate = True
intersphinx_mapping = {"polars": ("https://docs.pola.rs/api/python/stable/", None)}

html_theme = "pydata_sphinx_theme"
html_title = "collide2v"
html_theme_options = {
    "github_url": "https://github.com/eth-leap-lab/collide2v-dataloader",
    "navigation_with_keys": False,
}

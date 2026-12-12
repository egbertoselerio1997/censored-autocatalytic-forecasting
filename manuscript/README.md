# Article build

[manuscript.tex](manuscript.tex) contains the complete Elsevier article and bibliography.
The region delimited by BEGIN AUTO and END AUTO is regenerated from [evidence](data/).
Edit prose and equations outside that region.

From the project root with the locked environment installed, run
`uv run --locked python -m manuscript.render`. The renderer uses Tectonic or pdfLaTeX and verifies
the compiled tables and cross-references before writing the [PDF](manuscript.pdf) and
a local manuscript_bundle.zip containing the TeX file and vector figures. The full evidence
regeneration command is `uv run --locked python -m experiments.reproduce`.

The [graphical abstract](graphical_abstract.pdf) is a separate submission asset.

# Tests

Run `uv run --locked python -m unittest discover -s tests -v` from the project root.
The tests cover kinetic identities, domain boundaries, hierarchical weighting, transfer leakage,
branch selection and consistency of the article evidence. Historical or cache-dependent checks skip
when their optional inputs are absent. The full reproduction command is documented in the project README.

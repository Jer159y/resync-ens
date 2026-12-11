.PHONY: verify figures test prefix inputs

verify:
	python3 scripts/verify.py

figures:
	python3 scripts/render_figures.py

test:
	julia --project=. --startup-file=no tests/runtests.jl

inputs:
	python3 scripts/fetch_artifacts.py

prefix:
	python3 scripts/validate_prefixes.py

PYTHON ?= python3
.PHONY: reproduce tables replay test figures check
reproduce:
	$(PYTHON) reproduce.py
tables:
	$(PYTHON) reproduce.py tables
replay:
	$(PYTHON) reproduce.py replay
test:
	$(PYTHON) -m unittest discover -s tests -v
figures:
	$(PYTHON) analysis/figures.py --output-dir build/figures
check: test reproduce figures

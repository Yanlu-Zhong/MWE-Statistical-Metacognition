PYTHONPATH=src

validate:
	PYTHONPATH=$(PYTHONPATH) python scripts/01_validate_dataset.py

all:
	PYTHONPATH=$(PYTHONPATH) python scripts/run_all.py

test:
	PYTHONPATH=$(PYTHONPATH) pytest -q

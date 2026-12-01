PYTHON ?= python

.PHONY: help env data check_data preprocess train forecast post eval figs test clean dry_run

help:
	@echo "Available make targets:"
	@echo "  env         - Install Python dependencies"
	@echo "  test        - Run unit and integration tests with pytest"
	@echo "  dry_run     - Test training pipeline on a dummy batch"
	@echo "  data        - Download raw ERA5, climatology, and IFS HRES data"
	@echo "  check_data  - Run validation and sanity checks on raw data"
	@echo "  preprocess  - Compute statistics and preprocess inputs"
	@echo "  train       - Train GNN model (usage: make train COND=c0 SEED=0)"
	@echo "  forecast    - Generate autoregressive rollouts"
	@echo "  post        - Fit and apply DIP post-processing (P1 / P2)"
	@echo "  eval        - Compute evaluation metrics and bootstrap CIs"
	@echo "  figs        - Generate final publication figures"
	@echo "  clean       - Clean temporary and cache files"

COND ?= c0
SEED ?= 0

test:
	$(PYTHON) -m pytest tests/ -v

dry_run:
	$(PYTHON) -m src.train --config configs/$(COND).yaml --seed $(SEED) --dry_run

data:
	$(PYTHON) -m src.data.download

check_data:
	$(PYTHON) scripts/check_data.py

preprocess:
	$(PYTHON) -m src.data.preprocess

train:
	$(PYTHON) -m src.train --config configs/$(COND).yaml --seed $(SEED)

forecast:
	$(PYTHON) -m src.rollout --config configs/$(COND).yaml --seed $(SEED)

post:
	$(PYTHON) -m src.dsp.unsharp
	$(PYTHON) -m src.dsp.wiener

eval:
	$(PYTHON) -m src.evaluate

figs:
	$(PYTHON) -m src.spectra

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +

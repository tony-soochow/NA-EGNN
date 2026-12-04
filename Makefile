
help:  ## Show help
	@grep -E '^[.a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-30s\033[0m %s\n", $$1, $$2}'

clean: ## Remove Python caches and build artifacts
	rm -rf dist
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type d -name .ipynb_checkpoints -prune -exec rm -rf {} + 2>/dev/null || true

clean-logs: ## Remove Hydra training logs
	rm -rf logs/

train-na-egnn: ## Train NA-EGNN on sc-PDB split
	python src/train.py experiment=na_egnn

eval-na-egnn: ## Evaluate (set CKPT=/path/to.ckpt)
	python src/eval.py experiment=na_egnn ckpt_path=$(CKPT)
install:
	python -m pip install -r requirements.txt

install-tuning:
	python -m pip install -r requirements-tuning.txt

train:
	python -m src.train --data-dir "$(DATA_DIR)"

format-check:
	python -m compileall src





run:
	uv run python -m src


lint:
	flake8 .
	mypy .

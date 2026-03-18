.PHONY: install train posters app lint test clean

install:
	uv sync

train:
	uv run python demo/train_demo.py

posters:
	uv run python demo/fetch_posters.py

app:
	uv run streamlit run demo/app.py

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

test:
	uv run pytest

clean:
	rm -rf demo/artifacts/ __pycache__ .pytest_cache *.egg-info

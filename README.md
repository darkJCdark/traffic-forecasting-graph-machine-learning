# ta-temas-avanzados-ia

Traffic forecasting with Graph Machine Learning.

## Requirements

- [uv](https://docs.astral.sh/uv/getting-started/installation/) >= 0.5
- Python >= 3.11
- CUDA 12.6 (for GPU-accelerated PyTorch)

## Installation

Install all dependencies (including dev tools for notebooks):

```bash
uv sync --group dev
```

> PyTorch is pulled from the official CUDA 12.6 index automatically via `uv.lock`.

## Running

### main.py

```bash
uv run python src/main.py
```

### Notebooks in VS Code

1. Install the [Jupyter extension](https://marketplace.visualstudio.com/items?itemName=ms-toolsai.jupyter) for VS Code if you don't have it.
2. Open any `.ipynb` file from the `notebooks/` folder.
3. Click **Select Kernel** (top-right of the notebook) → **Python Environments** → pick the `.venv` inside the project folder.

If VS Code doesn't detect the `.venv` automatically, register it once:

```bash
uv run python -m ipykernel install --user --name ta-temas-avanzados-ia
```

Then select `ta-temas-avanzados-ia` from the **Jupyter Kernel** section of the kernel picker.

### Notebooks in Google Colab

Upload the `.ipynb` file directly to [colab.research.google.com](https://colab.research.google.com) (File → Upload notebook), then add an install cell at the top:

```python
!pip install numpy pandas networkx matplotlib torch torch-geometric torchinfo
```

Colab provides its own GPU runtime with a compatible PyTorch version, so no CUDA index is needed. If you want to make changes, do it into Colab and then download the file and perform a commit in the repo.

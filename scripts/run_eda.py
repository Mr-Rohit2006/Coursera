"""Execute the EDA notebook at the project root and save its outputs."""

from pathlib import Path

from nbclient import NotebookClient
import nbformat


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    path = root / "notebooks" / "eda.ipynb"
    notebook = nbformat.read(path, as_version=4)
    client = NotebookClient(notebook, timeout=120, kernel_name="python3",
                            resources={"metadata": {"path": str(root)}})
    client.execute()
    nbformat.write(notebook, path)
    print("Executed notebooks/eda.ipynb and refreshed the EDA charts")

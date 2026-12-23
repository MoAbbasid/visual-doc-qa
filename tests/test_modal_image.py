"""A package that is missing from the Modal image fails here, not after a paid GPU start."""
import ast
from pathlib import Path

import pytest

tomllib = pytest.importorskip("tomllib")  # Python 3.11+
ROOT = Path(__file__).resolve().parent.parent


def test_modal_image_has_every_pin_of_pyproject():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    extras = project["optional-dependencies"]
    needed = set(project["dependencies"]) | set(extras["api"]) | set(extras["model"]) | set(extras["ui"])
    tree = ast.parse((ROOT / "deploy" / "modal_app.py").read_text())
    in_image = {arg.value for node in ast.walk(tree)
                if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "pip_install"
                for arg in node.args if isinstance(arg, ast.Constant)}
    assert needed - in_image == set()


def test_api_image_has_the_ui():
    assert 'pip install --no-cache-dir ".[api,ui]"' in (ROOT / "docker" / "api.Dockerfile").read_text()

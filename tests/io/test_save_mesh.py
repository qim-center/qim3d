import os

import numpy as np
from pygel3d import hmesh

import qim3d


def _triangle():
    return hmesh.Manifold.from_triangles(
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        np.array([[0, 1, 2]]),
    )


def test_save_mesh_accepts_path(tmp_path):
    """A pathlib destination must be written, matching the save_mesh docstring."""
    mesh = _triangle()
    destination = tmp_path / "surface.obj"

    qim3d.io.save_mesh(destination, mesh)

    assert destination.is_file()
    loaded = hmesh.load(os.fspath(destination))
    assert len(list(loaded.vertices())) == 3


def test_save_mesh_accepts_string(tmp_path):
    """String paths keep working after path-like names are accepted."""
    mesh = _triangle()
    destination = os.path.join(tmp_path, "surface.obj")

    qim3d.io.save_mesh(destination, mesh)

    assert os.path.isfile(destination)


def test_load_mesh_accepts_path(tmp_path):
    """load_mesh documents os.PathLike and must read a pathlib path."""
    mesh = _triangle()
    destination = tmp_path / "surface.obj"
    hmesh.save(os.fspath(destination), mesh)

    loaded = qim3d.io.load_mesh(destination)

    assert len(list(loaded.vertices())) == 3

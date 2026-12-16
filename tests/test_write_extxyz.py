"""Unit tests for the module denspart.utils.write_extxyz."""

import sys

import numpy as np
from iodata import load_one
from numpy.testing import assert_allclose

from denspart.utils.write_extxyz import ATOM_COLUMNS, main


def test_roundtrip(tmp_path, monkeypatch):
    fn_npz = str(tmp_path / "results.npz")
    fn_xyz = str(tmp_path / "results.xyz")
    results = {
        "atnums": np.array([8, 1, 1]),
        "atcoords": np.array([[0.0, 0.0, 0.2], [0.0, 1.4, -0.9], [0.0, -1.4, -0.9]]),
        "charges": np.array([-0.8, 0.4, 0.4]),
        "radial_moments": np.arange(15.0).reshape(3, 5),
        "valence_charges": np.array([-6.8, -0.6, -0.6]),
        "core_charges": np.array([6.0, 1.0, 1.0]),
        "valence_widths": np.array([0.40, 0.35, 0.36]),
    }
    np.savez(fn_npz, **results)
    monkeypatch.setattr(sys, "argv", ["denspart-write-extxyz", fn_npz, fn_xyz])
    main()
    data = load_one(fn_xyz, atom_columns=ATOM_COLUMNS)
    assert_allclose(data.atnums, results["atnums"])
    assert_allclose(data.atcoords, results["atcoords"], atol=1e-8)
    for key in "charges", "valence_charges", "core_charges", "valence_widths":
        assert_allclose(data.atffparams[key], results[key], atol=1e-8)
    assert_allclose(data.atffparams["rcubed"], results["radial_moments"][:, 3], atol=1e-8)

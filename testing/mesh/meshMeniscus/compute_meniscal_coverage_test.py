"""
Test file for meniscal coverage computation.

Synthetic tests use a flat tibial plate with a circular cartilage region and a flat
ring-shaped "meniscus" above it, so the true covered fraction is known analytically.
Real-data tests use the test knee in ``data/`` and lock the default ("vertex") values
so the default output cannot change unnoticed.

TODO: Implement tests for:
- Testing area calculation accuracy against cell sizes
- Testing with different ray cast lengths
- Edge cases: empty compartments, missing meniscus data
"""

import os

import numpy as np
import pytest
import pyvista as pv

from pymskt.mesh import BoneMesh, Mesh
from pymskt.mesh.mesh_meniscus import (
    _get_single_compartment_coverage,
    analyze_meniscal_metrics,
    compute_meniscal_coverage,
)

CART_LABEL = 2
R_CART = 15.0  # radius of the circular cartilage region (mm)
PLATE_SIZE = 50.0  # side of the square tibial plate (mm)
IS_DIRECTION = np.array([0.0, 0.0, 1.0])


# ============================================================================
# Synthetic helpers
# ============================================================================


def _synthetic_coverage(n_cells_per_side, ring_inner, ring_outer, area_method):
    """
    Coverage of a circular cartilage region (radius R_CART) on a flat plate by a flat
    ring 2 mm above it. Mesh edge length is PLATE_SIZE / n_cells_per_side.
    """
    plate = pv.Plane(
        center=(0, 0, 0),
        direction=(0, 0, 1),
        i_size=PLATE_SIZE,
        j_size=PLATE_SIZE,
        i_resolution=n_cells_per_side,
        j_resolution=n_cells_per_side,
    ).triangulate()
    tibia = Mesh(mesh=plate)
    radius = np.linalg.norm(tibia.points[:, :2], axis=1)
    tibia["labels"] = np.where(radius <= R_CART, CART_LABEL, 0).astype(float)

    ring = pv.Disc(
        center=(0, 0, 2),
        inner=ring_inner,
        outer=ring_outer,
        normal=(0, 0, 1),
        r_res=20,
        c_res=720,
    ).triangulate()
    meniscus = Mesh(mesh=ring)

    out = _get_single_compartment_coverage(
        tibia_mesh=tibia,
        meniscus_mesh=meniscus,
        cart_label=CART_LABEL,
        is_direction=IS_DIRECTION,
        side_name="med",
        scalar_array_name="labels",
        ray_cast_length=10.0,
        area_method=area_method,
    )
    return out["med_cart_men_coverage"]


# ============================================================================
# Synthetic tests
# ============================================================================


@pytest.mark.parametrize("n_cells_per_side", [25, 50, 100])  # 2, 1, 0.5 mm edges
def test_coverage_synthetic_data(n_cells_per_side):
    """Area-weighted coverage matches the analytic value at every mesh resolution."""
    ring_inner, ring_outer = 10.0, 20.0
    true_coverage = 100 * (R_CART**2 - ring_inner**2) / R_CART**2  # 55.6%

    area_weighted = _synthetic_coverage(n_cells_per_side, ring_inner, ring_outer, "area_weighted")
    assert area_weighted == pytest.approx(true_coverage, abs=2.5)


@pytest.mark.parametrize("n_cells_per_side", [25, 50, 100])
def test_coverage_partial_coverage(n_cells_per_side):
    """
    The default "vertex" method is biased low: it drops boundary triangles, and the
    covered ring has more boundary per unit area than the whole cartilage disc.
    """
    vertex = _synthetic_coverage(n_cells_per_side, 10.0, 20.0, "vertex")
    area_weighted = _synthetic_coverage(n_cells_per_side, 10.0, 20.0, "area_weighted")
    assert vertex < area_weighted


@pytest.mark.parametrize(
    "n_cells_per_side, expected",
    [(25, 33.78), (50, 48.24), (100, 51.66)],
)
def test_coverage_vertex_method_unchanged_synthetic(n_cells_per_side, expected):
    """
    Lock the default "vertex" method on the synthetic geometry (true value 55.6%).
    These values come from the method as it was before area_method was added.
    """
    vertex = _synthetic_coverage(n_cells_per_side, 10.0, 20.0, "vertex")
    assert vertex == pytest.approx(expected, abs=0.01)


@pytest.mark.parametrize("area_method", ["vertex", "area_weighted"])
def test_coverage_full_coverage(area_method):
    """A meniscus over the whole cartilage region gives 100% with either method."""
    coverage = _synthetic_coverage(50, 0.0, 20.0, area_method)
    assert coverage == pytest.approx(100.0)


@pytest.mark.parametrize(
    "area_method",
    [
        pytest.param(
            "vertex",
            marks=pytest.mark.xfail(
                raises=ValueError,
                strict=True,
                reason=(
                    "Pre-existing: with nothing covered, remove_points leaves an empty mesh "
                    "and pyvista raises on its empty 'Normals' array."
                ),
            ),
        ),
        "area_weighted",
    ],
)
def test_coverage_no_coverage(area_method):
    """A meniscus entirely outside the cartilage region gives 0% with either method."""
    coverage = _synthetic_coverage(50, 16.0, 20.0, area_method)
    assert coverage == pytest.approx(0.0)


def test_coverage_invalid_area_method():
    """An unknown area_method raises before any computation."""
    with pytest.raises(ValueError, match="area_method"):
        compute_meniscal_coverage(None, None, None, 2, 3, area_method="cells")
    with pytest.raises(ValueError, match="area_method"):
        analyze_meniscal_metrics(pv.Sphere(), pv.Sphere(), None, 2, 3, coverage_area_method="cells")


# ============================================================================
# Real-data tests
# ============================================================================


def _path_test_knee():
    test_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(test_dir, "..", "..", "..", "data")
    path = os.path.join(data_dir, "SAG_3D_DESS_RIGHT_bones_cart_men_fib-label.nrrd")
    if not os.path.exists(path):
        pytest.skip(f"Test data not found: {path}")
    return path


def _build_knee():
    """Tibia with cartilage regions plus medial and lateral menisci from the test knee."""
    path = _path_test_knee()
    tibia = BoneMesh(
        path_seg_image=path,
        label_idx=6,
        dict_cartilage_labels={"medial": 2, "lateral": 3},
    )
    tibia.create_mesh()
    tibia.calc_cartilage_thickness()
    tibia.assign_cartilage_regions()

    med_meniscus = Mesh(path_seg_image=path, label_idx=10)
    med_meniscus.create_mesh()
    med_meniscus.consistent_faces()

    lat_meniscus = Mesh(path_seg_image=path, label_idx=9)
    lat_meniscus.create_mesh()
    lat_meniscus.consistent_faces()
    return tibia, med_meniscus, lat_meniscus


@pytest.fixture(scope="module")
def knee_meshes():
    return _build_knee()


# Default ("vertex") output on the test knee, computed with pymskt before area_method
# was added (origin/main aa57368; pyvista 0.46.3, VTK 9.5.2). If these fail after a
# change to meshing, check that the change was intended before updating them.
EXPECTED_DEFAULT = {
    "medial_coverage_percent": 39.87405891,
    "medial_covered_area_mm2": 346.46686893,
    "medial_total_area_mm2": 868.9029368,
    "lateral_coverage_percent": 59.3241331,
    "lateral_covered_area_mm2": 438.11551078,
    "lateral_total_area_mm2": 738.51144191,
}


def test_coverage_default_unchanged_on_test_knee(knee_meshes):
    """The default call returns the same keys and values as before area_method existed."""
    tibia, med_meniscus, lat_meniscus = knee_meshes
    results = compute_meniscal_coverage(tibia, med_meniscus, lat_meniscus, 2, 3)

    assert set(results) == set(EXPECTED_DEFAULT)
    for key, expected in EXPECTED_DEFAULT.items():
        assert results[key] == pytest.approx(expected, rel=1e-4), key

    explicit = compute_meniscal_coverage(
        tibia, med_meniscus, lat_meniscus, 2, 3, area_method="vertex"
    )
    assert explicit == results


def test_coverage_area_weighted_keys_on_test_knee(knee_meshes):
    """Area-weighted results use suffixed keys only, and are higher than the default."""
    tibia, med_meniscus, lat_meniscus = knee_meshes
    results = compute_meniscal_coverage(
        tibia, med_meniscus, lat_meniscus, 2, 3, area_method="area_weighted"
    )

    assert set(results) == {f"{key}_area_weighted" for key in EXPECTED_DEFAULT}
    for side in ("medial", "lateral"):
        assert (
            results[f"{side}_coverage_percent_area_weighted"]
            > EXPECTED_DEFAULT[f"{side}_coverage_percent"]
        )


def test_meniscal_outcomes_area_weighted_not_served_from_cache():
    """
    BoneMesh.compute_meniscal_outcomes recomputes when the coverage area method
    changes, and the coverage properties return the method that was computed.
    """
    tibia, med_meniscus, lat_meniscus = _build_knee()
    tibia.set_menisci(medial_meniscus=med_meniscus, lateral_meniscus=lat_meniscus)

    default = tibia.compute_meniscal_outcomes()
    default_med = tibia.med_men_coverage
    assert default_med == default["medial_coverage_percent"]

    area_weighted = tibia.compute_meniscal_outcomes(coverage_area_method="area_weighted")
    assert "medial_coverage_percent" not in area_weighted
    assert tibia.med_men_coverage == area_weighted["medial_coverage_percent_area_weighted"]
    assert tibia.lat_men_coverage == area_weighted["lateral_coverage_percent_area_weighted"]
    assert tibia.med_men_coverage > default_med

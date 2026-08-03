#!/usr/bin/env python3
"""Audit HetroD lenient valid regions against all ScenarioNet GT states."""

from __future__ import annotations

import argparse
import json
import pickle
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon as PolygonPatch
from shapely.affinity import affine_transform
from shapely import intersects_xy

from visualize_hetrod_valid_regions import (
    AGENT_REGION_TYPES,
    TYPE_COLORS,
    build_agent_region_geometries,
    parse_osm,
    polygon_components,
)
from hetrod_regions import (
    HETROD_VALID_REGION_MARGIN_M,
    HETROD_VALID_REGION_POLICY,
)


# NumPy 2 pickles refer to numpy._core while the CAT-K environment uses NumPy 1.
if not hasattr(np, "_core"):
    import numpy.core
    import numpy.core.multiarray
    import numpy.core.numeric

    sys.modules.setdefault("numpy._core", numpy.core)
    sys.modules.setdefault("numpy._core.multiarray", numpy.core.multiarray)
    sys.modules.setdefault("numpy._core.numeric", numpy.core.numeric)


FUTURE_START_INDEX = 11
DIRECT_WAY_TYPES = {
    "line_thin",
    "line_thick",
    "virtual",
    "wall",
    "curbstone",
    "fence",
    "road_border",
}
TRACK_TO_REGION_TYPE = {
    "VEHICLE": "vehicle",
    "CYCLIST": "cyclist",
    "PEDESTRIAN": "pedestrian",
}


def load_pickle(path: Path):
    with path.open("rb") as handle:
        return pickle.load(handle)


def location_from_scenario_id(scenario_id: str) -> str:
    match = re.search(r"_loc([0-5])_", scenario_id)
    if not match:
        raise ValueError(f"Cannot infer location from {scenario_id}")
    return f"location{match.group(1)}"


def fit_raw_to_scenario_affine(
    parsed_map: dict[str, object],
    scenario: dict,
) -> tuple[np.ndarray, dict[str, float]]:
    raw_points = []
    scenario_points = []
    for way_id, way in parsed_map["ways"].items():
        if way["tags"].get("type") not in DIRECT_WAY_TYPES:
            continue
        feature = scenario["map_features"].get(str(way_id))
        if not feature or "polyline" not in feature:
            continue
        raw = np.asarray(way["points"], dtype=np.float64)
        transformed = np.asarray(feature["polyline"], dtype=np.float64)[:, :2]
        if raw.shape != transformed.shape:
            continue
        raw_points.append(raw)
        scenario_points.append(transformed)
    if not raw_points:
        raise ValueError(f"No direct OSM way matches in scenario {scenario['id']}")

    raw = np.concatenate(raw_points, axis=0)
    transformed = np.concatenate(scenario_points, axis=0)
    design = np.column_stack([raw, np.ones(len(raw))])
    coefficients = np.linalg.lstsq(design, transformed, rcond=None)[0]
    errors = np.linalg.norm(design @ coefficients - transformed, axis=1)
    return coefficients, {
        "num_alignment_points": int(len(raw)),
        "rmse_m": float(np.sqrt(np.mean(errors**2))),
        "max_error_m": float(errors.max()),
    }


def shapely_affine_parameters(coefficients: np.ndarray) -> list[float]:
    return [
        float(coefficients[0, 0]),
        float(coefficients[1, 0]),
        float(coefficients[0, 1]),
        float(coefficients[1, 1]),
        float(coefficients[2, 0]),
        float(coefficients[2, 1]),
    ]


def inverse_transform_points(points: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    homogeneous = np.eye(3, dtype=np.float64)
    homogeneous[:2, :2] = coefficients[:2, :].T
    homogeneous[:2, 2] = coefficients[2, :]
    inverse = np.linalg.inv(homogeneous)
    return (
        np.column_stack([points, np.ones(len(points))]) @ inverse.T
    )[:, :2]


def box_corners(
    centers: np.ndarray,
    headings: np.ndarray,
    lengths: np.ndarray,
    widths: np.ndarray,
) -> np.ndarray:
    forward = np.column_stack([np.cos(headings), np.sin(headings)])
    lateral = np.column_stack([-np.sin(headings), np.cos(headings)])
    forward *= (0.5 * lengths)[:, None]
    lateral *= (0.5 * widths)[:, None]
    return np.stack(
        [
            centers + forward + lateral,
            centers + forward - lateral,
            centers - forward + lateral,
            centers - forward - lateral,
        ],
        axis=1,
    )


def points_inside(geometry, points: np.ndarray) -> np.ndarray:
    return np.asarray(intersects_xy(geometry, points[:, 0], points[:, 1]), dtype=bool)


def new_counter() -> dict[str, int]:
    return {
        "num_scenarios": 0,
        "num_agents": 0,
        "num_agent_steps": 0,
        "num_center_inside": 0,
        "num_footprint_inside": 0,
        "num_agents_all_centers_inside": 0,
        "num_agents_all_footprints_inside": 0,
    }


def finalize_counter(counter: dict[str, int]) -> dict[str, float | int]:
    steps = counter["num_agent_steps"]
    agents = counter["num_agents"]
    return {
        **counter,
        "center_inside_rate": (
            counter["num_center_inside"] / steps if steps else None
        ),
        "footprint_inside_rate": (
            counter["num_footprint_inside"] / steps if steps else None
        ),
        "agents_all_centers_inside_rate": (
            counter["num_agents_all_centers_inside"] / agents if agents else None
        ),
        "agents_all_footprints_inside_rate": (
            counter["num_agents_all_footprints_inside"] / agents if agents else None
        ),
    }


def draw_audit_panel(
    ax,
    geometry,
    point_groups: dict[str, list[np.ndarray]],
    title: str,
) -> None:
    for polygon in polygon_components(geometry):
        ax.add_patch(
            PolygonPatch(
                np.asarray(polygon.exterior.coords),
                closed=True,
                facecolor="#DCEAF4",
                edgecolor="#333333",
                linewidth=0.7,
                alpha=0.75,
            )
        )
        for interior in polygon.interiors:
            ax.add_patch(
                PolygonPatch(
                    np.asarray(interior.coords),
                    closed=True,
                    facecolor="white",
                    edgecolor="#555555",
                    linewidth=0.6,
                )
            )

    styles = {
        "inside": ("#4D4D4D", 1.0, 0.08, "footprint inside"),
        "corner_outside": ("#F39C12", 5.0, 0.45, "center in, corner out"),
        "center_outside": ("#D62728", 8.0, 0.72, "center outside"),
    }
    for key, (color, size, alpha, label) in styles.items():
        arrays = point_groups.get(key, [])
        if not arrays:
            continue
        points = np.concatenate(arrays, axis=0)
        if len(points) > 100_000:
            stride = int(np.ceil(len(points) / 100_000))
            points = points[::stride]
        ax.scatter(
            points[:, 0],
            points[:, 1],
            s=size,
            c=color,
            alpha=alpha,
            linewidths=0,
            label=label,
            zorder=4,
        )
    min_x, min_y, max_x, max_y = geometry.bounds
    margin = max(8.0, 0.04 * max(max_x - min_x, max_y - min_y))
    ax.set_xlim(min_x - margin, max_x + margin)
    ax.set_ylim(min_y - margin, max_y + margin)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(color="#DDDDDD", linestyle=":", linewidth=0.4)
    ax.set_title(title, fontsize=9, fontweight="bold")
    ax.tick_params(labelsize=6)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt-dir", required=True, type=Path)
    parser.add_argument("--maps-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--shared-surface",
        action="store_true",
        help=(
            "Audit a permissive physical-surface policy: cyclists may use all "
            "mapped vehicle/cyclist/pedestrian surfaces and pedestrians may use "
            "all mapped surfaces. Vehicle regions remain unchanged."
        ),
    )
    parser.add_argument(
        "--footprint-margin-m",
        type=float,
        default=0.0,
        help="Optional diagnostic outward margin around each valid region.",
    )
    parser.add_argument("--vehicle-margin-m", type=float)
    parser.add_argument("--cyclist-margin-m", type=float)
    parser.add_argument("--pedestrian-margin-m", type=float)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    parsed_maps = {}
    raw_regions = {}
    margins_by_type = {
        "vehicle": (
            args.footprint_margin_m
            if args.vehicle_margin_m is None
            else args.vehicle_margin_m
        ),
        "cyclist": (
            args.footprint_margin_m
            if args.cyclist_margin_m is None
            else args.cyclist_margin_m
        ),
        "pedestrian": (
            args.footprint_margin_m
            if args.pedestrian_margin_m is None
            else args.pedestrian_margin_m
        ),
    }
    for index in range(6):
        location = f"location{index}"
        parsed = parse_osm(args.maps_dir / f"{location}.osm")
        parsed_maps[location] = parsed
        regions = build_agent_region_geometries(
            parsed,
            shared_surface=args.shared_surface,
            margin_m=args.footprint_margin_m,
            margins_by_type=margins_by_type,
        )
        raw_regions[location] = regions

    counters = defaultdict(new_counter)
    scenario_sets = defaultdict(set)
    point_groups = defaultdict(lambda: defaultdict(list))
    alignment_reports = []
    scenario_paths = sorted(
        path
        for path in args.gt_dir.glob("*.pkl")
        if path.name not in {"dataset_summary.pkl", "dataset_mapping.pkl"}
    )
    for scenario_index, path in enumerate(scenario_paths, start=1):
        scenario = load_pickle(path)
        scenario_id = str(scenario["id"])
        location = location_from_scenario_id(scenario_id)
        coefficients, alignment = fit_raw_to_scenario_affine(
            parsed_maps[location], scenario
        )
        alignment_reports.append({"scenario_id": scenario_id, **alignment})
        affine_parameters = shapely_affine_parameters(coefficients)

        scenario_types = set()
        for track in scenario["tracks"].values():
            region_type = TRACK_TO_REGION_TYPE.get(str(track.get("type", "")))
            if region_type is None:
                continue
            state = track["state"]
            validity = np.asarray(state["valid"], dtype=bool)
            validity[:FUTURE_START_INDEX] = False
            if not validity.any():
                continue
            scenario_types.add(region_type)
            geometry = affine_transform(
                raw_regions[location][region_type], affine_parameters
            )
            centers = np.asarray(state["position"], dtype=np.float64)[validity, :2]
            headings = np.asarray(state["heading"], dtype=np.float64)[validity]
            lengths = np.asarray(state["length"], dtype=np.float64)[validity]
            widths = np.asarray(state["width"], dtype=np.float64)[validity]
            center_inside = points_inside(geometry, centers)
            corners = box_corners(centers, headings, lengths, widths)
            corner_inside = points_inside(geometry, corners.reshape(-1, 2)).reshape(
                -1, 4
            )
            footprint_inside = corner_inside.all(axis=1)

            key = (location, region_type)
            counter = counters[key]
            counter["num_agents"] += 1
            counter["num_agent_steps"] += int(len(centers))
            counter["num_center_inside"] += int(center_inside.sum())
            counter["num_footprint_inside"] += int(footprint_inside.sum())
            counter["num_agents_all_centers_inside"] += int(center_inside.all())
            counter["num_agents_all_footprints_inside"] += int(
                footprint_inside.all()
            )

            raw_centers = inverse_transform_points(centers, coefficients)
            point_groups[key]["inside"].append(raw_centers[footprint_inside])
            point_groups[key]["corner_outside"].append(
                raw_centers[center_inside & ~footprint_inside]
            )
            point_groups[key]["center_outside"].append(
                raw_centers[~center_inside]
            )

        for region_type in scenario_types:
            scenario_sets[(location, region_type)].add(scenario_id)

        if scenario_index % 100 == 0:
            print(f"Audited {scenario_index}/{len(scenario_paths)} scenarios")

    results = {}
    for location in parsed_maps:
        results[location] = {}
        for region_type in AGENT_REGION_TYPES:
            key = (location, region_type)
            counters[key]["num_scenarios"] = len(scenario_sets[key])
            results[location][region_type] = finalize_counter(counters[key])

    alignment_rmse = np.asarray(
        [report["rmse_m"] for report in alignment_reports], dtype=np.float64
    )
    alignment_max = np.asarray(
        [report["max_error_m"] for report in alignment_reports], dtype=np.float64
    )
    report = {
        "policy": (
            "diagnostic-shared-surface"
            if args.shared_surface
            else (
                HETROD_VALID_REGION_POLICY
                if margins_by_type == HETROD_VALID_REGION_MARGIN_M
                else "diagnostic-type-specific"
            )
        ),
        "footprint_margin_m": args.footprint_margin_m,
        "margins_by_type_m": margins_by_type,
        "split": args.gt_dir.parent.name,
        "future_start_index": FUTURE_START_INDEX,
        "num_scenarios": len(scenario_paths),
        "coverage": results,
        "alignment": {
            "mean_rmse_m": float(alignment_rmse.mean()),
            "max_rmse_m": float(alignment_rmse.max()),
            "max_point_error_m": float(alignment_max.max()),
        },
    }
    report_path = args.output_dir / "gt_valid_region_coverage.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    fig, axes = plt.subplots(6, 3, figsize=(15, 25), dpi=130)
    for row, location in enumerate(parsed_maps):
        for column, region_type in enumerate(AGENT_REGION_TYPES):
            stats = results[location][region_type]
            center_rate = stats["center_inside_rate"]
            footprint_rate = stats["footprint_inside_rate"]
            title = (
                f"{region_type.title()} · center {center_rate:.2%} · "
                f"footprint {footprint_rate:.2%}"
                if center_rate is not None
                else f"{region_type.title()} · no GT"
            )
            draw_audit_panel(
                axes[row, column],
                raw_regions[location][region_type],
                point_groups[(location, region_type)],
                title,
            )
        axes[row, 0].set_ylabel(location, fontweight="bold")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3)
    fig.suptitle(
        f"HetroD {report['policy']} valid-region GT audit · "
        f"{len(scenario_paths)} validation scenarios",
        fontsize=16,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0.025, 1, 0.975))
    fig.savefig(args.output_dir / "all_locations_gt_coverage.png")
    plt.close(fig)
    print(f"Wrote {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

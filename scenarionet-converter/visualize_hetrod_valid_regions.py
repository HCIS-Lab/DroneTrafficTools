#!/usr/bin/env python3
"""Visualize candidate type-specific valid regions in HetroD OSM maps.

This intentionally reads the OSM maps directly so organizers can audit the
semantic conversion before rebuilding any ScenarioNet ground truth.
"""

from __future__ import annotations

import argparse
import json
import math
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, Polygon as PolygonPatch
from shapely.geometry import Polygon
from shapely.ops import unary_union

from hetrod_regions import (
    AGENT_REGION_TYPES,
    HETROD_LENIENT_MIN_HOLE_AREA_M2,
    HETROD_VALID_REGION_MARGIN_M,
    HETROD_VALID_REGION_POLICY,
    valid_agent_types_for_osm_tags,
)


TYPE_COLORS = {
    "vehicle": "#2878B5",
    "cyclist": "#2CA25F",
    "pedestrian": "#F28E2B",
}
BACKGROUND_COLOR = "#D9D9D9"
FREESPACE_COLOR = "#8E63B0"
BOUNDARY_COLOR = "#262626"
EARTH_RADIUS_M = 6_378_137.0


def local_xy(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Project one small map with a local equirectangular approximation."""
    lat0 = math.radians(float(np.mean(lat)))
    lon0 = math.radians(float(np.mean(lon)))
    x = EARTH_RADIUS_M * (np.radians(lon) - lon0) * math.cos(lat0)
    y = EARTH_RADIUS_M * (np.radians(lat) - math.radians(float(np.mean(lat))))
    return np.column_stack([x, y])


def resample_polyline(points: np.ndarray, count: int) -> np.ndarray:
    if len(points) == count:
        return points.copy()
    distances = np.concatenate(
        [[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    )
    if distances[-1] <= 1e-9:
        return np.repeat(points[:1], count, axis=0)
    targets = np.linspace(0.0, distances[-1], count)
    return np.column_stack(
        [np.interp(targets, distances, points[:, axis]) for axis in range(2)]
    )


def join_way_parts(parts: list[np.ndarray]) -> np.ndarray | None:
    """Join lanelet boundary ways by their nearest endpoints."""
    remaining = [part for part in parts if len(part) >= 2]
    if not remaining:
        return None
    joined = remaining.pop(0).copy()
    while remaining:
        candidates = []
        for index, part in enumerate(remaining):
            candidates.extend(
                [
                    (np.linalg.norm(joined[-1] - part[0]), index, False, False),
                    (np.linalg.norm(joined[-1] - part[-1]), index, True, False),
                    (np.linalg.norm(joined[0] - part[-1]), index, False, True),
                    (np.linalg.norm(joined[0] - part[0]), index, True, True),
                ]
            )
        _, index, reverse, prepend = min(candidates, key=lambda item: item[0])
        part = remaining.pop(index)
        if reverse:
            part = part[::-1]
        if prepend:
            joined = np.vstack([part[:-1], joined])
        else:
            joined = np.vstack([joined, part[1:]])
    return joined


def closed_rings_from_way_parts(
    parts: list[np.ndarray],
    endpoint_tolerance_m: float = 0.2,
) -> list[np.ndarray]:
    """Assemble multipolygon outer members without requiring Shapely."""
    remaining = [part.copy() for part in parts if len(part) >= 2]
    rings = []
    while remaining:
        joined = remaining.pop(0)
        while remaining and not np.allclose(
            joined[0], joined[-1], atol=endpoint_tolerance_m
        ):
            candidates = []
            for index, part in enumerate(remaining):
                candidates.extend(
                    [
                        (np.linalg.norm(joined[-1] - part[0]), index, False),
                        (np.linalg.norm(joined[-1] - part[-1]), index, True),
                    ]
                )
            distance, index, reverse = min(candidates, key=lambda item: item[0])
            if distance > endpoint_tolerance_m:
                break
            part = remaining.pop(index)
            if reverse:
                part = part[::-1]
            joined = np.vstack([joined, part[1:]])
        if not np.allclose(joined[0], joined[-1], atol=endpoint_tolerance_m):
            joined = np.vstack([joined, joined[:1]])
        if len(joined) >= 4:
            rings.append(joined)
    return rings


def polygon_from_boundaries(
    left: np.ndarray | None,
    right: np.ndarray | None,
) -> np.ndarray | None:
    if left is None or right is None:
        return None
    if np.dot(left[-1] - left[0], right[-1] - right[0]) < 0:
        right = right[::-1]
    count = max(len(left), len(right))
    left = resample_polyline(left, count)
    right = resample_polyline(right, count)
    polygon = np.vstack([left, right[::-1], left[:1]])
    if len(polygon) < 4 or not np.isfinite(polygon).all():
        return None
    return polygon


def polygon_area(polygon: np.ndarray) -> float:
    x = polygon[:, 0]
    y = polygon[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))


def polygon_components(geometry) -> list[Polygon]:
    if geometry.is_empty:
        return []
    if geometry.geom_type == "Polygon":
        return [geometry]
    if geometry.geom_type in {"MultiPolygon", "GeometryCollection"}:
        polygons = []
        for component in geometry.geoms:
            polygons.extend(polygon_components(component))
        return polygons
    return []


def valid_polygon(exterior: np.ndarray, holes: list[np.ndarray] | None = None):
    geometry = Polygon(exterior, holes=holes or [])
    return geometry if geometry.is_valid else geometry.buffer(0)


def fill_small_holes(geometry):
    cleaned = []
    for polygon in polygon_components(geometry):
        holes = [
            interior.coords
            for interior in polygon.interiors
            if Polygon(interior).area >= HETROD_LENIENT_MIN_HOLE_AREA_M2
        ]
        cleaned.append(Polygon(polygon.exterior.coords, holes=holes))
    return unary_union(cleaned)


def build_agent_region_geometries(
    parsed: dict[str, object],
    *,
    shared_surface: bool = False,
    margin_m: float = 0.0,
    margins_by_type: dict[str, float] | None = None,
) -> dict[str, object]:
    """Build type-specific regions, with optional lenient shared-surface policy."""
    regions = {}
    for agent_type in AGENT_REGION_TYPES:
        geometries = [
            valid_polygon(
                lanelet["polygon"],
                holes=lanelet.get("holes", []),
            )
            for lanelet in parsed["lanelets"]
            if agent_type in lanelet["valid_for"]
        ]
        if agent_type == "pedestrian":
            geometries.extend(
                valid_polygon(polygon) for polygon in parsed["crosswalks"]
            )
        regions[agent_type] = fill_small_holes(unary_union(geometries))
    if shared_surface:
        shared = fill_small_holes(unary_union(list(regions.values())))
        regions["cyclist"] = shared
        regions["pedestrian"] = shared
    margins = margins_by_type or {
        agent_type: margin_m for agent_type in AGENT_REGION_TYPES
    }
    regions = {
        agent_type: (
            geometry.buffer(float(margins.get(agent_type, 0.0)))
            if margins.get(agent_type, 0.0)
            else geometry
        )
        for agent_type, geometry in regions.items()
    }
    return regions


def parse_osm(path: Path) -> dict[str, object]:
    root = ET.parse(path).getroot()
    raw_nodes = {}
    for node in root.findall("node"):
        raw_nodes[node.attrib["id"]] = (
            float(node.attrib["lat"]),
            float(node.attrib["lon"]),
        )
    node_ids = list(raw_nodes)
    lat = np.asarray([raw_nodes[node_id][0] for node_id in node_ids])
    lon = np.asarray([raw_nodes[node_id][1] for node_id in node_ids])
    xy = local_xy(lat, lon)
    nodes = {node_id: point for node_id, point in zip(node_ids, xy)}

    ways = {}
    for way in root.findall("way"):
        way_id = way.attrib["id"]
        refs = [nd.attrib["ref"] for nd in way.findall("nd")]
        tags = {tag.attrib["k"]: tag.attrib["v"] for tag in way.findall("tag")}
        points = np.asarray([nodes[ref] for ref in refs if ref in nodes])
        ways[way_id] = {"points": points, "tags": tags}

    lanelets = []
    for relation in root.findall("relation"):
        tags = {tag.attrib["k"]: tag.attrib["v"] for tag in relation.findall("tag")}
        relation_type = tags.get("type")
        subtype, valid_for, inference = valid_agent_types_for_osm_tags(tags)
        if relation_type == "multipolygon":
            if not valid_for:
                continue
            outer_parts = [
                ways[member.attrib["ref"]]["points"]
                for member in relation.findall("member")
                if member.attrib.get("type") == "way"
                and member.attrib.get("role") == "outer"
                and member.attrib["ref"] in ways
            ]
            inner_parts = [
                ways[member.attrib["ref"]]["points"]
                for member in relation.findall("member")
                if member.attrib.get("type") == "way"
                and member.attrib.get("role") == "inner"
                and member.attrib["ref"] in ways
            ]
            outer_geometry = unary_union(
                [
                    Polygon(ring)
                    for ring in closed_rings_from_way_parts(outer_parts)
                ]
            )
            if inner_parts:
                inner_geometry = unary_union(
                    [
                        Polygon(ring)
                        for ring in closed_rings_from_way_parts(inner_parts)
                    ]
                )
                outer_geometry = outer_geometry.difference(inner_geometry)
            for polygon_index, geometry in enumerate(
                polygon_components(outer_geometry)
            ):
                lanelets.append(
                    {
                        "id": f"{relation.attrib['id']}:{polygon_index}",
                        "subtype": subtype,
                        "valid_for": valid_for,
                        "polygon": np.asarray(geometry.exterior.coords),
                        "holes": [
                            np.asarray(interior.coords)
                            for interior in geometry.interiors
                        ],
                        "source": "multipolygon",
                        "inference": inference,
                    }
                )
            continue
        if relation_type != "lanelet":
            continue
        members = [
            {
                "ref": member.attrib["ref"],
                "role": member.attrib.get("role", ""),
                "type": member.attrib.get("type", ""),
            }
            for member in relation.findall("member")
        ]
        left = join_way_parts(
            [
                ways[member["ref"]]["points"]
                for member in members
                if member["type"] == "way"
                and member["role"] == "left"
                and member["ref"] in ways
            ]
        )
        right = join_way_parts(
            [
                ways[member["ref"]]["points"]
                for member in members
                if member["type"] == "way"
                and member["role"] == "right"
                and member["ref"] in ways
            ]
        )
        polygon = polygon_from_boundaries(left, right)
        if polygon is None:
            continue
        count = max(len(left), len(right))
        aligned_right = right
        if np.dot(left[-1] - left[0], right[-1] - right[0]) < 0:
            aligned_right = right[::-1]
        left_resampled = resample_polyline(left, count)
        right_resampled = resample_polyline(aligned_right, count)
        centerline = (left_resampled + right_resampled) / 2.0
        signs = []
        for point_index in range(0, len(centerline) - 1, 5):
            direction = centerline[point_index + 1] - centerline[point_index]
            left_offset = left_resampled[point_index] - centerline[point_index]
            signs.append(
                np.sign(
                    direction[0] * left_offset[1]
                    - direction[1] * left_offset[0]
                )
            )
        if signs and np.mean(signs) <= 0:
            centerline = centerline[::-1]
        lanelets.append(
            {
                "id": relation.attrib["id"],
                "subtype": subtype,
                "valid_for": valid_for,
                "polygon": polygon,
                "holes": [],
                "centerline": centerline,
                "source": "lanelet",
                "inference": inference,
            }
        )

    crosswalks = []
    boundaries = []
    for way in ways.values():
        points = way["points"]
        if len(points) < 2:
            continue
        way_type = way["tags"].get("type", "")
        if way_type in {"zebra", "zebra_marking"}:
            if len(points) == 2:
                direction = points[1] - points[0]
                length = np.linalg.norm(direction)
                if length > 1e-9:
                    perpendicular = np.array([-direction[1], direction[0]]) / length
                    offset = 1.5 * perpendicular
                    points = np.vstack(
                        [
                            points[0] + offset,
                            points[1] + offset,
                            points[1] - offset,
                            points[0] - offset,
                            points[0] + offset,
                        ]
                    )
            elif not np.allclose(points[0], points[-1]):
                points = np.vstack([points, points[:1]])
            crosswalks.append(points)
        if way_type in {"wall", "curbstone", "fence", "road_border"}:
            boundaries.append(points)

    return {
        "lanelets": lanelets,
        "crosswalks": crosswalks,
        "boundaries": boundaries,
        "ways": ways,
    }


def draw_location(
    axes: np.ndarray,
    location: str,
    parsed: dict[str, object],
    *,
    shared_surface: bool = False,
    margin_m: float = 0.0,
    margins_by_type: dict[str, float] | None = None,
) -> dict[str, object]:
    lanelets = parsed["lanelets"]
    crosswalks = parsed["crosswalks"]
    boundaries = parsed["boundaries"]
    all_points = [lanelet["polygon"] for lanelet in lanelets]
    all_points.extend(crosswalks)
    all_points.extend(boundaries)
    extent = np.concatenate(all_points, axis=0)
    x_margin = max(8.0, 0.04 * float(np.ptp(extent[:, 0])))
    y_margin = max(8.0, 0.04 * float(np.ptp(extent[:, 1])))
    limits = (
        float(extent[:, 0].min() - x_margin),
        float(extent[:, 0].max() + x_margin),
        float(extent[:, 1].min() - y_margin),
        float(extent[:, 1].max() + y_margin),
    )

    subtype_counts = Counter(lanelet["subtype"] for lanelet in lanelets)
    inference_counts = Counter(
        lanelet["inference"] for lanelet in lanelets if lanelet.get("inference")
    )
    stats = {
        "location": location,
        "lanelet_subtypes": dict(sorted(subtype_counts.items())),
        "subtype_inferences": dict(sorted(inference_counts.items())),
    }
    region_geometries = build_agent_region_geometries(
        parsed,
        shared_surface=shared_surface,
        margin_m=margin_m,
        margins_by_type=margins_by_type,
    )
    for ax, agent_type in zip(axes, AGENT_REGION_TYPES):
        for lanelet in lanelets:
            polygon = lanelet["polygon"]
            valid_for = lanelet["valid_for"]
            is_active = agent_type in valid_for
            facecolor = "none" if is_active else BACKGROUND_COLOR
            alpha = 0.75 if is_active else 0.10
            edgecolor = (
                FREESPACE_COLOR
                if lanelet["subtype"] == "freespace"
                else ("#555555" if is_active else "#AAAAAA")
            )
            ax.add_patch(
                PolygonPatch(
                    polygon,
                    closed=True,
                    facecolor=facecolor,
                    edgecolor=edgecolor,
                    linewidth=0.75 if lanelet["subtype"] == "freespace" else 0.45,
                    linestyle="--" if lanelet["subtype"] == "freespace" else "-",
                    alpha=alpha,
                )
            )
        merged = region_geometries[agent_type]
        merged_components = polygon_components(merged)
        for geometry in merged_components:
            ax.add_patch(
                PolygonPatch(
                    np.asarray(geometry.exterior.coords),
                    closed=True,
                    facecolor=TYPE_COLORS[agent_type],
                    edgecolor="#333333",
                    linewidth=0.65,
                    alpha=0.46,
                )
            )
            for interior in geometry.interiors:
                ax.add_patch(
                    PolygonPatch(
                        np.asarray(interior.coords),
                        closed=True,
                        facecolor="white",
                        edgecolor="#555555",
                        linewidth=0.6,
                        alpha=1.0,
                    )
                )
        for boundary in boundaries:
            ax.plot(
                boundary[:, 0],
                boundary[:, 1],
                color=BOUNDARY_COLOR,
                linewidth=0.6,
                alpha=0.65,
            )
        area = float(merged.area)
        stats[agent_type] = {
            "num_polygons_after_union": len(merged_components),
            "union_area_m2": area,
        }
        ax.set_title(
            f"{agent_type.title()}\n{len(merged_components)} union polygons · {area:,.0f} m²",
            fontsize=10,
            fontweight="bold",
        )
        ax.set_xlim(limits[0], limits[1])
        ax.set_ylim(limits[2], limits[3])
        ax.set_aspect("equal", adjustable="box")
        ax.grid(color="#DDDDDD", linewidth=0.4, linestyle=":")
        ax.tick_params(labelsize=6)
        ax.set_xlabel("local X (m)", fontsize=7)
    axes[0].set_ylabel(f"{location}\nlocal Y (m)", fontsize=9, fontweight="bold")
    return stats


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--maps-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--shared-surface", action="store_true")
    parser.add_argument(
        "--margin-m",
        type=float,
        help="Uniform override; defaults to the standard per-type margins.",
    )
    parser.add_argument("--vehicle-margin-m", type=float)
    parser.add_argument("--cyclist-margin-m", type=float)
    parser.add_argument("--pedestrian-margin-m", type=float)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    map_paths = [args.maps_dir / f"location{index}.osm" for index in range(6)]
    missing = [str(path) for path in map_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing maps: {missing}")

    parsed_maps = {path.stem: parse_osm(path) for path in map_paths}
    fallback_margins = (
        HETROD_VALID_REGION_MARGIN_M
        if args.margin_m is None
        else {agent_type: args.margin_m for agent_type in AGENT_REGION_TYPES}
    )
    margins_by_type = {
        "vehicle": (
            fallback_margins["vehicle"]
            if args.vehicle_margin_m is None
            else args.vehicle_margin_m
        ),
        "cyclist": (
            fallback_margins["cyclist"]
            if args.cyclist_margin_m is None
            else args.cyclist_margin_m
        ),
        "pedestrian": (
            fallback_margins["pedestrian"]
            if args.pedestrian_margin_m is None
            else args.pedestrian_margin_m
        ),
    }
    margin_label = " · ".join(
        f"{agent_type} {margin:g} m"
        for agent_type, margin in margins_by_type.items()
    )
    all_stats = []
    for location, parsed in parsed_maps.items():
        fig, axes = plt.subplots(1, 3, figsize=(15, 5), dpi=150)
        stats = draw_location(
            np.asarray(axes),
            location,
            parsed,
            shared_surface=args.shared_surface,
            margin_m=0.0 if args.margin_m is None else args.margin_m,
            margins_by_type=margins_by_type,
        )
        stats["policy"] = (
            "diagnostic-shared-surface"
            if args.shared_surface
            else HETROD_VALID_REGION_POLICY
        )
        stats["margins_by_type_m"] = margins_by_type
        all_stats.append(stats)
        fig.suptitle(
            f"HetroD {location}: shared-surface valid regions\n{margin_label}"
            if args.shared_surface
            else f"HetroD {location}: type-specific valid regions\n{margin_label}",
            fontsize=14,
            fontweight="bold",
        )
        fig.legend(
            handles=[
                Patch(facecolor=TYPE_COLORS["vehicle"], label="active valid region"),
                Patch(facecolor=BACKGROUND_COLOR, label="other lanelet"),
                Patch(
                    facecolor="none",
                    edgecolor=FREESPACE_COLOR,
                    linestyle="--",
                    label="freespace (shared lenient region)",
                ),
                Patch(facecolor="none", edgecolor=BOUNDARY_COLOR, label="physical boundary"),
            ],
            loc="lower center",
            ncol=4,
            fontsize=8,
        )
        fig.tight_layout(rect=(0, 0.07, 1, 0.94))
        fig.savefig(args.output_dir / f"{location}_valid_regions.png")
        plt.close(fig)

    fig, axes = plt.subplots(6, 3, figsize=(15, 25), dpi=130)
    for row, (location, parsed) in enumerate(parsed_maps.items()):
        draw_location(
            axes[row],
            location,
            parsed,
            shared_surface=args.shared_surface,
            margin_m=0.0 if args.margin_m is None else args.margin_m,
            margins_by_type=margins_by_type,
        )
    fig.suptitle(
        (
            "HetroD shared-surface valid regions by location and agent type\n"
            f"Vehicle surface preserved · cyclist/pedestrian surfaces shared · "
            f"{margin_label}"
            if args.shared_surface
            else
            "HetroD type-specific valid regions by location and agent type\n"
            f"Per-type OSM semantics preserved · {margin_label}"
        ),
        fontsize=16,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(args.output_dir / "all_locations_valid_regions.png")
    plt.close(fig)

    stats_path = args.output_dir / "valid_region_stats.json"
    stats_path.write_text(json.dumps(all_stats, indent=2), encoding="utf-8")
    print(f"Wrote {len(map_paths)} location figures, overview, and {stats_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

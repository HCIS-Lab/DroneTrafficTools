#!/usr/bin/env python3
import os
import math
import argparse
import pandas as pd
import numpy as np
import pickle
import shutil
import copy
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import defaultdict

from numpy.linalg import norm
from scipy.interpolate import interp1d
import utm

from hetrod_regions import (
    HETROD_LENIENT_MIN_HOLE_AREA_M2,
    HETROD_VALID_REGION_MARGIN_M,
    HETROD_VALID_REGION_KEYS,
    HETROD_VALID_REGION_SCHEMA_VERSION,
    PEDESTRIAN_CORE_REGION_SUBTYPES,
    PEDESTRIAN_CROSSWALK_REGION_SUBTYPES,
    SHARED_LENIENT_REGION_SUBTYPES,
    VEHICLE_REGION_SUBTYPES,
    region_definition,
    valid_agent_types_for_osm_tags,
)

try:
    from metadrive.scenario import ScenarioDescription as SD
    from metadrive.type import MetaDriveType
except ImportError:
    raise ImportError("Please install ScenarioNet / MetaDrive environment to use these imports.")


AGENT_TYPE_MAPPING = {
    "car": MetaDriveType.VEHICLE,
    "truck_bus": MetaDriveType.VEHICLE,
    "truck": MetaDriveType.VEHICLE,
    "bus": MetaDriveType.VEHICLE,
    "pedestrian": MetaDriveType.PEDESTRIAN,
    "bicycle": MetaDriveType.CYCLIST,
    "motorcycle": MetaDriveType.CYCLIST,
    "unknown": MetaDriveType.OTHER,
}


WAYMO_DT = 0.1
WAYMO_SCENARIO_LENGTH = 91
WAYMO_CURRENT_TIME_INDEX = 10


def lonlat_to_local(lat, lon, xUtmOrigin, yUtmOrigin):
    easting, northing, _, _ = utm.from_latlon(lat, lon)
    return easting - xUtmOrigin, northing - yUtmOrigin


def map_osm_to_md_type(osm_type, subtype=None):
    if osm_type == "lanelet":
        return MetaDriveType.LANE_SURFACE_STREET
    if osm_type == "line_thin":
        if subtype == "solid_solid":
            return MetaDriveType.LINE_SOLID_DOUBLE_YELLOW
        if subtype == "solid":
            return MetaDriveType.LINE_SOLID_SINGLE_WHITE
        if subtype == "dashed":
            return MetaDriveType.LINE_BROKEN_SINGLE_WHITE
        return MetaDriveType.LINE_SOLID_SINGLE_WHITE
    if osm_type == "line_thick":
        if subtype == "solid":
            return MetaDriveType.LINE_SOLID_DOUBLE_WHITE
        if subtype == "dashed":
            return MetaDriveType.LINE_SOLID_DOUBLE_YELLOW
        return MetaDriveType.LINE_SOLID_DOUBLE_WHITE
    if osm_type in {"wall", "curbstone", "fence", "road_border"}:
        return MetaDriveType.BOUNDARY_LINE
    if osm_type in {"zebra_marking", "zebra"}:
        return MetaDriveType.CROSSWALK
    if osm_type == "virtual":
        return MetaDriveType.LINE_BROKEN_SINGLE_WHITE
    if osm_type in {"traffic_light", "multipolygon", "regulatory_element"}:
        return None
    return None


def parse_speed_limit_kmh(tags, default=50.0):
    raw = tags.get("speed_limit") or tags.get("maxspeed")
    if not raw:
        return float(default)

    value = raw.strip().lower()
    match = re.search(r"([0-9]+(?:\.[0-9]*)?)", value)
    if not match:
        return float(default)

    speed = float(match.group(1))
    if "mph" in value or "mile" in value:
        speed *= 1.60934
    return speed


def are_boundaries_aligned(left_coords, right_coords):
    left_dir = np.array(left_coords[-1]) - np.array(left_coords[0])
    right_dir = np.array(right_coords[-1]) - np.array(right_coords[0])
    return np.dot(left_dir, right_dir) >= 0


def resample_coords(coords, num_points):
    if len(coords) < 2:
        return np.array(coords)

    distance = np.cumsum(
        [0] + [norm(np.array(coords[i]) - np.array(coords[i - 1])) for i in range(1, len(coords))]
    )
    if distance[-1] <= 0:
        return np.array(coords)

    distance /= distance[-1]
    interpolator = interp1d(distance, np.array(coords), axis=0, kind="linear")
    return interpolator(np.linspace(0, 1, num_points))


def compute_continuous_valid_length(valid_array):
    max_length = current_length = 0
    for v in valid_array:
        if v:
            current_length += 1
            max_length = max(max_length, current_length)
        else:
            current_length = 0
    return max_length


def compute_lane_direction(polyline, eps=1e-6):
    if polyline is None:
        return None
    pts = np.asarray(polyline)
    if pts.shape[0] < 2:
        return None
    start = pts[0][:2]
    for next_pt in pts[1:]:
        vec = next_pt[:2] - start
        vec_norm = np.linalg.norm(vec)
        if vec_norm > eps:
            return vec / vec_norm
    return None


def read_hetrod_data(prefix, data_dir):
    rec_meta_path = os.path.join(data_dir, f"{prefix}_recordingMeta.csv")
    tracks_path = os.path.join(data_dir, f"{prefix}_tracks.csv")
    tracks_meta_path = os.path.join(data_dir, f"{prefix}_tracksMeta.csv")

    rec_meta_df = pd.read_csv(rec_meta_path)
    meta_row = rec_meta_df.iloc[0]

    if "frameRate" in meta_row:
        frame_rate = float(meta_row["frameRate"])
    elif "frame_rate" in meta_row:
        frame_rate = float(meta_row["frame_rate"])
    elif "FrameRate" in meta_row:
        frame_rate = float(meta_row["FrameRate"])
    else:
        raise KeyError("Frame rate column not found in recording meta CSV.")

    dt = 1.0 / frame_rate
    xUtmOrigin = float(meta_row["xUtmOrigin"])
    yUtmOrigin = float(meta_row["yUtmOrigin"])

    if "locationId" not in meta_row:
        raise KeyError("No 'locationId' column found in recordingMeta!")
    location_id = int(meta_row["locationId"])

    tracks_meta_df = pd.read_csv(tracks_meta_path)
    tracks_meta = {}
    for _, row in tracks_meta_df.iterrows():
        track_id = str(int(row["trackId"]))
        tracks_meta[track_id] = {
            "initialFrame": int(row["initialFrame"]),
            "finalFrame": int(row["finalFrame"]),
            "width": float(row["width"]),
            "length": float(row["length"]),
            "agent_type": str(row["class"]).strip(),
        }

    tracks_df = pd.read_csv(tracks_path)
    agents = {}
    for _, row in tracks_df.iterrows():
        track_id = str(int(row["trackId"]))
        rec = {
            "frame": int(row["frame"]),
            "x": float(row["xCenter"]),
            "y": float(row["yCenter"]),
            "heading": float(row["heading"]),
            "vx": float(row["xVelocity"]),
            "vy": float(row["yVelocity"]),
        }
        agents.setdefault(track_id, []).append(rec)

    return frame_rate, dt, xUtmOrigin, yUtmOrigin, location_id, tracks_meta, agents


def process_agents_direct(tracks_meta, agents):
    rows = []
    for track_id, records in agents.items():
        records = sorted(records, key=lambda r: r["frame"])
        if track_id in tracks_meta:
            meta = tracks_meta[track_id]
            avg_width = meta["width"]
            avg_height = meta["length"]
            agent_type = meta["agent_type"]
        else:
            avg_width, avg_height = 0.0, 0.0
            agent_type = "unknown"

        for r in records:
            psi_rad = math.radians(r["heading"])
            if psi_rad > math.pi:
                psi_rad -= 2 * math.pi
            rows.append(
                {
                    "agent_id": track_id,
                    "frame_number": r["frame"],
                    "agent_type": agent_type,
                    "x_position_m": r["x"],
                    "y_position_m": r["y"],
                    "avg_width_m": avg_width,
                    "avg_height_m": avg_height,
                    "psi_rad_rad": psi_rad,
                    "vx_m_s": r["vx"],
                    "vy_m_s": r["vy"],
                }
            )
    return rows


def split_into_segments(rows, segment_size):
    if not rows:
        return []

    min_frame = min(r["frame_number"] for r in rows)
    max_frame = max(r["frame_number"] for r in rows)
    num_segments = math.ceil((max_frame - min_frame + 1) / segment_size)

    segments = [[] for _ in range(num_segments)]
    for r in rows:
        seg_index = (r["frame_number"] - min_frame) // segment_size
        seg_index = max(0, min(seg_index, num_segments - 1))
        segments[seg_index].append(r)
    return [seg for seg in segments if seg]


def compute_waymo_frame_offsets(frame_rate, target_dt=WAYMO_DT, scenario_length=WAYMO_SCENARIO_LENGTH):
    offsets = [int(round(i * target_dt * frame_rate)) for i in range(scenario_length)]
    if len(set(offsets)) != len(offsets):
        raise ValueError(f"frame_rate={frame_rate} is too low to sample unique {scenario_length} steps at dt={target_dt}")
    return offsets


def split_rows_into_waymo_segments(rows, frame_rate, scenario_length=WAYMO_SCENARIO_LENGTH, target_dt=WAYMO_DT):
    if not rows:
        return []

    frame_offsets = compute_waymo_frame_offsets(frame_rate, target_dt=target_dt, scenario_length=scenario_length)
    raw_window = frame_offsets[-1] + 1
    min_frame = min(r["frame_number"] for r in rows)
    max_frame = max(r["frame_number"] for r in rows)

    segments = []
    start_frame = min_frame
    while start_frame + raw_window - 1 <= max_frame:
        sampled_frames = [start_frame + offset for offset in frame_offsets]
        sampled_set = set(sampled_frames)
        seg_rows = [r for r in rows if r["frame_number"] in sampled_set]
        if seg_rows:
            segments.append({"rows": seg_rows, "frames": sampled_frames})
        start_frame += raw_window

    return segments


osm_cache = {}


def parse_osm_map(osm_file, xUtmOrigin, yUtmOrigin):
    import xml.etree.ElementTree as ET
    from shapely.geometry import LineString, MultiLineString, Polygon
    from shapely.geometry.polygon import orient
    from shapely.ops import linemerge, polygonize, unary_union

    tree = ET.parse(osm_file)
    root = tree.getroot()

    nodes = {}
    for node in root.findall("node"):
        node_id = node.attrib["id"]
        lat = float(node.attrib["lat"])
        lon = float(node.attrib["lon"])
        local_x, local_y = lonlat_to_local(lat, lon, xUtmOrigin, yUtmOrigin)
        nodes[node_id] = (local_x, local_y, 0.0)

    ways = {}
    for way in root.findall("way"):
        way_id = way.attrib["id"]
        nd_refs = [nd.attrib["ref"] for nd in way.findall("nd")]
        tags = {tag.attrib["k"]: tag.attrib["v"] for tag in way.findall("tag")}
        ways[way_id] = {"nd_refs": nd_refs, "tags": tags}

    relations = []
    lanelet_ways = set()
    physical_boundary_types = {"wall", "curbstone", "fence", "road_border"}
    building_boundary_way_ids = set()
    for rel in root.findall("relation"):
        rel_id = rel.attrib["id"]
        members = []
        for m in rel.findall("member"):
            members.append({"type": m.attrib["type"], "ref": m.attrib["ref"], "role": m.attrib["role"]})
        tags = {tag.attrib["k"]: tag.attrib["v"] for tag in rel.findall("tag")}
        relations.append({"id": rel_id, "members": members, "tags": tags})
        if tags.get("type") == "lanelet":
            for m in members:
                if m["type"] == "way" and m["role"] in ["left", "right"]:
                    lanelet_ways.add(m["ref"])
        elif tags.get("type") == "multipolygon" and tags.get("subtype") == "building":
            for m in members:
                way = ways.get(m["ref"])
                if (
                    m["type"] == "way"
                    and m["role"] == "outer"
                    and way is not None
                    and way["tags"].get("type") in physical_boundary_types
                ):
                    building_boundary_way_ids.add(m["ref"])

    def build_feature_from_way(way_id, wdata):
        osm_type = wdata["tags"].get("type", "line_thin")
        subtype = wdata["tags"].get("subtype", "solid")
        md_type = map_osm_to_md_type(osm_type, subtype)
        if not md_type:
            return None

        coords = [nodes[ref] for ref in wdata["nd_refs"] if ref in nodes]
        if not coords:
            return None

        coords_array = np.array(coords, dtype=np.float32)
        if md_type == MetaDriveType.CROSSWALK:
            if len(coords_array) == 2:
                p1, p2 = coords_array[0], coords_array[1]
                direction = p2[:2] - p1[:2]
                length = np.linalg.norm(direction)
                if length > 0:
                    direction = direction / length
                    perp = np.array([-direction[1], direction[0]])
                    half_width = 1.5
                    coords_array = np.array(
                        [
                            p1[:2] + perp * half_width,
                            p2[:2] + perp * half_width,
                            p2[:2] - perp * half_width,
                            p1[:2] - perp * half_width,
                            p1[:2] + perp * half_width,
                        ],
                        dtype=np.float32,
                    )
            else:
                coords_array = coords_array[:, :2]
                if len(coords_array) > 2 and not np.array_equal(coords_array[0], coords_array[-1]):
                    coords_array = np.vstack([coords_array, coords_array[0:1]])
            return {"type": md_type, "polygon": coords_array}

        return {"type": md_type, "polyline": coords_array}

    map_features = {}
    for way_id in lanelet_ways:
        if way_id not in ways:
            continue
        feature = build_feature_from_way(way_id, ways[way_id])
        if feature is not None:
            if way_id in building_boundary_way_ids:
                feature["type"] = MetaDriveType.LINE_SOLID_SINGLE_WHITE
            map_features[way_id] = feature

    # Keep fragmented building walls available to lane topology and model map
    # inputs, but represent them as ordinary road lines rather than road edges.
    for way_id in sorted(building_boundary_way_ids):
        if way_id in map_features:
            continue
        feature = build_feature_from_way(way_id, ways[way_id])
        if feature is not None:
            feature["type"] = MetaDriveType.LINE_SOLID_SINGLE_WHITE
            map_features[way_id] = feature

    # Preserve physical outer boundaries, except fragmented building walls.
    # Building boundaries are reconstructed as complete, consistently oriented
    # rings below so their valid side is unambiguous to WOSAC.
    boundary_outer_way_ids = set()
    for rel in relations:
        if rel["tags"].get("type") != "multipolygon":
            continue
        for member in rel["members"]:
            if member["type"] != "way" or member.get("role") != "outer":
                continue
            way_id = member["ref"]
            if way_id not in ways or way_id in building_boundary_way_ids:
                continue
            if ways[way_id]["tags"].get("type") in physical_boundary_types:
                boundary_outer_way_ids.add(way_id)

    for way_id in sorted(boundary_outer_way_ids):
        if way_id in map_features:
            continue
        feature = build_feature_from_way(way_id, ways[way_id])
        if feature is not None:
            map_features[way_id] = feature

    relation_way_ids = {
        member["ref"]
        for rel in relations
        for member in rel["members"]
        if member["type"] == "way"
    }
    for way_id, way in ways.items():
        if way_id in relation_way_ids or way_id in map_features:
            continue
        if way["tags"].get("type") in physical_boundary_types:
            feature = build_feature_from_way(way_id, way)
            if feature is not None:
                map_features[way_id] = feature

    def polygon_components(geometry):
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

    def serialize_region_geometry(geometries, margin_m=0.0):
        if not geometries:
            return []
        merged = unary_union(geometries)
        if margin_m:
            merged = merged.buffer(float(margin_m))
        records = []
        for polygon in polygon_components(merged):
            preserved_interiors = [
                interior
                for interior in polygon.interiors
                if Polygon(interior).area >= HETROD_LENIENT_MIN_HOLE_AREA_M2
            ]
            polygon = Polygon(
                polygon.exterior.coords,
                holes=[interior.coords for interior in preserved_interiors],
            )
            polygon = orient(polygon, sign=1.0)
            records.append(
                {
                    "exterior": np.asarray(
                        polygon.exterior.coords, dtype=np.float32
                    ),
                    "holes": [
                        np.asarray(interior.coords, dtype=np.float32)
                        for interior in polygon.interiors
                    ],
                }
            )
        records.sort(
            key=lambda record: (
                -Polygon(record["exterior"]).area,
                float(record["exterior"][:, 0].min()),
                float(record["exterior"][:, 1].min()),
            )
        )
        return records

    region_only_geometries = {
        key: [] for key in HETROD_VALID_REGION_KEYS
    }

    def pedestrian_region_layer(subtype):
        if subtype in PEDESTRIAN_CROSSWALK_REGION_SUBTYPES:
            return "pedestrian_crosswalk"
        if subtype in (
            PEDESTRIAN_CORE_REGION_SUBTYPES
            | SHARED_LENIENT_REGION_SUBTYPES
        ):
            return "pedestrian_core"
        if subtype in VEHICLE_REGION_SUBTYPES:
            return "pedestrian_road"
        return None

    for rel in relations:
        if rel["tags"].get("type") != "multipolygon":
            continue
        multipolygon_subtype, valid_for, _ = valid_agent_types_for_osm_tags(
            rel["tags"]
        )
        is_building = multipolygon_subtype == "building"
        if not is_building and not valid_for:
            continue

        outer_lines = []
        inner_lines = []
        for member in rel["members"]:
            if member["type"] != "way" or member.get("role") not in {"outer", "inner"}:
                continue
            way = ways.get(member["ref"])
            if way is None:
                continue
            coords = [nodes[node_id][:2] for node_id in way["nd_refs"] if node_id in nodes]
            if len(coords) >= 2:
                target = outer_lines if member.get("role") == "outer" else inner_lines
                target.append(LineString(coords))
        if not outer_lines:
            continue

        relation_polygons = list(polygonize(unary_union(outer_lines)))
        relation_polygons.sort(
            key=lambda polygon: (-polygon.area, polygon.bounds[0], polygon.bounds[1])
        )
        if not is_building:
            relation_geometry = unary_union(relation_polygons)
            if inner_lines:
                inner_polygons = list(polygonize(unary_union(inner_lines)))
                if inner_polygons:
                    relation_geometry = relation_geometry.difference(
                        unary_union(inner_polygons)
                    )
            for agent_type in valid_for:
                region_only_geometries[agent_type].extend(
                    polygon_components(relation_geometry)
                )
            pedestrian_layer = pedestrian_region_layer(multipolygon_subtype)
            if pedestrian_layer is not None:
                region_only_geometries[pedestrian_layer].extend(
                    polygon_components(relation_geometry)
                )
            continue
        for polygon_index, polygon in enumerate(relation_polygons):
            # The valid traffic region is outside a building. Clockwise exterior
            # rings put that exterior on the left side of the directed edge.
            polygon = orient(polygon, sign=-1.0)
            exterior = np.asarray(polygon.exterior.coords, dtype=np.float32)
            if len(exterior) >= 3:
                map_features[
                    f"hetrod_building_boundary_{rel['id']}_{polygon_index}"
                ] = {
                    "type": MetaDriveType.BOUNDARY_LINE,
                    "polyline": exterior,
                }
            for hole_index, interior in enumerate(polygon.interiors):
                hole = np.asarray(interior.coords, dtype=np.float32)
                if len(hole) >= 3:
                    map_features[
                        f"hetrod_building_hole_{rel['id']}_{polygon_index}_{hole_index}"
                    ] = {
                        "type": MetaDriveType.BOUNDARY_LINE,
                        "polyline": hole,
                    }

    lane_boundary_refs = {}
    for rel in relations:
        if rel["tags"].get("type") != "lanelet":
            continue

        left_ids = [m["ref"] for m in rel["members"] if m["type"] == "way" and m["role"] == "left"]
        right_ids = [m["ref"] for m in rel["members"] if m["type"] == "way" and m["role"] == "right"]
        if not left_ids or not right_ids:
            continue

        left_lines = []
        right_lines = []
        for w in left_ids:
            if w in ways:
                coords = [nodes[n] for n in ways[w]["nd_refs"] if n in nodes]
                if len(coords) >= 2:
                    left_lines.append(LineString(coords))
        for w in right_ids:
            if w in ways:
                coords = [nodes[n] for n in ways[w]["nd_refs"] if n in nodes]
                if len(coords) >= 2:
                    right_lines.append(LineString(coords))
        if not left_lines or not right_lines:
            continue

        left_merged = linemerge(MultiLineString(left_lines))
        right_merged = linemerge(MultiLineString(right_lines))

        def extract_coords(geom):
            if geom.geom_type == "LineString":
                return list(geom.coords)
            parts = list(geom)
            longest = max(parts, key=lambda g: g.length)
            return list(longest.coords)

        left_coords = extract_coords(left_merged)
        right_coords = extract_coords(right_merged)

        if not are_boundaries_aligned(left_coords, right_coords):
            right_coords.reverse()

        num_pts = max(len(left_coords), len(right_coords))
        l_res = resample_coords(left_coords, num_pts)
        r_res = resample_coords(right_coords, num_pts)

        center = (l_res + r_res) / 2

        def is_left_on_left(centerline, left, step=5):
            signs = []
            for i in range(0, len(centerline) - 1, step):
                v = centerline[i + 1] - centerline[i]
                l_off = left[i] - centerline[i]
                signs.append(np.sign(v[0] * l_off[1] - v[1] * l_off[0]))
            return np.mean(signs) > 0

        if not is_left_on_left(center, l_res):
            center = center[::-1]
            l_res = l_res[::-1]
            r_res = r_res[::-1]

        shell = np.vstack([l_res, r_res[::-1], l_res[0:1]])
        lane_poly = Polygon(shell)
        if not lane_poly.is_valid:
            lane_poly = lane_poly.buffer(0)

        speed_limit_kmh = parse_speed_limit_kmh(rel["tags"])
        lanelet_subtype, valid_for, subtype_inference = (
            valid_agent_types_for_osm_tags(rel["tags"])
        )
        lane_id = f"{rel['id']}"
        map_features[lane_id] = {
            "type": MetaDriveType.LANE_SURFACE_STREET,
            "polyline": center.astype(np.float32),
            # Keep standard ScenarioNet lane semantics for existing consumers,
            # while retaining the complete lanelet surface for HetroD's
            # type-specific valid-region evaluator.
            "polygon": np.asarray(lane_poly.exterior.coords, dtype=np.float32),
            "hetrod_lanelet_subtype": lanelet_subtype,
            "hetrod_valid_for": list(valid_for),
            "hetrod_subtype_inference": subtype_inference,
            "hetrod_valid_region_schema_version": HETROD_VALID_REGION_SCHEMA_VERSION,
            "entry_lanes": [],
            "exit_lanes": [],
            "left_neighbor": [],
            "right_neighbor": [],
            "speed_limit_kmh": float(speed_limit_kmh),
            "interpolating": True,
            "width": np.zeros((len(center), 2), dtype=np.float32),
            "_left_boundary_coords": l_res.astype(np.float32),
            "_right_boundary_coords": r_res.astype(np.float32),
            "_left_boundary_ids": [str(w) for w in left_ids],
            "_right_boundary_ids": [str(w) for w in right_ids],
        }
        lane_boundary_refs[lane_id] = {"left": left_ids, "right": right_ids}

    boundary_to_lanes = defaultdict(list)
    for lane_id, bounds in lane_boundary_refs.items():
        for way_id in bounds["left"]:
            boundary_to_lanes[way_id].append((lane_id, "left"))
        for way_id in bounds["right"]:
            boundary_to_lanes[way_id].append((lane_id, "right"))

    lane_direction_cache = {}
    for lane_id, feat in map_features.items():
        if feat.get("type") == MetaDriveType.LANE_SURFACE_STREET and "polyline" in feat:
            lane_direction_cache[lane_id] = compute_lane_direction(feat["polyline"])
        else:
            lane_direction_cache[lane_id] = None

    left_neighbor_sets = defaultdict(set)
    right_neighbor_sets = defaultdict(set)
    for lane_id, bounds in lane_boundary_refs.items():
        for way_id in bounds["left"]:
            for other_lane, side in boundary_to_lanes.get(way_id, []):
                if other_lane == lane_id or side != "right":
                    continue
                left_neighbor_sets[lane_id].add(other_lane)
                right_neighbor_sets[other_lane].add(lane_id)
        for way_id in bounds["right"]:
            for other_lane, side in boundary_to_lanes.get(way_id, []):
                if other_lane == lane_id or side != "left":
                    continue
                right_neighbor_sets[lane_id].add(other_lane)
                left_neighbor_sets[other_lane].add(lane_id)

    for lane_id, feat in map_features.items():
        if feat.get("type") != MetaDriveType.LANE_SURFACE_STREET:
            continue
        feat["_left_neighbor_ids"] = sorted(left_neighbor_sets.get(lane_id, []), key=lambda x: str(x))
        feat["_right_neighbor_ids"] = sorted(right_neighbor_sets.get(lane_id, []), key=lambda x: str(x))

    lane_endpoints = {}
    angle_cos_threshold = math.cos(math.radians(45.0))
    for mf_id, feat in map_features.items():
        if feat["type"] == MetaDriveType.LANE_SURFACE_STREET and "polyline" in feat:
            pl = feat["polyline"]
            if len(pl) >= 2:
                start_vec = pl[1, :2] - pl[0, :2]
                end_vec = pl[-1, :2] - pl[-2, :2]
                start_norm = np.linalg.norm(start_vec)
                end_norm = np.linalg.norm(end_vec)
                lane_endpoints[mf_id] = {
                    "start": pl[0],
                    "end": pl[-1],
                    "start_dir": start_vec / start_norm if start_norm > 1e-6 else None,
                    "end_dir": end_vec / end_norm if end_norm > 1e-6 else None,
                }

    dist_thr = 2.0
    for lane_id, se in lane_endpoints.items():
        start_pt = se["start"]
        end_pt = se["end"]
        entry_lanes = []
        exit_lanes = []
        for other_id, ose in lane_endpoints.items():
            if other_id == lane_id:
                continue
            if np.linalg.norm(start_pt - ose["end"]) < dist_thr:
                aligned = True
                if se.get("start_dir") is not None and ose.get("end_dir") is not None:
                    aligned = np.dot(se["start_dir"], ose["end_dir"]) > angle_cos_threshold
                if aligned and other_id not in entry_lanes:
                    entry_lanes.append(other_id)
            if np.linalg.norm(end_pt - ose["start"]) < dist_thr:
                aligned = True
                if se.get("end_dir") is not None and ose.get("start_dir") is not None:
                    aligned = np.dot(se["end_dir"], ose["start_dir"]) > angle_cos_threshold
                if aligned and other_id not in exit_lanes:
                    exit_lanes.append(other_id)
        map_features[lane_id]["entry_lanes"] = entry_lanes
        map_features[lane_id]["exit_lanes"] = exit_lanes

    valid_regions = {
        **region_definition(),
        **{key: [] for key in HETROD_VALID_REGION_KEYS},
    }
    region_geometries = {
        agent_type: list(geometries)
        for agent_type, geometries in region_only_geometries.items()
    }
    for feature in map_features.values():
        polygon = feature.get("polygon")
        if not isinstance(polygon, np.ndarray) or len(polygon) < 3:
            continue
        valid_for = list(feature.get("hetrod_valid_for", []))
        if feature.get("type") == MetaDriveType.CROSSWALK:
            valid_for.append("pedestrian")
        for agent_type in set(valid_for):
            if agent_type in region_geometries:
                geometry = Polygon(np.asarray(polygon)[:, :2])
                if not geometry.is_valid:
                    geometry = geometry.buffer(0)
                region_geometries[agent_type].extend(
                    polygon_components(geometry)
                )
        subtype = feature.get("hetrod_lanelet_subtype")
        pedestrian_layer = (
            "pedestrian_crosswalk"
            if feature.get("type") == MetaDriveType.CROSSWALK
            else pedestrian_region_layer(subtype)
        )
        if pedestrian_layer is not None:
            region_geometries[pedestrian_layer].extend(
                polygon_components(geometry)
            )

    for region_key, geometries in region_geometries.items():
        if region_key == "pedestrian":
            continue
        valid_regions[region_key] = serialize_region_geometry(
            geometries,
            margin_m=HETROD_VALID_REGION_MARGIN_M.get(region_key, 0.0),
        )
    pedestrian_compatibility_geometries = (
        region_geometries["pedestrian_core"]
        + region_geometries["pedestrian_crosswalk"]
    )
    valid_regions["pedestrian"] = serialize_region_geometry(
        [
            geometry.buffer(
                HETROD_VALID_REGION_MARGIN_M[
                    "pedestrian_crosswalk"
                    if index >= len(region_geometries["pedestrian_core"])
                    else "pedestrian_core"
                ]
            )
            for index, geometry in enumerate(pedestrian_compatibility_geometries)
        ]
    )

    return map_features, (0, 0), valid_regions


def get_osm_map_for_location(loc_id, osm_file, xUtmOrigin, yUtmOrigin):
    if loc_id not in osm_cache:
        osm_cache[loc_id] = parse_osm_map(osm_file, xUtmOrigin, yUtmOrigin)
    return osm_cache[loc_id]


def build_waymo_boundary_descriptors(boundary_ids, map_features, lane_end_index):
    descriptors = []
    for boundary_id in boundary_ids:
        boundary_feature = map_features.get(boundary_id, {})
        descriptors.append(
            {
                "lane_start_index": "0",
                "lane_end_index": str(lane_end_index),
                "boundary_type": str(boundary_feature.get("type", "UNKNOWN")),
                "boundary_feature_id": str(boundary_id),
            }
        )
    return descriptors


def build_waymo_neighbor_descriptors(neighbor_ids, lane_id, lane_feat, map_features, lane_boundary_refs, side):
    lane_end_index = len(lane_feat["polyline"]) - 1
    descriptors = []
    for neighbor_id in sorted(neighbor_ids, key=lambda x: str(x)):
        neighbor_feat = map_features.get(neighbor_id)
        if neighbor_feat is None or "polyline" not in neighbor_feat:
            continue

        neighbor_end_index = len(neighbor_feat["polyline"]) - 1
        lane_bounds = lane_boundary_refs.get(lane_id, {"left": [], "right": []})
        neighbor_bounds = lane_boundary_refs.get(neighbor_id, {"left": [], "right": []})
        if side == "left":
            shared_boundaries = sorted(set(lane_bounds["left"]).intersection(neighbor_bounds["right"]), key=lambda x: str(x))
        else:
            shared_boundaries = sorted(set(lane_bounds["right"]).intersection(neighbor_bounds["left"]), key=lambda x: str(x))

        if shared_boundaries:
            boundaries = build_waymo_boundary_descriptors(shared_boundaries, map_features, lane_end_index)
        else:
            boundaries = [
                {
                    "lane_start_index": "0",
                    "lane_end_index": str(lane_end_index),
                    "boundary_type": "UNKNOWN",
                    "boundary_feature_id": "0",
                }
            ]

        descriptors.append(
            {
                "feature_id": str(neighbor_id),
                "self_start_index": "0",
                "self_end_index": str(lane_end_index),
                "neighbor_start_index": "0",
                "neighbor_end_index": str(neighbor_end_index),
                "boundaries": boundaries,
            }
        )
    return descriptors


def create_scenario_from_csv(
    scenario_data,
    map_features,
    map_center,
    valid_regions,
    scenario_id,
    dataset_version,
    xUtmOrigin,
    yUtmOrigin,
    frame_rate,
    sampled_frames,
    source_file=None,
):
    scenario = SD()
    scenario[SD.ID] = scenario_id
    scenario[SD.VERSION] = dataset_version
    scenario[SD.METADATA] = {}
    scenario[SD.METADATA][SD.COORDINATE] = "metadrive"
    scenario[SD.METADATA]["dataset"] = "HetroD"
    scenario[SD.METADATA]["scenario_id"] = scenario_id
    scenario[SD.METADATA]["metadrive_processed"] = False
    scenario[SD.METADATA]["id"] = scenario_id
    scenario[SD.METADATA]["hetrod_valid_regions"] = copy.deepcopy(valid_regions)

    scenario_map = copy.deepcopy(map_features)
    frames = list(sampled_frames)
    num_frames = len(frames)
    scenario[SD.LENGTH] = num_frames

    ts = np.arange(num_frames, dtype=np.float32) * np.float32(WAYMO_DT)
    scenario[SD.METADATA][SD.TIMESTEP] = ts
    scenario[SD.METADATA]["ts"] = ts
    frame_to_idx = {f: i for i, f in enumerate(frames)}

    lane_boundary_refs = {}
    left_neighbor_sets = defaultdict(set)
    right_neighbor_sets = defaultdict(set)
    for feat_id, feat in scenario_map.items():
        if feat.get("type") != MetaDriveType.LANE_SURFACE_STREET or "polyline" not in feat:
            continue
        lane_boundary_refs[feat_id] = {
            "left": list(feat.pop("_left_boundary_ids", [])),
            "right": list(feat.pop("_right_boundary_ids", [])),
        }
        left_neighbor_sets[feat_id].update(feat.pop("_left_neighbor_ids", []))
        right_neighbor_sets[feat_id].update(feat.pop("_right_neighbor_ids", []))

        polyline = feat["polyline"]
        if polyline.shape[-1] == 2:
            pad = np.zeros((polyline.shape[0], 1), dtype=np.float32)
            polyline = np.concatenate([polyline.astype(np.float32), pad], axis=1)
            feat["polyline"] = polyline

        lane_end_index = len(polyline) - 1
        feat["left_boundaries"] = build_waymo_boundary_descriptors(
            lane_boundary_refs[feat_id]["left"], scenario_map, lane_end_index
        )
        feat["right_boundaries"] = build_waymo_boundary_descriptors(
            lane_boundary_refs[feat_id]["right"], scenario_map, lane_end_index
        )
        feat["left_neighbor"] = build_waymo_neighbor_descriptors(
            left_neighbor_sets[feat_id], feat_id, feat, scenario_map, lane_boundary_refs, "left"
        )
        feat["right_neighbor"] = build_waymo_neighbor_descriptors(
            right_neighbor_sets[feat_id], feat_id, feat, scenario_map, lane_boundary_refs, "right"
        )

        left_width = np.zeros(len(polyline), dtype=np.float32)
        right_width = np.zeros(len(polyline), dtype=np.float32)
        left_boundary = feat.pop("_left_boundary_coords", None)
        right_boundary = feat.pop("_right_boundary_coords", None)
        center_xy = polyline[:, :2]
        if isinstance(left_boundary, np.ndarray) and left_boundary.shape[0] == len(polyline):
            left_width = np.linalg.norm(center_xy - left_boundary[:, :2], axis=1).astype(np.float32)
        if isinstance(right_boundary, np.ndarray) and right_boundary.shape[0] == len(polyline):
            right_width = np.linalg.norm(right_boundary[:, :2] - center_xy, axis=1).astype(np.float32)
        feat["width"] = np.stack([left_width, right_width], axis=1).astype(np.float32)
        feat["speed_limit_kmh"] = float(feat.get("speed_limit_kmh", 0.0))
        feat["speed_limit_mph"] = float(feat["speed_limit_kmh"] / 1.60934)

    scenario[SD.MAP_FEATURES] = scenario_map

    agent_dict = defaultdict(list)
    agent_types = {}
    for r in scenario_data:
        agent_id = r["agent_id"]
        agent_dict[agent_id].append(r)
        agent_types[agent_id] = r["agent_type"].lower()

    scenario[SD.TRACKS] = {}
    object_summary = {}
    for agent_id, recs in agent_dict.items():
        recs = sorted(recs, key=lambda x: int(x["frame_number"]))
        positions = np.zeros((num_frames, 3), dtype=np.float32)
        headings = np.zeros(num_frames, dtype=np.float32)
        velocities = np.zeros((num_frames, 2), dtype=np.float32)
        lengths = np.zeros(num_frames, dtype=np.float32)
        widths = np.zeros(num_frames, dtype=np.float32)
        heights = np.zeros(num_frames, dtype=np.float32)
        valid = np.zeros(num_frames, dtype=bool)

        for rec in recs:
            idx = frame_to_idx[int(rec["frame_number"])]
            positions[idx, 0] = float(rec["x_position_m"])
            positions[idx, 1] = float(rec["y_position_m"])
            headings[idx] = float(rec["psi_rad_rad"])
            velocities[idx, 0] = float(rec["vx_m_s"])
            velocities[idx, 1] = float(rec["vy_m_s"])
            lengths[idx] = float(rec["avg_height_m"])
            widths[idx] = float(rec["avg_width_m"])
            heights[idx] = 1.5
            valid[idx] = True

        raw_type = agent_types[agent_id]
        agent_type = AGENT_TYPE_MAPPING.get(raw_type, MetaDriveType.OTHER)

        valid_pos = positions[valid > 0]
        if len(valid_pos) >= 2:
            deltas = np.diff(valid_pos[:, :2], axis=0)
            dist = float(np.sum(np.linalg.norm(deltas, axis=1)))
        else:
            dist = 0.0

        valid_idx = np.where(valid > 0)[0]
        valid_headings = headings[valid_idx]
        if len(valid_headings) >= 2:
            total_heading_change = float(np.sum(np.abs(np.diff(valid_headings))))
        else:
            total_heading_change = 0.0

        challenge_score = dist + total_heading_change
        valid_length = int(np.sum(valid))
        cval_len = compute_continuous_valid_length(valid)
        object_summary[agent_id] = {
            "type": str(agent_type),
            "valid_length": valid_length,
            "continuous_valid_length": cval_len,
            "track_length": num_frames,
            "moving_distance": dist,
            "object_id": agent_id,
        }

        scenario[SD.TRACKS][agent_id] = {
            SD.TYPE: agent_type,
            SD.STATE: {
                "position": positions,
                "heading": headings,
                "velocity": velocities,
                "length": lengths,
                "width": widths,
                "height": heights,
                "valid": valid,
            },
            SD.METADATA: {
                "track_length": num_frames,
                "type": str(agent_type),
                "object_id": agent_id,
                "dataset": "HetroD",
                "original_id": agent_id,
            },
        }

    scenario[SD.METADATA]["object_summary"] = object_summary

    num_summary = {
        "num_objects": len(scenario[SD.TRACKS]),
        "object_types": set(),
        "num_objects_each_type": defaultdict(int),
        "num_moving_objects": 0,
        "num_moving_objects_each_type": defaultdict(int),
        "num_traffic_lights": 0,
        "num_traffic_light_types": set(),
        "num_traffic_light_each_step": {},
        "num_map_features": len(scenario_map),
        "map_height_diff": 0.0,
    }
    for aid in scenario[SD.TRACKS]:
        a_type = scenario[SD.TRACKS][aid][SD.TYPE]
        num_summary["object_types"].add(a_type)
        num_summary["num_objects_each_type"][a_type] += 1
        if object_summary[aid]["moving_distance"] > 0:
            num_summary["num_moving_objects"] += 1
            num_summary["num_moving_objects_each_type"][a_type] += 1
    scenario[SD.METADATA]["number_summary"] = num_summary

    eligible_sdc_ids = [
        aid for aid, track in scenario[SD.TRACKS].items() if track[SD.STATE]["valid"][WAYMO_CURRENT_TIME_INDEX]
    ]
    candidate_ids = eligible_sdc_ids if eligible_sdc_ids else list(object_summary.keys())
    fallback_id = max(candidate_ids, key=lambda aid: object_summary[aid]["continuous_valid_length"])
    scenario[SD.METADATA]["current_time_index"] = WAYMO_CURRENT_TIME_INDEX
    scenario[SD.METADATA]["sdc_track_index"] = list(scenario[SD.TRACKS].keys()).index(fallback_id)
    scenario[SD.METADATA]["objects_of_interest"] = []
    scenario[SD.METADATA]["source_file"] = source_file or "hetroD_tracks.csv"
    scenario[SD.METADATA]["track_length"] = num_frames
    scenario[SD.METADATA]["hetrod_valid_region_definition"] = region_definition()

    scenario_variants = []
    for agent_id in [fallback_id]:
        sc_copy = copy.deepcopy(scenario)
        sc_copy[SD.METADATA][SD.SDC_ID] = agent_id
        sc_copy[SD.METADATA]["sdc_track_index"] = list(sc_copy[SD.TRACKS].keys()).index(agent_id)
        sc_copy[SD.METADATA]["tracks_to_predict"] = {
            agent_id: {
                "track_id": agent_id,
                "object_type": sc_copy[SD.TRACKS][agent_id][SD.TYPE],
                "difficulty": 0,
                "track_index": list(sc_copy[SD.TRACKS].keys()).index(agent_id),
            }
        }
        sc_copy[SD.DYNAMIC_MAP_STATES] = {}
        scenario_variants.append(sc_copy)

    for sc in scenario_variants:
        sdc_id = sc[SD.METADATA][SD.SDC_ID]
        sdc_track = sc[SD.TRACKS][sdc_id][SD.STATE]
        first_i = int(np.where(sdc_track["valid"] > 0)[0][0])
        origin_xy = sdc_track["position"][first_i, :2]

        for region_key in HETROD_VALID_REGION_KEYS:
            records = sc[SD.METADATA]["hetrod_valid_regions"].get(region_key, [])
            for record in records:
                record["exterior"] = np.asarray(
                    record["exterior"], dtype=np.float32
                ).copy()
                record["exterior"][:, :2] -= origin_xy
                for index, hole in enumerate(record.get("holes", [])):
                    hole = np.asarray(hole, dtype=np.float32).copy()
                    hole[:, :2] -= origin_xy
                    record["holes"][index] = hole

        for feat in sc[SD.MAP_FEATURES].values():
            for k in ("polyline", "polygon"):
                if k in feat and isinstance(feat[k], np.ndarray):
                    feat[k] = feat[k].copy()
                    if k == "polygon" and feat["type"] == MetaDriveType.CROSSWALK:
                        if feat[k].shape[-1] == 2:
                            feat[k] -= origin_xy
                    elif feat[k].shape[-1] >= 2:
                        feat[k][:, :2] -= origin_xy
            for k in ("left_boundaries", "right_boundaries"):
                if k in feat and isinstance(feat[k], list):
                    for i, boundary in enumerate(feat[k]):
                        if isinstance(boundary, np.ndarray) and boundary.shape[-1] >= 2:
                            feat[k][i] = boundary.copy()
                            feat[k][i][:, :2] -= origin_xy

        for tr in sc[SD.TRACKS].values():
            pts = tr[SD.STATE]["position"].copy()
            pts[:, :2] -= origin_xy
            tr[SD.STATE]["position"] = pts

        psi0 = sdc_track["heading"][first_i]
        c, s = math.cos(-psi0), math.sin(-psi0)
        R = np.array([[c, -s], [s, c]], dtype=float)

        for region_key in HETROD_VALID_REGION_KEYS:
            records = sc[SD.METADATA]["hetrod_valid_regions"].get(region_key, [])
            for record in records:
                exterior = np.asarray(record["exterior"], dtype=np.float32).copy()
                exterior[:, :2] = (R @ exterior[:, :2].T).T
                record["exterior"] = exterior
                for index, hole in enumerate(record.get("holes", [])):
                    hole = np.asarray(hole, dtype=np.float32).copy()
                    hole[:, :2] = (R @ hole[:, :2].T).T
                    record["holes"][index] = hole

        for feat in sc[SD.MAP_FEATURES].values():
            for k in ("polyline", "polygon"):
                if k in feat and isinstance(feat[k], np.ndarray):
                    pts = feat[k].copy()
                    if k == "polygon" and feat["type"] == MetaDriveType.CROSSWALK:
                        if pts.shape[-1] == 2:
                            feat[k] = (R @ pts.T).T
                    elif pts.shape[-1] >= 2:
                        pts[:, :2] = (R @ pts[:, :2].T).T
                        feat[k] = pts
            for k in ("left_boundaries", "right_boundaries"):
                if k in feat and isinstance(feat[k], list):
                    for i, boundary in enumerate(feat[k]):
                        if isinstance(boundary, np.ndarray) and boundary.shape[-1] >= 2:
                            pts = boundary.copy()
                            pts[:, :2] = (R @ pts[:, :2].T).T
                            feat[k][i] = pts

        for tr in sc[SD.TRACKS].values():
            P = tr[SD.STATE]["position"].copy()
            V = tr[SD.STATE]["velocity"].copy()
            P[:, :2] = (R @ P[:, :2].T).T
            V = (R @ V.T).T
            tr[SD.STATE]["position"] = P
            tr[SD.STATE]["velocity"] = V.astype(np.float32)
            tr[SD.STATE]["heading"] = tr[SD.STATE]["heading"] - psi0

    return scenario_variants


def save_summary_and_mapping(summary_path, mapping_path, summary, mapping):
    with open(summary_path, "wb") as f:
        pickle.dump(summary, f)
    with open(mapping_path, "wb") as f:
        pickle.dump(mapping, f)


def prepare_output_dir(output_dir):
    if os.path.exists(output_dir):
        ans = input(f"Output dir {output_dir} exists. Overwrite? (y/n): ")
        if ans.lower() != "y":
            print("Aborting.")
            return False
        shutil.rmtree(output_dir)

    os.makedirs(output_dir)
    return True


def write_scenario_file(output_dir, pkl_name, scenario_dict):
    with open(os.path.join(output_dir, pkl_name), "wb") as pf:
        pickle.dump(scenario_dict, pf)


def resolve_data_dir(root_dir, quality_level):
    data_root = os.path.join(root_dir, "data")
    if not os.path.isdir(data_root):
        return None

    quality_subdirs = {
        "automated": "01_automated_processing",
        "final": "02_final",
    }
    candidate = os.path.join(data_root, quality_subdirs[quality_level])
    if os.path.isdir(candidate):
        return candidate

    # Backward compatibility with the old release where CSVs lived in data/.
    if any(name.endswith("_tracks.csv") for name in os.listdir(data_root)):
        return data_root
    return None


def resolve_maps_dir(root_dir):
    candidates = [
        os.path.join(root_dir, "maps", "lanelet2"),
        os.path.join(root_dir, "maps", "lanelets"),
    ]
    return next((path for path in candidates if os.path.isdir(path)), None)


def find_osm_file_for_location(maps_dir, loc_id):
    candidates = [
        # HetroD v1.0+: maps/lanelet2/<location_id>/<location_id>.osm
        os.path.join(maps_dir, str(loc_id), f"{loc_id}.osm"),
        # Old release: maps/lanelets/<location_id>_lanelets/location<id>.osm
        os.path.join(maps_dir, f"{loc_id:02d}_lanelets", f"location{loc_id}.osm"),
    ]
    existing = next((path for path in candidates if os.path.isfile(path)), None)
    if existing is not None:
        return existing

    possible_folders = sorted(
        folder
        for folder in os.listdir(maps_dir)
        if folder.startswith(f"{loc_id:02d}_")
    )
    for folder in possible_folders:
        candidate = os.path.join(maps_dir, folder, f"location{loc_id}.osm")
        if os.path.isfile(candidate):
            return candidate
    return None


def convert_prefix_to_scenarios(prefix, data_dir, maps_dir, dataset_name, dataset_version, segment_size):
    frame_rate, dt, xUtm, yUtm, loc_id, tracks_meta, agents = read_hetrod_data(prefix, data_dir)
    rows = process_agents_direct(tracks_meta, agents)

    expected_raw_window = compute_waymo_frame_offsets(frame_rate)[-1] + 1
    warning = None
    if segment_size != expected_raw_window:
        warning = (
            f"[WARN] [{prefix}] segment_size={segment_size} is ignored for Waymo alignment; "
            f"using raw_window={expected_raw_window} from frame_rate={frame_rate}"
        )

    segments = split_rows_into_waymo_segments(rows, frame_rate)
    if not segments:
        return {
            "prefix": prefix,
            "loc_id": loc_id,
            "rows": len(rows),
            "warning": warning,
            "entries": [],
        }

    osm_file = find_osm_file_for_location(maps_dir, loc_id)
    if osm_file is None:
        raise FileNotFoundError(f"No OSM file found for locationId={loc_id}")

    map_features, map_center, valid_regions = get_osm_map_for_location(
        loc_id, osm_file, xUtm, yUtm
    )

    entries = []
    for i, seg in enumerate(segments, start=1):
        scenario_id = f"{prefix}_loc{loc_id}_seg{i}"
        scenario_variants = create_scenario_from_csv(
            seg["rows"],
            map_features,
            map_center,
            valid_regions,
            scenario_id,
            dataset_version,
            xUtm,
            yUtm,
            frame_rate,
            seg["frames"],
            f"{prefix}_tracks.csv",
        )
        for j, variant in enumerate(scenario_variants, start=1):
            variant[SD.ID] = f"{scenario_id}_ego_{j}"
            sc_id = variant[SD.ID]
            pkl_name = SD.get_export_file_name(dataset_name, dataset_version, sc_id)
            sc_dict = variant.to_dict()
            SD.sanity_check(sc_dict)
            entries.append((pkl_name, sc_dict, sc_dict[SD.METADATA]))

    return {
        "prefix": prefix,
        "loc_id": loc_id,
        "rows": len(rows),
        "warning": warning,
        "entries": entries,
    }


def write_scenarios_to_directory(scenarios, output_dir, dataset_name, dataset_version):
    if not prepare_output_dir(output_dir):
        return

    summary = {}
    mapping = {}
    for sc in scenarios:
        sc_id = sc[SD.ID]
        pkl_name = SD.get_export_file_name(dataset_name, dataset_version, sc_id)
        summary[pkl_name] = sc[SD.METADATA]
        mapping[pkl_name] = ""

        sc_dict = sc.to_dict()
        SD.sanity_check(sc_dict)
        with open(os.path.join(output_dir, pkl_name), "wb") as pf:
            pickle.dump(sc_dict, pf)

    save_summary_and_mapping(
        os.path.join(output_dir, "dataset_summary.pkl"),
        os.path.join(output_dir, "dataset_mapping.pkl"),
        summary,
        mapping,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Convert HetroD data + OSM maps => ScenarioNet format, with caching and in-memory segmentation."
    )
    parser.add_argument(
        "--root_dir",
        required=True,
        help="Path to a HetroD dataset root containing data/ and maps/.",
    )
    parser.add_argument(
        "--quality_level",
        choices=("automated", "final"),
        default="automated",
        help=(
            "HetroD v1.0 data quality level. 'automated' uses the complete "
            "01_automated_processing set; 'final' uses 02_final, which may contain "
            "only a subset of recordings. Ignored for old flat data/ releases."
        ),
    )
    parser.add_argument(
        "--segment_size",
        type=int,
        default=271,
        help="Raw frames per scenario window. Default 271 frames = 9.0s at 30Hz -> 91 steps at 10Hz.",
    )
    parser.add_argument(
        "--output_dir",
        default=None,
        help="Where to put final ScenarioNet PKLs. Default: <root_dir>/converted_scenarios",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, min(8, (os.cpu_count() or 1))),
        help="Number of parallel worker processes for prefix-level conversion. Default: min(8, cpu_count).",
    )

    args = parser.parse_args()
    root_dir = args.root_dir
    segment_size = args.segment_size
    output_dir = args.output_dir or os.path.join(root_dir, "converted_scenarios")
    workers = max(1, args.workers)

    data_dir = resolve_data_dir(root_dir, args.quality_level)
    maps_dir = resolve_maps_dir(root_dir)
    if data_dir is None:
        print(
            f"[ERROR] No HetroD CSV directory found for quality level "
            f"'{args.quality_level}' under {root_dir}"
        )
        return
    if maps_dir is None:
        print(f"[ERROR] No maps/lanelet2 or maps/lanelets folder found in {root_dir}")
        return

    prefixes = sorted(
        set(fname.replace("_tracks.csv", "") for fname in os.listdir(data_dir) if fname.endswith("_tracks.csv"))
    )
    if not prefixes:
        print(f"[ERROR] No *_tracks.csv recordings found in {data_dir}")
        return
    print(
        f"[INFO] Using data directory: {data_dir} ({len(prefixes)} recordings), "
        f"maps directory: {maps_dir}"
    )

    dataset_name = "HetroD"
    dataset_version = "1.0"
    if not prepare_output_dir(output_dir):
        return

    summary = {}
    mapping = {}
    written_count = 0
    completed_prefixes = 0
    summary_path = os.path.join(output_dir, "dataset_summary.pkl")
    mapping_path = os.path.join(output_dir, "dataset_mapping.pkl")

    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                convert_prefix_to_scenarios,
                prefix,
                data_dir,
                maps_dir,
                dataset_name,
                dataset_version,
                segment_size,
            ): prefix
            for prefix in prefixes
        }

        for future in as_completed(futures):
            prefix = futures[future]
            try:
                result = future.result()
            except Exception as e:
                print(f"[WARN] Skipping prefix {prefix} due to error: {e}")
                continue

            completed_prefixes += 1
            print(f"[{result['prefix']}] Found {result['rows']} rows, locationId={result['loc_id']}")
            if result["warning"]:
                print(result["warning"])

            for pkl_name, sc_dict, metadata in result["entries"]:
                write_scenario_file(output_dir, pkl_name, sc_dict)
                summary[pkl_name] = metadata
                mapping[pkl_name] = ""
                written_count += 1

            save_summary_and_mapping(summary_path, mapping_path, summary, mapping)
            print(
                f"[{result['prefix']}] Wrote {len(result['entries'])} scenarios "
                f"(completed prefixes: {completed_prefixes}/{len(prefixes)}, total pkls: {written_count})"
            )

    if written_count == 0:
        print("[INFO] No scenarios were produced.")
        return

    print(f"[DONE] Wrote {written_count} scenario PKLs into {output_dir}")


if __name__ == "__main__":
    main()

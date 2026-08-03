"""HetroD lanelet semantics used by conversion and region visualization."""

from __future__ import annotations

from collections.abc import Iterable


HETROD_VALID_REGION_SCHEMA_VERSION = "1.3"
HETROD_VALID_REGION_POLICY = "type-specific-v3-pedestrian-transition-aware"
HETROD_LENIENT_MIN_HOLE_AREA_M2 = 5.0
HETROD_VALID_REGION_MARGIN_M = {
    "vehicle": 0.75,
    "cyclist": 0.75,
    "pedestrian_core": 0.75,
    "pedestrian_crosswalk": 1.5,
    "pedestrian_road": 0.0,
}
HETROD_PEDESTRIAN_CORRIDOR_MARGIN_M = 1.5
HETROD_PEDESTRIAN_TRANSITION_TIME_SLACK_S = 1.0

VEHICLE_REGION_SUBTYPES = frozenset(
    {
        "road",
        "intersection",
        "parking",
        "emergency_lane",
    }
)
CYCLIST_ONLY_REGION_SUBTYPES = frozenset(
    {
        "cycleway",
        "bicycle_lane",
        "bike_lane",
    }
)
PEDESTRIAN_CORE_REGION_SUBTYPES = frozenset(
    {
        "walkway",
        "footway",
        "pedestrian",
    }
)
PEDESTRIAN_CROSSWALK_REGION_SUBTYPES = frozenset({"crosswalk"})
SHARED_LENIENT_REGION_SUBTYPES = frozenset({"freespace"})

AGENT_REGION_TYPES = ("vehicle", "cyclist", "pedestrian")
HETROD_VALID_REGION_KEYS = (
    "vehicle",
    "cyclist",
    "pedestrian",
    "pedestrian_core",
    "pedestrian_crosswalk",
    "pedestrian_road",
)


def normalize_lanelet_subtype(subtype: object) -> str:
    """Return a stable lowercase subtype for OSM/JOSM lanelet tags."""
    value = str(subtype or "unknown").strip().lower()
    return value or "unknown"


def valid_agent_types_for_lanelet(subtype: object) -> tuple[str, ...]:
    """Return the HetroD agent types allowed by one lanelet subtype."""
    normalized = normalize_lanelet_subtype(subtype)
    valid_for: list[str] = []
    if normalized in VEHICLE_REGION_SUBTYPES:
        valid_for.extend(("vehicle", "cyclist"))
    if normalized in CYCLIST_ONLY_REGION_SUBTYPES:
        valid_for.append("cyclist")
    if normalized in (
        PEDESTRIAN_CORE_REGION_SUBTYPES
        | PEDESTRIAN_CROSSWALK_REGION_SUBTYPES
    ):
        valid_for.append("pedestrian")
    if normalized in SHARED_LENIENT_REGION_SUBTYPES:
        valid_for.extend(AGENT_REGION_TYPES)
    return tuple(valid_for)


def is_review_only_subtype(subtype: object) -> bool:
    return False


def infer_lanelet_subtype(tags: dict[str, object]) -> tuple[str, str | None]:
    """Infer the two known missing-subtype patterns in the challenge maps."""
    subtype = normalize_lanelet_subtype(tags.get("subtype"))
    if subtype != "unknown":
        return subtype, None

    bicycle = str(tags.get("bicycle", "")).strip().lower()
    one_way = str(tags.get("one_way", "")).strip().lower()
    motorcycle = str(tags.get("participant:vehicle:motorcycle", "")).strip().lower()
    speed_limit = str(tags.get("speed_limit", "")).strip()
    if bicycle == "no" and one_way == "no":
        return "walkway", "missing_subtype_inferred_from_bicycle_no_and_one_way_no"
    if one_way == "yes" and (motorcycle == "yes" or speed_limit):
        return "road", "missing_subtype_inferred_from_motor_vehicle_tags"
    return subtype, "missing_subtype_unresolved"


def valid_agent_types_for_osm_tags(
    tags: dict[str, object],
) -> tuple[str, tuple[str, ...], str | None]:
    subtype, inference = infer_lanelet_subtype(tags)
    return subtype, valid_agent_types_for_lanelet(subtype), inference


def region_definition() -> dict[str, object]:
    """Serializable description embedded in generated HetroD scenarios."""
    return {
        "schema_version": HETROD_VALID_REGION_SCHEMA_VERSION,
        "policy": HETROD_VALID_REGION_POLICY,
        "vehicle_lanelet_subtypes": sorted(VEHICLE_REGION_SUBTYPES),
        "cyclist_lanelet_subtypes": sorted(
            VEHICLE_REGION_SUBTYPES | CYCLIST_ONLY_REGION_SUBTYPES
        ),
        "pedestrian_lanelet_subtypes": sorted(
            PEDESTRIAN_CORE_REGION_SUBTYPES
            | PEDESTRIAN_CROSSWALK_REGION_SUBTYPES
        ),
        "pedestrian_core_lanelet_subtypes": sorted(
            PEDESTRIAN_CORE_REGION_SUBTYPES
        ),
        "pedestrian_crosswalk_lanelet_subtypes": sorted(
            PEDESTRIAN_CROSSWALK_REGION_SUBTYPES
        ),
        "pedestrian_road_transition_lanelet_subtypes": sorted(
            VEHICLE_REGION_SUBTYPES
        ),
        "shared_lenient_lanelet_subtypes": sorted(SHARED_LENIENT_REGION_SUBTYPES),
        "crosswalk_is_pedestrian_transition": True,
        "map_unsupported_gt_policy": "exclude_and_report",
        "pedestrian_transition_time_budget": "gt_transition_frames_plus_slack",
        "pedestrian_transition_time_slack_s": (
            HETROD_PEDESTRIAN_TRANSITION_TIME_SLACK_S
        ),
        "pedestrian_gt_road_corridor_margin_m": (
            HETROD_PEDESTRIAN_CORRIDOR_MARGIN_M
        ),
        "unknown_inference_rules": {
            "bicycle=no and one_way=no": "walkway",
            "one_way=yes and motorcycle=yes or speed_limit present": "road",
        },
        "polygon_encoding": {
            "exterior": "float32[N,2]",
            "holes": "list[float32[M,2]]",
        },
        "minimum_preserved_hole_area_m2": HETROD_LENIENT_MIN_HOLE_AREA_M2,
        "boundary_margin_m_by_region": dict(HETROD_VALID_REGION_MARGIN_M),
        "boundary_margin_rationale": (
            "Vehicle/cyclist and permanent pedestrian core use a 0.75 m "
            "boundary allowance. Crosswalk and per-agent GT road transitions "
            "use 1.5 m; unsupported GT frames are excluded and reported."
        ),
    }


def count_region_memberships(
    memberships: Iterable[Iterable[str]],
) -> dict[str, int]:
    counts = {agent_type: 0 for agent_type in AGENT_REGION_TYPES}
    for valid_for in memberships:
        for agent_type in valid_for:
            if agent_type in counts:
                counts[agent_type] += 1
    return counts

"""DexEngine v0.7 40-Scene Real-World Robot-Deployment Visual Augmentation Library.

6 real-world deployment domains x 40 cohesive scenes (7 + 7 + 6 + 8 + 6 + 6 = 40):
  1. factory      (7): conveyor assembly, pegboard tooling, warehouse racking, ESD PCB, cleanroom, CNC, sorting hub
  2. robotics_lab (7): multi-robot lab, humanoid arena, gantry cell, mechatronics, bio/chem, perception, surgical bay
  3. outdoor      (6): sunlit sky + directional sun — rooftop patio, greenhouse, loading dock, market, barn, terrace
  4. home         (8): sage kitchen, marble kitchen, living room, laundry, oak library, Japandi tatami, pantry, sunroom
  5. commercial   (6): grocery aisle, restaurant prep, hospital pharmacy, coffee bar, mailroom, boutique
  6. workshop     (6): woodworking, tailor/textile, pottery atelier, brick loft, Nordic atelier, gallery studio

Strict invariants:
  - `[PRE_APP]` safe: `pxr`, `carb`, `numpy`, and `PIL` are imported lazily inside functions.
  - ZERO physics APIs added (audited via `strip_physics_tree` on every env).
  - Canonical desk footprint & robot keepout zone strictly untouched.
  - K-batched multi-env (`env_0..env_{K-1}`) supported with single global `DistantLight` for outdoor sun.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dexengine.record.looks import look_d as LOOK
from dexengine.record.looks.augvis import room_builders as RB
from dexengine.record.looks.augvis import room_primitives as RP
from dexengine.record.looks.augvis import room_textures as RT
from dexengine.record.looks.augvis import settings as PH

MARK = "[V07_ROOMS]"
ROOM_AUG_ROOT = "/World/AugVis/room"
ROOM_SUN_PATH = "/World/AugVis/room_sun"
BASE_EXPOSURE_S = float(LOOK.TONEMAP["/rtx/post/tonemap/exposureTime"])
WB_ADAPT_FRAC = 0.35

DOMAINS: tuple[str, ...] = ("factory", "robotics_lab", "outdoor", "home", "commercial", "workshop")
DOMAIN_LABELS: dict[str, str] = {
    "factory": "Factory & Logistics",
    "robotics_lab": "Robotics & Science Labs",
    "outdoor": "Outdoor & Semi-Outdoor",
    "home": "Home & Domestic",
    "commercial": "Commercial & Medical",
    "workshop": "Workshops & Studios",
}
DOMAIN_KELVIN_BOUNDS: dict[str, tuple[float, float]] = {
    "factory": (4200.0, 6200.0),
    "robotics_lab": (4400.0, 6200.0),
    "outdoor": (4000.0, 6200.0),
    "home": (3500.0, 5800.0),
    "commercial": (3800.0, 6200.0),
    "workshop": (3800.0, 6000.0),
}


@dataclass(frozen=True)
class RoomSpec:
    """Declarative metadata for one real-world robot-deployment room scene."""

    idx: int
    id: str
    domain: str
    name: str
    tagline: str
    layout: str
    whitepoint_k: float
    exposure_s: float
    ambient: float
    outdoor: bool
    wall_tex: str
    floor_tex: str
    desk_tex: str | None
    light_profile: str
    prop_archetype: str

    @property
    def domain_label(self) -> str:
        return DOMAIN_LABELS[self.domain]

    @property
    def kelvin_bounds(self) -> tuple[float, float]:
        return DOMAIN_KELVIN_BOUNDS[self.domain]

    def to_dict(self) -> dict[str, Any]:
        return {
            "idx": self.idx,
            "id": self.id,
            "domain": self.domain,
            "domain_label": self.domain_label,
            "name": self.name,
            "tagline": self.tagline,
            "layout": self.layout,
            "whitepoint_k": self.whitepoint_k,
            "exposure_s": self.exposure_s,
            "ambient": self.ambient,
            "outdoor": self.outdoor,
            "wall_tex": self.wall_tex,
            "floor_tex": self.floor_tex,
            "desk_tex": self.desk_tex,
            "light_profile": self.light_profile,
            "prop_archetype": self.prop_archetype,
        }


@dataclass(frozen=True)
class LightingSample:
    """Per-episode sampled lighting & camera exposure parameters for a `RoomSpec`."""

    color_temp_k: float
    whitepoint_k: float
    kelvin_delta: float
    azimuth_deg: float
    intensity_scale: float
    ambient_scale: float
    ambient_intensity: float
    exposure_scale: float
    exposure_s: float
    kelvin_range: tuple[float, float] = (3500.0, 6200.0)
    seed: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "color_temp_k": round(self.color_temp_k, 1),
            "whitepoint_k": round(self.whitepoint_k, 1),
            "kelvin_delta": round(self.kelvin_delta, 1),
            "azimuth_deg": round(self.azimuth_deg, 2),
            "intensity_scale": round(self.intensity_scale, 4),
            "ambient_scale": round(self.ambient_scale, 4),
            "ambient_intensity": round(self.ambient_intensity, 7),
            "exposure_scale": round(self.exposure_scale, 4),
            "exposure_s": round(self.exposure_s, 6),
            "seed": self.seed,
        }

    def describe(self) -> str:
        return (
            f"T={self.color_temp_k:.0f}K(wb={self.whitepoint_k:.0f}K) "
            f"az={self.azimuth_deg:+.1f}deg int=x{self.intensity_scale:.2f} "
            f"amb=x{self.ambient_scale:.2f} exp={self.exposure_s:.4f}s(x{self.exposure_scale:.2f})"
        )


def _spec(
    idx: int,
    rid: str,
    domain: str,
    name: str,
    tagline: str,
    layout: str,
    wp_k: float,
    amb: float,
    wall: str,
    floor: str,
    desk: str | None,
    light_profile: str,
    prop_archetype: str,
    *,
    outdoor: bool = False,
) -> RoomSpec:
    return RoomSpec(
        idx=idx,
        id=rid,
        domain=domain,
        name=name,
        tagline=tagline,
        layout=layout,
        whitepoint_k=wp_k,
        exposure_s=BASE_EXPOSURE_S,
        ambient=amb,
        outdoor=outdoor,
        wall_tex=wall,
        floor_tex=floor,
        desk_tex=desk,
        light_profile=light_profile,
        prop_archetype=prop_archetype,
    )


ROOM_CATALOG: tuple[RoomSpec, ...] = (
    # --- 1. Factory & Logistics (7) ---
    _spec(
        1,
        "01_conveyor_assembly",
        "factory",
        "Conveyor Belt Assembly Line",
        "Active roller conveyor with totes, safety striping, and tool pegboard wall",
        "Roller conveyor + pegboard tool wall + hazard tape",
        5300.0,
        0.00080,
        "Concrete034",
        "concrete_floor_02",
        "Planks021",
        "highbay_factory",
        "conveyor_pegboard",
    ),
    _spec(
        2,
        "02_pegboard_tool_line",
        "factory",
        "Pegboard Tooling & Maintenance Cell",
        "Full-span steel pegboard loaded with hanging hand tools above rolling chests",
        "Dual rolling tool chests + full-span steel pegboard",
        5150.0,
        0.00080,
        "PaintedBricks004",
        "Concrete034",
        "Wood048",
        "highbay_factory",
        "tool_chest_pegboard",
    ),
    _spec(
        3,
        "03_warehouse_packing",
        "factory",
        "Warehouse Fulfillment & Pallet Racking",
        "Steel orange-and-blue pallet racking stocked with shipping cartons and totes",
        "Double-bay warehouse pallet racks + corrugated cladding",
        5400.0,
        0.00084,
        "Concrete034",
        "Concrete034",
        "Chipboard004",
        "highbay_factory",
        "pallet_racks",
    ),
    _spec(
        4,
        "04_electronics_pcb",
        "factory",
        "Electronics & PCB Assembly Bay",
        "Anti-static ESD blue-grey benchtop with test instruments, monitors, and bins",
        "ESD assembly bench + steel pegboard + test instruments",
        5500.0,
        0.00078,
        "PaintedPlaster017",
        "Terrazzo001",
        None,
        "linear_lab",
        "esd_electronics",
    ),
    _spec(
        5,
        "05_cleanroom_battery",
        "factory",
        "Cleanroom & Battery Cell Line",
        "Modular aluminum-seamed cleanroom panels with stainless battery-tray conveyor",
        "Modular cleanroom walls + stainless roller conveyor",
        5600.0,
        0.00072,
        "PaintedPlaster017",
        "Terrazzo004",
        None,
        "linear_lab",
        "cleanroom_conveyor",
    ),
    _spec(
        6,
        "06_cnc_metalwork",
        "factory",
        "CNC Machine & Automotive Shop",
        "Enclosed CNC machining bay, steel I-beam columns, red chest, and dark pegboard",
        "CNC machine enclosure + I-beams + tool chest & pegboard",
        5100.0,
        0.00085,
        "Concrete034",
        "concrete_floor_02",
        "grey_oak_veneer_01",
        "highbay_factory",
        "cnc_bay",
    ),
    _spec(
        7,
        "07_sorting_conveyor",
        "factory",
        "Automated Parcel Sorting Hub",
        "Dual-lane parcel sorting conveyors with taped shipping boxes and pallet racks",
        "Front + rear parcel conveyors + warehouse pallet backdrop",
        5350.0,
        0.00084,
        "Concrete034",
        "concrete_floor_02",
        "WoodFloor051",
        "highbay_factory",
        "parcel_sorting",
    ),
    # --- 2. Robotics & Science Labs (7) ---
    _spec(
        8,
        "08_multi_robot_lab",
        "robotics_lab",
        "Multi-Robot Manipulation Lab",
        "Visual-only 6-DoF cobot arms on adjacent 80/20 benches plus mobile humanoid",
        "Dual background cobot arms + telemetry monitor + mobile robot",
        5150.0,
        0.00074,
        "PaintedPlaster017",
        "Terrazzo001",
        "ash_veneer",
        "linear_lab",
        "multi_cobot",
    ),
    _spec(
        9,
        "09_humanoid_arena",
        "robotics_lab",
        "Humanoid & Bimanual Research Arena",
        "Wheeled dual-arm mobile humanoids visible in Ego and Exo with mocap targets",
        "Arena floor markings + dual mobile humanoids + operator desk",
        5200.0,
        0.00076,
        "PaintedPlaster017",
        "Terrazzo005",
        "oak_veneer_01",
        "linear_lab",
        "mobile_humanoid",
    ),
    _spec(
        10,
        "10_gantry_cell",
        "robotics_lab",
        "Industrial Dual-Arm Gantry Cell",
        "80/20 aluminum safety gantry housing dual industrial orange 6-axis manipulators",
        "Extruded aluminum gantry cage + orange 6-axis robot arms",
        5300.0,
        0.00078,
        "Concrete034",
        "Terrazzo001",
        "ash_veneer",
        "linear_lab",
        "gantry_robots",
    ),
    _spec(
        11,
        "11_mechatronics_lab",
        "robotics_lab",
        "Electronics & Mechatronics Bench",
        "Desktop titanium cobot arm alongside multimeters, telemetry display, and pegboard",
        "Mechatronics workbench + desktop cobot + instrument pegboard",
        5100.0,
        0.00078,
        "Plaster002",
        "laminate_floor_02",
        "Wood048",
        "linear_lab",
        "mechatronics_bench",
    ),
    _spec(
        12,
        "12_bio_chem_lab",
        "robotics_lab",
        "Wet Chemistry & Bio-Automation Lab",
        "Clinical fume hood, dark epoxy bench, liquid-handling pipetting arm, and reagents",
        "Fume hood + pipetting robot arm + reagent storage shelves",
        5550.0,
        0.00074,
        "PaintedPlaster017",
        "Tiles040",
        None,
        "linear_lab",
        "biochem_fume_hood",
    ),
    _spec(
        13,
        "13_perception_lab",
        "robotics_lab",
        "University Vision & Perception Lab",
        "Camera tripod rig, calibration checkerboard, engineering whiteboard, and cobot cart",
        "Whiteboard + calibration checkerboard + tripod camera + cobot",
        5200.0,
        0.00078,
        "Plaster002",
        "Carpet001",
        "ash_veneer",
        "linear_lab",
        "vision_calibration",
    ),
    _spec(
        14,
        "14_medical_robot_bay",
        "robotics_lab",
        "Surgical & Medical Robotics Test Bay",
        "Pearl-white dual surgical manipulator booms on stainless cart with aqua panels",
        "Clinical aqua acoustic panels + dual surgical arms + monitor",
        5550.0,
        0.00072,
        "PaintedPlaster017",
        "Terrazzo004",
        None,
        "linear_lab",
        "surgical_bay",
    ),
    # --- 3. Outdoor & Semi-Outdoor (6) ---
    _spec(
        15,
        "15_rooftop_patio",
        "outdoor",
        "Sunlit Rooftop Courtyard Patio",
        "Open blue sky above low stone parapet, cedar pergola sunbeams, skyline, planters",
        "Open-sky parapet + cedar pergola beams + skyline silhouettes",
        5450.0,
        0.00086,
        "Concrete034",
        "Tiles078",
        "Wood048",
        "outdoor_sun",
        "rooftop_pergola",
        outdoor=True,
    ),
    _spec(
        16,
        "16_glass_greenhouse",
        "outdoor",
        "Botanical Glass Greenhouse",
        "Forest-green steel glasshouse mullions open to bright garden sky and cedar benches",
        "Brick knee-wall + steel greenhouse mullions + potting bench",
        5500.0,
        0.00086,
        "Plaster002",
        "Terrazzo005",
        "Planks021",
        "outdoor_sun",
        "greenhouse_potting",
        outdoor=True,
    ),
    _spec(
        17,
        "17_loading_dock",
        "outdoor",
        "Outdoor Logistics Loading Dock",
        "Wide-open warehouse dock bay looking out to crisp daylight sky with bollards",
        "Open dock bay columns + safety bollards + stacked pallets",
        5450.0,
        0.00088,
        "Concrete034",
        "Concrete034",
        "Chipboard004",
        "outdoor_sun",
        "loading_dock",
        outdoor=True,
    ),
    _spec(
        18,
        "18_farmers_market",
        "outdoor",
        "Open-Air Farmers Market Pavilion",
        "Timber pavilion posts, striped terracotta awning, wooden produce crates, blue sky",
        "Timber pavilion + striped canvas canopy + produce stall",
        5250.0,
        0.00086,
        "Plaster003",
        "Tiles078",
        "Planks021",
        "outdoor_sun",
        "market_crates",
        outdoor=True,
    ),
    _spec(
        19,
        "19_agri_packing_barn",
        "outdoor",
        "Open-Air Agricultural Packing Barn",
        "Heavy timber barn framing sunlit orchard hedges and sky beside harvest field bins",
        "Open timber barn bay + orchard hedge + harvest crate stacks",
        5250.0,
        0.00086,
        "Planks023A",
        "concrete_floor_02",
        "Planks021",
        "outdoor_sun",
        "agri_barn",
        outdoor=True,
    ),
    _spec(
        20,
        "20_cafe_terrace",
        "outdoor",
        "Sunlit Courtyard Cafe Terrace",
        "Golden afternoon sky over horizontal cedar privacy slats, stone bench, and palms",
        "Cedar slat fence + stone planter bench + golden sky",
        4950.0,
        0.00084,
        "Plaster003",
        "Tiles078",
        "Wood048",
        "outdoor_sun",
        "cafe_terrace",
        outdoor=True,
    ),
    # --- 4. Home & Domestic (8) ---
    _spec(
        21,
        "21_sage_kitchen",
        "home",
        "Contemporary Sage Cabinet Kitchen",
        "Matte sage cabinetry with brass pulls, honed travertine slab, tile backsplash",
        "Sage kitchen cabinets + ceramic backsplash + floating shelf",
        5050.0,
        0.00080,
        "Plaster003",
        "WoodFloor040",
        "Wood049",
        "nordic",
        "kitchen_sage",
    ),
    _spec(
        22,
        "22_marble_kitchen",
        "home",
        "Walnut & Carrara Marble Kitchen Island",
        "Dark walnut cabinetry, full-height Carrara marble slab, herringbone wood floor",
        "Walnut base cabinets + Carrara marble backsplash & island",
        5150.0,
        0.00078,
        "Plaster002",
        "herringbone_parquet",
        "Marble012",
        "nordic",
        "kitchen_marble",
    ),
    _spec(
        23,
        "23_family_living",
        "home",
        "Sunlit Family Living Room",
        "Woven area rugs, walnut credenza, framed minimalist canvases, sofa, and mullions",
        "Area rugs + walnut credenza + framed wall art + sofa/bookshelf",
        4800.0,
        0.00080,
        "Plaster003",
        "WoodFloor044",
        "cherry_veneer",
        "nordic",
        "living_room",
    ),
    _spec(
        24,
        "24_laundry_utility",
        "home",
        "Home Laundry & Utility Room",
        "Front-load washer and dryer under butcher-block folding counter with linens",
        "Side-by-side washer/dryer + folding counter + woven hamper",
        5250.0,
        0.00078,
        "Tiles002",
        "Tiles040",
        "oak_veneer_01",
        "linear_lab",
        "laundry_appliances",
    ),
    _spec(
        25,
        "25_oak_library",
        "home",
        "Sunlit Home Library & Study",
        "Floor-to-ceiling natural oak bookcases packed with colorful hardcovers over rug",
        "Full-wall oak bookcases (Ego & Exo) + woven reading rug",
        4650.0,
        0.00084,
        "Plaster003",
        "WoodFloor034",
        "cherry_veneer",
        "nordic",
        "library_bookcases",
    ),
    _spec(
        26,
        "26_japandi_tatami",
        "home",
        "Japandi Tatami & Shoji Apartment",
        "Authentic woven tatami flooring with dark heri borders and backlit shoji walls",
        "Backlit shoji kumiko screens + tatami floor + low hinoki shelf",
        5000.0,
        0.00078,
        "Plaster003",
        "Tatami001",
        "bamboo_veneer",
        "nordic",
        "japandi_shoji",
    ),
    _spec(
        27,
        "27_walkin_pantry",
        "home",
        "Walk-In Home Pantry & Storage",
        "Stocked floor-to-ceiling pantry shelving with canisters, jars, and prep counter",
        "Full-span domestic pantry shelves (Ego & Exo)",
        5000.0,
        0.00080,
        "beige_wall_001",
        "Tiles078",
        "Planks021",
        "nordic",
        "pantry_shelves",
    ),
    _spec(
        28,
        "28_sunroom_balcony",
        "home",
        "Sunlit Glass Sunroom & Veranda",
        "Panoramic steel-mullion glass walls filled with daylight sky, bench, and palms",
        "Panoramic mullion windows (Ego & Exo) + oak bench + greenery",
        5300.0,
        0.00080,
        "Plaster002",
        "WoodFloor044",
        "ash_veneer",
        "nordic",
        "sunroom_windows",
    ),
    # --- 5. Commercial, Retail & Medical (6) ---
    _spec(
        29,
        "29_grocery_aisle",
        "commercial",
        "Retail Grocery & Restocking Aisle",
        "Double-sided supermarket gondola shelving with red price strips and stocked goods",
        "Full retail gondola aisle (Ego & Exo) + price rails",
        5400.0,
        0.00078,
        "PaintedPlaster017",
        "Tiles040",
        "Plastic010",
        "linear_lab",
        "grocery_gondolas",
    ),
    _spec(
        30,
        "30_restaurant_prep",
        "commercial",
        "Commercial Restaurant Prep Kitchen",
        "Brushed stainless steel prep line, white subway tile, metro rack, and hotel pans",
        "Stainless prep counter + wall shelf + chrome metro rack",
        5500.0,
        0.00076,
        "Tiles105",
        "Tiles040",
        None,
        "linear_lab",
        "commercial_kitchen",
    ),
    _spec(
        31,
        "31_hospital_pharmacy",
        "commercial",
        "Hospital Pharmacy & Nursing Station",
        "Labeled medication drawer wall, dual clinical monitors, and dispensing shelves",
        "24-drawer medication wall + dual monitors + pharmacy rack",
        5550.0,
        0.00074,
        "PaintedPlaster017",
        "Terrazzo004",
        None,
        "linear_lab",
        "pharmacy_station",
    ),
    _spec(
        32,
        "32_coffee_bakery",
        "commercial",
        "Specialty Coffee Bar & Bakery Counter",
        "Chrome espresso machine, warm subway tile backsplash, fluted wood bar, brick walls",
        "Espresso bar counter + tile backsplash + floating shelf",
        4750.0,
        0.00100,
        "Bricks075A",
        "WoodFloor041",
        "Wood049",
        "nordic",
        "coffee_bar",
    ),
    _spec(
        33,
        "33_office_mailroom",
        "commercial",
        "Office Mailroom & Parcel Sorting",
        "18-slot wooden mail sorting cubbies, folders, parcels, stapler, and whiteboard",
        "6x3 mail cubby wall + sorting bench + parcel rack & whiteboard",
        5100.0,
        0.00078,
        "PaintedPlaster017",
        "Carpet001",
        "ash_veneer",
        "linear_lab",
        "mailroom_cubbies",
    ),
    _spec(
        34,
        "34_boutique_fulfillment",
        "commercial",
        "Modern Retail Boutique & Packing Counter",
        "Brushed-brass and travertine display shelving stocked with folded apparel & boxes",
        "Brass & travertine boutique shelves + herringbone floor",
        4950.0,
        0.00080,
        "Plaster003",
        "herringbone_parquet",
        "Marble014",
        "nordic",
        "boutique_display",
    ),
    # --- 6. Craft Workshops & Reference Studios (6) ---
    _spec(
        35,
        "35_woodworking_shop",
        "workshop",
        "Timber Carpentry & Woodworking Shop",
        "Plywood shop walls, wooden tool pegboard, heavy timber bench, and lumber rack",
        "Carpentry bench + wooden tool pegboard + lumber plank rack",
        5050.0,
        0.00084,
        "Chipboard004",
        "concrete_floor_02",
        "Planks021",
        "highbay_factory",
        "woodshop_bench",
    ),
    _spec(
        36,
        "36_tailor_textile",
        "workshop",
        "Tailoring, Textile & Garment Studio",
        "Natural cork pattern pinboard beside tall oak shelves stocked with fabric bolts",
        "Cork pattern board + rolled fabric-bolt shelves",
        5150.0,
        0.00080,
        "Plaster002",
        "WoodFloor051",
        "Fabric036",
        "nordic",
        "textile_bolts",
    ),
    _spec(
        37,
        "37_pottery_atelier",
        "workshop",
        "Ceramic & Pottery Wheel Atelier",
        "Warm plaster studio with open timber drying shelves filled with stoneware vessels",
        "Open raw timber drying shelves + glazed stoneware vessels",
        4950.0,
        0.00084,
        "Plaster004",
        "Tiles078",
        "Wood048",
        "nordic",
        "pottery_shelves",
    ),
    _spec(
        38,
        "38_brick_loft",
        "workshop",
        "Exposed Brick Urban Loft Studio",
        "Warm terracotta brick walls, black-steel pipe shelving, vintage camera, loft window",
        "Exposed brick + steel pipe shelving + industrial loft window",
        5050.0,
        0.00102,
        "Bricks075A",
        "WoodFloor040",
        "Wood049",
        "nordic",
        "brick_loft_shelves",
    ),
    _spec(
        39,
        "39_nordic_atelier",
        "workshop",
        "Sunlit Nordic Atelier (Ref. A)",
        "Alabaster plaster, vertical white-oak slats, floating travertine credenza",
        "Vertical white-oak slats + floating credenza + daylight window",
        5200.0,
        0.00076,
        "Plaster002",
        "WoodFloor039",
        "oak_veneer_01",
        "nordic",
        "nordic_slats",
    ),
    _spec(
        40,
        "40_gallery_studio",
        "workshop",
        "High-Key Architectural Gallery (Ref. D)",
        "Continuous fluted alabaster ribs, travertine floor, 3-point museum softboxes",
        "Continuous fluted alabaster ribs + sculptural travertine plinth",
        5200.0,
        0.00080,
        "Plaster002",
        "Marble014",
        "ash_veneer",
        "gallery_3pt",
        "gallery_fluted",
    ),
)

ROOM_BY_ID: dict[str, RoomSpec] = {r.id: r for r in ROOM_CATALOG}
ROOM_BY_IDX: dict[int, RoomSpec] = {r.idx: r for r in ROOM_CATALOG}


def rooms_for_domains(domains: tuple[str, ...] | list[str] | None = None) -> tuple[RoomSpec, ...]:
    """Filter `ROOM_CATALOG` to the requested domains (or all 40 rooms when `domains` is None)."""
    if not domains:
        return ROOM_CATALOG
    norm = tuple(str(d).strip().lower() for d in domains if str(d).strip())
    bad = [d for d in norm if d not in DOMAINS]
    if bad:
        raise ValueError(f"{MARK} unknown domain(s) {bad}; valid domains: {DOMAINS}")
    allowed = set(norm)
    return tuple(r for r in ROOM_CATALOG if r.domain in allowed)


def resolve_room(room_id: str | int) -> RoomSpec:
    """Resolve an exact room ID (`'01_conveyor_assembly'`) or 1-based index (`1` / `'01'`)."""
    if isinstance(room_id, int):
        if room_id in ROOM_BY_IDX:
            return ROOM_BY_IDX[room_id]
        raise ValueError(f"{MARK} unknown room index {room_id}; expected 1..{len(ROOM_CATALOG)}")
    key = str(room_id).strip()
    if key in ROOM_BY_ID:
        return ROOM_BY_ID[key]
    if key.isdigit() and int(key) in ROOM_BY_IDX:
        return ROOM_BY_IDX[int(key)]
    raise ValueError(f"{MARK} unknown room_id {room_id!r}; expected one of {len(ROOM_CATALOG)} catalog IDs")


def sample_room(
    seed: int,
    *,
    domains: tuple[str, ...] | list[str] | None = None,
    room_id: str | None = None,
) -> RoomSpec:
    """Deterministically sample a `RoomSpec` from `ROOM_CATALOG` (with optional domain filter or explicit pin)."""
    if room_id:
        spec = resolve_room(room_id)
        if domains:
            pool = rooms_for_domains(domains)
            if spec not in pool:
                raise ValueError(f"{MARK} pinned room_id {spec.id!r} (domain={spec.domain}) not in domains={domains}")
        return spec
    pool = rooms_for_domains(domains)
    h = int(hashlib.sha256(f"v07_room|{int(seed)}|{','.join(r.id for r in pool)}".encode()).hexdigest()[:16], 16)
    return pool[h % len(pool)]


def sample_room_lighting(room: RoomSpec, seed: int, cfg: PH.LightingJitterCfg | None = None) -> LightingSample:
    """Deterministically jitter color temp, key-light azimuth, light intensity, ambient fill, and camera exposure."""
    c = PH.LightingJitterCfg() if cfg is None else cfg
    h = int(hashlib.sha256(f"v07_light|{room.id}|{int(seed)}".encode()).hexdigest()[:16], 16)
    rng = random.Random(h)

    cfg_lo, cfg_hi = float(c.kelvin_range[0]), float(c.kelvin_range[1])
    dom_lo, dom_hi = room.kelvin_bounds
    lo_k = max(cfg_lo, dom_lo) if max(cfg_lo, dom_lo) <= min(cfg_hi, dom_hi) else cfg_lo
    hi_k = min(cfg_hi, dom_hi) if max(cfg_lo, dom_lo) <= min(cfg_hi, dom_hi) else cfg_hi

    span_lo = max(lo_k, room.whitepoint_k - 700.0)
    span_hi = min(hi_k, room.whitepoint_k + 700.0)
    if span_lo > span_hi:
        span_lo, span_hi = lo_k, hi_k
    color_temp_k = round(rng.uniform(span_lo, span_hi), 1)
    kelvin_delta = color_temp_k - room.whitepoint_k
    wp_k = max(cfg_lo, min(cfg_hi, room.whitepoint_k + WB_ADAPT_FRAC * kelvin_delta))

    az_deg = round(rng.uniform(*c.azimuth_deg), 2)
    int_scale = round(rng.uniform(*c.intensity_scale), 4)
    amb_scale = round(rng.uniform(*c.ambient_scale), 4)
    exp_scale = round(rng.uniform(*c.exposure_scale), 4)
    return LightingSample(
        color_temp_k=color_temp_k,
        whitepoint_k=round(wp_k, 1),
        kelvin_delta=round(kelvin_delta, 1),
        azimuth_deg=az_deg,
        intensity_scale=int_scale,
        ambient_scale=amb_scale,
        ambient_intensity=round(room.ambient * amb_scale, 7),
        exposure_scale=exp_scale,
        exposure_s=round(room.exposure_s * exp_scale, 6),
        kelvin_range=(cfg_lo, cfg_hi),
        seed=int(seed),
    )


def _room_bounds(stage) -> dict[str, float]:
    try:
        return LOOK._room(stage)
    except Exception:  # noqa: BLE001 — synthetic stage without Look-D walls falls back to canonical ROOM
        r = LOOK.ROOM
        return {
            "x0": r["cx"] - r["half"],
            "x1": r["cx"] + r["half"],
            "y0": r["cy"] - r["half"],
            "y1": r["cy"] + r["half"],
            "h": r["h"],
        }


def _desk_metal_paths(stage) -> list[str]:
    from pxr import Usd

    envs = stage.GetPrimAtPath("/World/envs")
    if not envs or not envs.IsValid():
        return []
    out: list[str] = []
    for env_p in envs.GetChildren():
        desk = stage.GetPrimAtPath(f"{env_p.GetPath()}/Desk")
        if not desk or not desk.IsValid():
            continue
        for sub in Usd.PrimRange(desk):
            if any(k in sub.GetName().lower() for k in ("metal", "leg", "frame")):
                out.append(str(sub.GetPath()))
                break
    return out


def _env_prefixes(stage, env_root: str) -> tuple[int, list[tuple[str, str, str]]]:
    """Return `(k_envs, [(aug_room_root, collect_look_root, floor_path), ...])` for env_0..K-1."""
    from dexengine.record.render import batch_scene as BR

    k_envs = BR.batched_env_count(stage)
    if env_root != "/World/envs/env_0" and k_envs == 1:
        return 1, [(f"{env_root}/AugRoom", f"{env_root}/CollectLook", f"{env_root}/AugRoom/floor")]
    entries = [
        (LOOK.ROOM_ROOT, LOOK.LOOK_ROOT, "/World/Floor"),
        *(
            (f"/World/envs/env_{i}/AugRoom", f"/World/envs/env_{i}/CollectLook", f"/World/envs/env_{i}/AugRoom/floor")
            for i in range(1, k_envs)
        ),
    ]
    return k_envs, entries


def _reset_and_bind_surfaces(
    stage, env_entries: list[tuple[str, str, str]], mats: dict[str, Any], *, outdoor: bool, aerial: bool
) -> None:
    from dexengine.record.looks import materials as DM

    dome = stage.GetPrimAtPath(LOOK.DOME_LIGHT)
    if dome and dome.IsValid() and dome.GetAttribute("inputs:intensity").IsValid():
        dome.GetAttribute("inputs:intensity").Set(0.0)
    for rroot, lroot, fpath in env_entries:
        RP.set_vis(stage, f"{lroot}/props", False)
        for pi in range(len(LOOK.PANEL_XY)):
            lt = stage.GetPrimAtPath(f"{lroot}/panel_{pi}")
            if lt and lt.IsValid() and lt.GetAttribute("inputs:intensity").IsValid():
                lt.GetAttribute("inputs:intensity").Set(0.0)
        for nm in LOOK.WALLS:
            wpath = f"{rroot}/{nm}"
            RP.set_vis(stage, wpath, not outdoor)
            if not outdoor:
                RP.bind_mat(stage, wpath, mats["wall"])
        RP.set_vis(stage, f"{lroot}/ceiling", not outdoor)
        RP.set_vis(stage, f"{lroot}/baseboard", not outdoor)
        if not outdoor:
            RP.bind_mat(stage, f"{lroot}/ceiling", mats["ceil"])
            RP.bind_mat(stage, f"{lroot}/baseboard", mats["base"])
        RP.bind_mat(stage, fpath, mats["floor"])
    if not aerial:
        for w in DM.desk_woods(stage):
            RP.bind_mat(stage, w, mats["desk"])
        if "desk_leg" in mats:
            for m in _desk_metal_paths(stage):
                RP.bind_mat(stage, m, mats["desk_leg"])


def _apply_rtx_settings(light_sample: LightingSample) -> bool:
    try:
        import carb
    except ImportError:
        return False
    wb = LOOK.blackbody_rgb(light_sample.whitepoint_k)
    cs = carb.settings.get_settings()
    cs.set(LOOK.WHITE_K, wb)
    cs.set("/rtx/sceneDb/ambientLightColor", wb)
    cs.set("/rtx/sceneDb/ambientLightIntensity", float(light_sample.ambient_intensity))
    cs.set("/rtx/post/tonemap/exposureTime", float(light_sample.exposure_s))
    return True


def apply_room_to_stage(
    stage,
    room: RoomSpec,
    light_sample: LightingSample,
    *,
    augvis_root: Path,
    env_root: str = "/World/envs/env_0",
    aerial: bool = False,
) -> dict[str, Any]:
    """Build `room` cleanly onto `stage` (0 physics APIs, K-batched multi-env aware, graceful mirror fallback)."""
    from pxr import UsdGeom

    from dexengine.record.render import batch_scene as BR

    k_envs, env_entries = _env_prefixes(stage, env_root)
    primary_root = ROOM_AUG_ROOT if env_root == "/World/envs/env_0" else f"{env_root}/AugVis/room"
    for stale in (primary_root, ROOM_SUN_PATH, *(f"/World/envs/env_{i}/AugVis/room" for i in range(1, k_envs))):
        if stage.GetPrimAtPath(stale).IsValid():
            stage.RemovePrim(stale)

    UsdGeom.Xform.Define(stage, primary_root)
    UsdGeom.Xform.Define(stage, f"{primary_root}/arch")
    UsdGeom.Xform.Define(stage, f"{primary_root}/lights")

    proc_tex = RT.ensure_proc_textures()
    ml = RP.MatLib(stage, room.id, augvis_root=Path(augvis_root), proc_tex=proc_tex)
    ctx = RP.BuildCtx(
        stage=stage,
        ml=ml,
        room=_room_bounds(stage),
        arch_root=f"{primary_root}/arch",
        lights_root=f"{primary_root}/lights",
        sun_path=ROOM_SUN_PATH,
        lighting=light_sample,
    )
    res = RB.ROOM_BUILDERS[room.id](ctx)
    is_outdoor = bool(res.get("outdoor", room.outdoor))
    _reset_and_bind_surfaces(stage, env_entries, res["mats"], outdoor=is_outdoor, aerial=aerial)

    # Mirror env_0 room arch + local RectLights into env_1..K-1 (DistantLight stays single at ROOM_SUN_PATH)
    for i in range(1, k_envs):
        BR.mirror_prim_subtree(stage, primary_root, f"/World/envs/env_{i}/AugVis/room", (0.0, 0.0, 0.0))

    audit_roots = [primary_root, ROOM_SUN_PATH, *(f"/World/envs/env_{i}/AugVis/room" for i in range(1, k_envs))]
    removed_total, left_total = 0, 0
    for rpath in audit_roots:
        prim = stage.GetPrimAtPath(rpath)
        if prim and prim.IsValid():
            rem, left = RP.strip_physics_tree(prim)
            removed_total += rem
            left_total += left
    if left_total != 0:
        raise RuntimeError(f"{MARK} scene {room.id} left {left_total} physics APIs under {primary_root}")

    rtx_applied = _apply_rtx_settings(light_sample)
    return {
        "room_id": room.id,
        "room_idx": room.idx,
        "domain": room.domain,
        "room_name": room.name,
        "outdoor": is_outdoor,
        "envs_applied": k_envs,
        "lighting": light_sample.to_dict(),
        "physics_apis_removed": removed_total,
        "physics_apis_left": left_total,
        "rtx_applied": rtx_applied,
    }


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Inspect and sample the v0.7 40-scene real-world deployment room catalog.")
    ap.add_argument("--list", action="store_true", help="List rooms (optionally filtered by --domains)")
    ap.add_argument("--domains", help="Comma-separated domain filter (or 'all')")
    ap.add_argument("--room-id", help="Inspect or pin one room ID (e.g. 01_conveyor_assembly or 1)")
    ap.add_argument("--sample", type=int, default=None, help="Sample a deterministic room + lighting jitter for SEED")
    ap.add_argument("--temp-range", help="Light color temp range in K (e.g. 3500,6200)")
    ap.add_argument("--exposure-jitter", help="Camera exposure jitter (e.g. 0.15 or 0.85,1.15)")
    ap.add_argument("--intensity-jitter", help="Light intensity jitter (e.g. 0.18 or 0.82,1.18)")
    ap.add_argument("--azimuth-jitter", help="Key-light azimuth jitter in deg (e.g. 45 or -45,45)")
    ap.add_argument("--json", action="store_true", help="Emit JSON output")
    return ap


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    doms = PH.parse_domains(args.domains)
    if args.sample is not None:
        env = {}
        if args.temp_range:
            env[PH.ENV_LIGHT_TEMP] = args.temp_range
        if args.exposure_jitter:
            env[PH.ENV_EXPOSURE] = args.exposure_jitter
        if args.intensity_jitter:
            env[PH.ENV_LIGHT_INTENSITY] = args.intensity_jitter
        if args.azimuth_jitter:
            env[PH.ENV_LIGHT_AZIMUTH] = args.azimuth_jitter
        lcfg = PH.LightingJitterCfg.from_env(env)
        room = sample_room(args.sample, domains=doms, room_id=args.room_id)
        ls = sample_room_lighting(room, args.sample, lcfg)
        out = {"room": room.to_dict(), "lighting": ls.to_dict(), "lighting_summary": ls.describe()}
        print(json.dumps(out, indent=2) if args.json else f"{room.id} ({room.domain}) — {room.name} | {ls.describe()}")
        return
    if args.room_id and not args.list:
        room = resolve_room(args.room_id)
        print(
            json.dumps(room.to_dict(), indent=2)
            if args.json
            else f"{room.idx:02d} {room.id} [{room.domain}] {room.name}: {room.tagline}"
        )
        return
    rooms = rooms_for_domains(doms)
    if args.json:
        print(
            json.dumps(
                {"count": len(rooms), "domains": list(doms or DOMAINS), "rooms": [r.to_dict() for r in rooms]}, indent=2
            )
        )
        return
    for d in doms or DOMAINS:
        sub = [r for r in rooms if r.domain == d]
        print(f"\n[{d}] {DOMAIN_LABELS[d]} ({len(sub)})")
        for r in sub:
            tag = "outdoor" if r.outdoor else r.light_profile
            print(f"  {r.idx:02d}. {r.id:<26} | {r.name:<40} | {r.whitepoint_k:.0f}K {tag}")


if __name__ == "__main__":
    main()

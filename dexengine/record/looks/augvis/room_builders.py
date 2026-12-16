"""All 40 cohesive real-world robot-deployment USD room builders (6 domains x 40 scenes).

Domains:
  1. Factory & Logistics (01..07)
  2. Robotics & Science Labs (08..14)
  3. Outdoor & Semi-Outdoor (15..20)
  4. Home & Domestic (21..28)
  5. Commercial, Retail & Medical (29..34)
  6. Craft Workshops & Reference Studios (35..40)

Every builder leaves the canonical desk footprint (`x in [-0.35, 0.41], y in [-0.70, 0.70], top z = 0.76`) and robot
keepout zone (`x in [-1.20, 0.70], y in [-0.95, 0.95]`) strictly clear and authors zero physics APIs.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from dexengine.record.looks.augvis.room_primitives import (
    BuildCtx,
    MatLib,
    add_box,
    add_cyl,
    add_model_prop,
    add_plant_prop,
    add_smooth_cyl,
    add_sphere,
    add_uv_quad,
    build_alu_robot_table,
    build_bg_cobot_arm,
    build_bg_mobile_humanoid,
    build_bookshelf,
    build_conveyor_line,
    build_framed_quad,
    build_gantry_frame,
    build_gondola_aisle,
    build_hazard_tape,
    build_hedge_row,
    build_indoor_lights,
    build_laundry_appliances,
    build_monitor,
    build_outdoor_sky_enclosure,
    build_pallet_rack,
    build_pegboard_tool_wall,
    build_rug,
    build_shoji_wall,
    build_tool_chest,
    build_window_wall,
)


def _base_mats(
    ml: MatLib,
    wall_f: str,
    wall_t: tuple[float, float, float],
    floor_f: str,
    floor_t: tuple[float, float, float],
    desk_f: str | None,
    desk_t: tuple[float, float, float],
    *,
    ceil_f: str | None = "Plaster002",
    ceil_t: tuple[float, float, float] = (0.98, 0.97, 0.95),
    base_rgb: tuple[float, float, float] = (0.86, 0.84, 0.80),
    leg_rgb: tuple[float, float, float] = (0.16, 0.17, 0.18),
    leg_met: float = 0.68,
    floor_r: float = 0.45,
    floor_tile: float = 1.6,
    desk_r: float = 0.42,
    desk_met: float = 0.0,
    wall_r: float = 0.78,
    wall_tile: float = 2.0,
) -> dict[str, Any]:
    return {
        "wall": ml.world("wall", folder=wall_f, tint=wall_t, roughness=wall_r, tile_m=wall_tile, bump=0.22),
        "ceil": (
            ml.world("ceil", folder=ceil_f, tint=ceil_t, roughness=0.86, tile_m=2.2, bump=0.14)
            if ceil_f
            else ml.solid("ceil", ceil_t, roughness=0.86)
        ),
        "floor": ml.world("floor", folder=floor_f, tint=floor_t, roughness=floor_r, tile_m=floor_tile, bump=0.28),
        "desk": (
            ml.world("desk", folder=desk_f, tint=desk_t, roughness=desk_r, metallic=desk_met, tile_m=1.0, bump=0.24)
            if desk_f
            else ml.solid("desk", desk_t, metallic=desk_met, roughness=desk_r)
        ),
        "base": ml.solid("base", base_rgb, roughness=0.62),
        "desk_leg": ml.solid("desk_leg", leg_rgb, metallic=leg_met, roughness=0.36),
    }


def _bounds(ctx: BuildCtx) -> tuple[float, float, float, float, float]:
    r = ctx.room
    return r["x0"], r["x1"], r["y0"], r["y1"], r["h"]


# ==================== DOMAIN 1: FACTORY & LOGISTICS (7) ====================
def build_01_conveyor_assembly(ctx: BuildCtx) -> dict[str, Any]:
    st, ml = ctx.stage, ctx.ml
    x0, x1, _, _, _ = _bounds(ctx)
    mats = _base_mats(
        ml,
        "Concrete034",
        (0.94, 0.95, 0.96),
        "concrete_floor_02",
        (0.94, 0.95, 0.95),
        "Planks021",
        (0.94, 0.86, 0.74),
        ceil_f=None,
        ceil_t=(0.86, 0.88, 0.90),
        base_rgb=(0.30, 0.32, 0.34),
        leg_rgb=(0.24, 0.26, 0.28),
        floor_r=0.52,
    )
    build_hazard_tape(st, ml, ctx.p("haz_px"), 1.15, -2.5, 2.5)
    build_conveyor_line(st, ml, ctx.p("conv_px"), 1.62, 0.0, length=4.2, height=0.74, items="totes")
    build_pegboard_tool_wall(st, ml, ctx.p("peg_px"), x1, -1, cy=0.0, width=3.2, z_bot=0.66, z_top=1.42, style="dark")
    build_hazard_tape(st, ml, ctx.p("haz_nx"), -1.95, -2.5, 2.5)
    build_conveyor_line(st, ml, ctx.p("conv_nx"), -2.55, 0.65, length=2.6, height=0.74, items="totes")
    build_tool_chest(st, ml, ctx.p("chest_nx"), x0 + 0.34, -1.25, 1, width=1.32, color="red")
    build_pegboard_tool_wall(st, ml, ctx.p("peg_nx"), x0, 1, cy=-1.25, width=1.6, z_bot=0.86, z_top=1.70, style="steel")
    build_indoor_lights(ctx, style="highbay_factory", key_k=5300.0, fill_k=5600.0)
    return {"mats": mats, "whitepoint_k": 5300.0, "ambient": 0.00080}


def build_02_pegboard_tool_line(ctx: BuildCtx) -> dict[str, Any]:
    st, ml = ctx.stage, ctx.ml
    x0, x1, _, _, _ = _bounds(ctx)
    mats = _base_mats(
        ml,
        "PaintedBricks004",
        (0.94, 0.95, 0.95),
        "Concrete034",
        (0.86, 0.87, 0.88),
        "Wood048",
        (0.96, 0.88, 0.74),
        ceil_f=None,
        ceil_t=(0.88, 0.89, 0.90),
        base_rgb=(0.24, 0.26, 0.28),
        leg_rgb=(0.70, 0.16, 0.14),
        floor_r=0.54,
    )
    build_hazard_tape(st, ml, ctx.p("haz_px"), 1.25, -2.5, 2.5)
    build_tool_chest(st, ml, ctx.p("ch_l"), x1 - 0.30, -0.82, -1, width=1.36, color="red")
    build_tool_chest(st, ml, ctx.p("ch_r"), x1 - 0.30, 0.82, -1, width=1.36, color="dark")
    build_pegboard_tool_wall(st, ml, ctx.p("peg_px"), x1, -1, cy=0.0, width=3.1, z_bot=0.84, z_top=1.78, style="steel")
    add_model_prop(st, ml, ctx.p("multi_px"), "retro_multimeter", (x1 - 0.30, 0.72, 0.836), yaw=-150.0, scale=0.88)
    build_pallet_rack(st, ml, ctx.p("pr_nx"), x0 + 0.36, -1.25, width=1.8, seed=2)
    build_tool_chest(st, ml, ctx.p("ch_nx"), x0 + 0.32, 1.15, 1, width=1.28, color="red")
    build_pegboard_tool_wall(st, ml, ctx.p("peg_nx"), x0, 1, cy=1.15, width=1.45, z_bot=0.86, z_top=1.72, style="dark")
    build_indoor_lights(ctx, style="highbay_factory", key_k=5100.0, fill_k=5400.0)
    return {"mats": mats, "whitepoint_k": 5150.0, "ambient": 0.00080}


def build_03_warehouse_packing(ctx: BuildCtx) -> dict[str, Any]:
    st, ml = ctx.stage, ctx.ml
    x0, x1, y0, y1, h = _bounds(ctx)
    mats = _base_mats(
        ml,
        "Concrete034",
        (0.94, 0.94, 0.92),
        "Concrete034",
        (0.88, 0.88, 0.86),
        "Chipboard004",
        (0.96, 0.88, 0.74),
        ceil_f=None,
        ceil_t=(0.90, 0.90, 0.90),
        base_rgb=(0.82, 0.64, 0.16),
        leg_rgb=(0.16, 0.34, 0.58),
        floor_r=0.58,
    )
    m_corr = ml.uv_image("corr_st", ml.proc["corrugated_steel"], roughness=0.45, metallic=0.55, tile_uv=(8.0, 2.0))
    pts = [(x1 - 0.015, y0, 1.2), (x1 - 0.015, y1, 1.2), (x1 - 0.015, y1, h), (x1 - 0.015, y0, h)]
    add_uv_quad(st, ctx.p("corr_px"), pts, m_corr, 8.0, 1.5)
    build_hazard_tape(st, ml, ctx.p("haz_px"), 1.12, -2.5, 2.5)
    build_pallet_rack(st, ml, ctx.p("rack_px"), x1 - 0.38, 0.0, width=3.4, depth=0.64, seed=3)
    build_hazard_tape(st, ml, ctx.p("haz_nx"), -2.10, -2.5, 2.5)
    build_pallet_rack(st, ml, ctx.p("rack_nx"), x0 + 0.38, 0.0, width=3.6, depth=0.64, seed=13)
    build_indoor_lights(ctx, style="highbay_factory", key_k=5400.0, fill_k=5600.0)
    return {"mats": mats, "whitepoint_k": 5400.0, "ambient": 0.00084}


def build_04_electronics_pcb(ctx: BuildCtx) -> dict[str, Any]:
    st, ml = ctx.stage, ctx.ml
    x0, x1, _, _, _ = _bounds(ctx)
    mats = _base_mats(
        ml,
        "PaintedPlaster017",
        (0.95, 0.96, 0.97),
        "Terrazzo001",
        (0.94, 0.95, 0.96),
        None,
        (0.36, 0.48, 0.58),
        ceil_f=None,
        ceil_t=(0.94, 0.95, 0.96),
        base_rgb=(0.68, 0.72, 0.76),
        leg_rgb=(0.76, 0.79, 0.82),
        floor_r=0.38,
        desk_r=0.58,
    )
    m_esd = ml.solid("esd_mat", (0.32, 0.46, 0.58), roughness=0.56)
    build_alu_robot_table(st, ml, ctx.p("esd_px"), x1 - 0.38, 0.0, sx=0.68, sy=2.8, h=0.76, top_mat=m_esd)
    build_pegboard_tool_wall(st, ml, ctx.p("peg_px"), x1, -1, cy=0.0, width=2.8, z_bot=0.78, z_top=1.65, style="steel")
    build_monitor(st, ml, ctx.p("mon1"), (x1 - 0.34, 0.72, 0.76), -1, width=0.52, height=0.30)
    add_model_prop(st, ml, ctx.p("mm1"), "retro_multimeter", (x1 - 0.36, -0.58, 0.76), yaw=-145.0, scale=0.92)
    add_model_prop(st, ml, ctx.p("mm2"), "retro_multimeter", (x1 - 0.36, -0.18, 0.76), yaw=-170.0, scale=0.86)
    build_alu_robot_table(st, ml, ctx.p("esd_nx"), x0 + 0.38, 1.15, sx=0.64, sy=1.45, h=0.76, top_mat=m_esd)
    build_monitor(st, ml, ctx.p("mon2"), (x0 + 0.34, 1.15, 0.76), 1, width=0.52, height=0.30)
    build_gondola_aisle(st, ml, ctx.p("bins_nx"), x0 + 0.25, -1.25, 1, width=1.6, seed=4, mode="pharmacy")
    build_indoor_lights(ctx, style="linear_lab", key_k=5500.0, fill_k=5800.0)
    return {"mats": mats, "whitepoint_k": 5500.0, "ambient": 0.00078}


def build_05_cleanroom_battery(ctx: BuildCtx) -> dict[str, Any]:
    st, ml = ctx.stage, ctx.ml
    x0, x1, _, _, h = _bounds(ctx)
    mats = _base_mats(
        ml,
        "PaintedPlaster017",
        (0.94, 0.96, 0.97),
        "Terrazzo004",
        (0.92, 0.94, 0.95),
        None,
        (0.66, 0.70, 0.74),
        ceil_f=None,
        ceil_t=(0.94, 0.96, 0.97),
        base_rgb=(0.72, 0.76, 0.80),
        leg_rgb=(0.76, 0.79, 0.82),
        leg_met=0.84,
        floor_r=0.34,
        desk_r=0.34,
        desk_met=0.74,
    )
    m_alu = ml.solid("cr_alu", (0.80, 0.83, 0.86), metallic=0.84, roughness=0.24)
    m_panel = ml.solid("cr_pan", (0.94, 0.96, 0.98), roughness=0.26, specular=0.56)
    for i in range(6):
        yy = -2.2 + i * 0.88
        add_box(st, ctx.p(f"seam_px_{i}"), (x1 - 0.015, yy, h / 2), (0.02, 0.032, h), m_alu)
        add_box(st, ctx.p(f"seam_nx_{i}"), (x0 + 0.015, yy, h / 2), (0.02, 0.032, h), m_alu)
    add_box(st, ctx.p("glass_px"), (x1 - 0.025, 0.0, 1.35), (0.02, 2.6, 0.90), m_panel)
    build_conveyor_line(st, ml, ctx.p("conv_cr"), 1.62, 0.0, length=4.0, height=0.78, stainless=True, items="battery")
    build_conveyor_line(
        st, ml, ctx.p("conv_cr_nx"), -2.55, -1.1, length=2.4, height=0.78, stainless=True, items="battery"
    )
    build_alu_robot_table(st, ml, ctx.p("cr_tbl"), x0 + 0.42, 1.25, sx=0.66, sy=1.3, h=0.76, top_mat=m_alu)
    build_monitor(st, ml, ctx.p("cr_mon"), (x0 + 0.36, 1.25, 0.76), 1, medical=True)
    build_indoor_lights(ctx, style="linear_lab", key_k=5700.0, fill_k=6000.0)
    return {"mats": mats, "whitepoint_k": 5600.0, "ambient": 0.00072}


def build_06_cnc_metalwork(ctx: BuildCtx) -> dict[str, Any]:
    st, ml = ctx.stage, ctx.ml
    x0, x1, _, _, h = _bounds(ctx)
    mats = _base_mats(
        ml,
        "Concrete034",
        (0.86, 0.87, 0.88),
        "concrete_floor_02",
        (0.84, 0.85, 0.85),
        "grey_oak_veneer_01",
        (0.84, 0.84, 0.82),
        ceil_f=None,
        ceil_t=(0.84, 0.85, 0.86),
        base_rgb=(0.22, 0.24, 0.26),
        leg_rgb=(0.20, 0.22, 0.24),
        floor_r=0.48,
    )
    m_steel = ml.solid("cnc_st", (0.56, 0.60, 0.64), metallic=0.72, roughness=0.34)
    m_yel = ml.solid("cnc_yel", (0.88, 0.66, 0.12), roughness=0.40)
    m_dark = ml.solid("cnc_dk", (0.20, 0.22, 0.24), metallic=0.55, roughness=0.42)
    m_win = ml.solid("cnc_win", (0.14, 0.18, 0.22), metallic=0.25, roughness=0.16, specular=0.70)
    for i, yy in enumerate((-1.8, 1.8)):
        add_box(st, ctx.p(f"ibeam_px_{i}"), (x1 - 0.10, yy, h / 2), (0.18, 0.14, h), m_dark)
    add_box(st, ctx.p("cnc_cab"), (x1 - 0.42, -0.95, 0.86), (0.76, 1.36, 1.72), m_steel)
    add_box(st, ctx.p("cnc_door"), (x1 - 0.81, -0.95, 1.05), (0.02, 0.72, 0.68), m_win)
    add_box(st, ctx.p("cnc_stripe"), (x1 - 0.81, -0.95, 0.56), (0.02, 1.32, 0.07), m_yel)
    build_tool_chest(st, ml, ctx.p("cnc_ch"), x1 - 0.30, 0.78, -1, width=1.32, color="red")
    build_pegboard_tool_wall(
        st, ml, ctx.p("cnc_peg"), x1, -1, cy=0.78, width=1.45, z_bot=0.86, z_top=1.74, style="dark"
    )
    build_hazard_tape(st, ml, ctx.p("cnc_hz"), 1.18, -2.5, 2.5)
    build_tool_chest(st, ml, ctx.p("cnc_ch_nx"), x0 + 0.32, -1.15, 1, width=1.35, color="dark")
    build_pallet_rack(st, ml, ctx.p("cnc_rk_nx"), x0 + 0.36, 1.15, width=1.75, seed=6)
    build_indoor_lights(ctx, style="highbay_factory", key_k=5000.0, fill_k=5400.0)
    return {"mats": mats, "whitepoint_k": 5100.0, "ambient": 0.00085}


def build_07_sorting_conveyor(ctx: BuildCtx) -> dict[str, Any]:
    st, ml = ctx.stage, ctx.ml
    _, x1, _, _, _ = _bounds(ctx)
    mats = _base_mats(
        ml,
        "Concrete034",
        (0.94, 0.94, 0.94),
        "concrete_floor_02",
        (0.92, 0.92, 0.90),
        "WoodFloor051",
        (0.94, 0.88, 0.78),
        ceil_f=None,
        ceil_t=(0.90, 0.90, 0.90),
        base_rgb=(0.86, 0.66, 0.14),
        leg_rgb=(0.24, 0.26, 0.28),
        floor_r=0.52,
    )
    build_hazard_tape(st, ml, ctx.p("hz_px"), 1.06, -2.5, 2.5)
    build_conveyor_line(st, ml, ctx.p("conv1"), 1.52, 0.0, length=4.4, width=0.60, height=0.72, items="parcels")
    build_pallet_rack(st, ml, ctx.p("rk_px"), x1 - 0.30, 0.0, width=3.8, depth=0.50, seed=7)
    build_hazard_tape(st, ml, ctx.p("hz_nx"), -2.05, -2.5, 2.5)
    build_conveyor_line(st, ml, ctx.p("conv2"), -2.65, 0.0, length=4.2, width=0.58, height=0.72, items="parcels")
    build_indoor_lights(ctx, style="highbay_factory", key_k=5300.0, fill_k=5600.0)
    return {"mats": mats, "whitepoint_k": 5350.0, "ambient": 0.00084}


# ==================== DOMAIN 2: ROBOTICS & SCIENCE LABS (7) ====================
def build_08_multi_robot_lab(ctx: BuildCtx) -> dict[str, Any]:
    st, ml = ctx.stage, ctx.ml
    _, x1, _, _, _ = _bounds(ctx)
    mats = _base_mats(
        ml,
        "PaintedPlaster017",
        (0.97, 0.97, 0.96),
        "Terrazzo001",
        (0.97, 0.97, 0.96),
        "ash_veneer",
        (0.98, 0.96, 0.92),
        ceil_f=None,
        ceil_t=(0.96, 0.96, 0.95),
        base_rgb=(0.74, 0.76, 0.78),
        leg_rgb=(0.76, 0.78, 0.80),
        leg_met=0.82,
        floor_r=0.34,
    )
    build_alu_robot_table(st, ml, ctx.p("rt_px"), 1.72, -0.35, sx=0.76, sy=2.40, h=0.62)
    build_bg_cobot_arm(
        st, ml, ctx.p("cobot_px1"), (1.72, -0.82, 0.62), yaw=-145.0, theme="white_cobalt", pose="reach", scale=0.95
    )
    build_bg_cobot_arm(
        st, ml, ctx.p("cobot_px2"), (1.76, 0.42, 0.62), yaw=155.0, theme="titanium_teal", pose="pick", scale=0.92
    )
    build_monitor(st, ml, ctx.p("mon_px"), (1.92, -0.18, 0.62), -1, width=0.56, height=0.34)
    for k, (by, rgb) in enumerate(
        ((-0.56, (0.82, 0.24, 0.18)), (-0.42, (0.20, 0.56, 0.82)), (0.18, (0.88, 0.68, 0.16)))
    ):
        add_box(
            st, ctx.p(f"blk_{k}"), (1.58, by, 0.652), (0.064, 0.064, 0.064), ml.solid(f"lblk_{k}", rgb, roughness=0.40)
        )
    build_framed_quad(st, ml, ctx.p("cal_px"), x1, -1, 1.38, 1.08, 0.68, 0.52, "checkerboard_calib")
    build_alu_robot_table(st, ml, ctx.p("rt_nx"), -2.85, 1.25, sx=0.72, sy=1.55, h=0.62)
    build_bg_cobot_arm(
        st, ml, ctx.p("cobot_nx"), (-2.85, 1.25, 0.62), yaw=-25.0, theme="white_cobalt", pose="inspect", scale=0.94
    )
    build_bg_mobile_humanoid(st, ml, ctx.p("mh_nx"), (-2.45, -1.28, 0.0), yaw=28.0)
    build_indoor_lights(ctx, style="linear_lab", key_k=5100.0, fill_k=5600.0)
    return {"mats": mats, "whitepoint_k": 5150.0, "ambient": 0.00074}


def build_09_humanoid_arena(ctx: BuildCtx) -> dict[str, Any]:
    st, ml = ctx.stage, ctx.ml
    _, x1, _, _, _ = _bounds(ctx)
    mats = _base_mats(
        ml,
        "PaintedPlaster017",
        (0.95, 0.96, 0.96),
        "Terrazzo005",
        (0.94, 0.94, 0.94),
        "oak_veneer_01",
        (0.98, 0.94, 0.88),
        ceil_f=None,
        ceil_t=(0.94, 0.95, 0.95),
        base_rgb=(0.24, 0.26, 0.28),
        leg_rgb=(0.20, 0.22, 0.24),
        floor_r=0.38,
    )
    build_hazard_tape(st, ml, ctx.p("arena_t1"), 1.18, -2.2, 2.2, width=0.07)
    build_bg_mobile_humanoid(st, ml, ctx.p("hum_px"), (1.68, -0.72, 0.0), yaw=158.0)
    build_alu_robot_table(st, ml, ctx.p("op_px"), 1.82, 0.78, sx=0.66, sy=1.35, h=0.72)
    build_monitor(st, ml, ctx.p("mon1"), (1.84, 0.56, 0.72), -1, width=0.52, height=0.32)
    build_monitor(st, ml, ctx.p("mon2"), (1.84, 1.12, 0.72), -1, width=0.46, height=0.30)
    build_framed_quad(st, ml, ctx.p("wb_px"), x1, -1, -0.68, 1.18, 1.10, 0.68, "whiteboard_lab")
    build_framed_quad(st, ml, ctx.p("cb_px"), x1, -1, 0.78, 1.24, 0.64, 0.48, "checkerboard_calib")
    build_bg_mobile_humanoid(st, ml, ctx.p("hum_nx"), (-2.55, 1.25, 0.0), yaw=-24.0)
    build_alu_robot_table(st, ml, ctx.p("op_nx"), -2.95, -1.25, sx=0.68, sy=1.40, h=0.72)
    build_bg_cobot_arm(
        st, ml, ctx.p("cb_nx"), (-2.95, -1.25, 0.72), yaw=25.0, theme="titanium_teal", pose="high", scale=1.0
    )
    build_indoor_lights(ctx, style="linear_lab", key_k=5200.0, fill_k=5600.0)
    return {"mats": mats, "whitepoint_k": 5200.0, "ambient": 0.00076}


def build_10_gantry_cell(ctx: BuildCtx) -> dict[str, Any]:
    st, ml = ctx.stage, ctx.ml
    x0, _, _, _, _ = _bounds(ctx)
    mats = _base_mats(
        ml,
        "Concrete034",
        (0.94, 0.95, 0.96),
        "Terrazzo001",
        (0.92, 0.93, 0.94),
        "ash_veneer",
        (0.94, 0.92, 0.88),
        ceil_f=None,
        ceil_t=(0.94, 0.95, 0.96),
        base_rgb=(0.86, 0.66, 0.14),
        leg_rgb=(0.24, 0.26, 0.28),
        floor_r=0.38,
    )
    build_hazard_tape(st, ml, ctx.p("gt_hz"), 1.15, -2.4, 2.4)
    build_gantry_frame(st, ml, ctx.p("gantry_px"), 1.75, 0.0, sx=0.88, sy=2.55, h=1.95)
    build_alu_robot_table(st, ml, ctx.p("gt_tbl"), 1.75, 0.0, sx=0.76, sy=2.35, h=0.62)
    build_bg_cobot_arm(
        st, ml, ctx.p("ind_arm1"), (1.75, -0.58, 0.62), yaw=-150.0, theme="orange_black", pose="pick", scale=0.96
    )
    build_bg_cobot_arm(
        st, ml, ctx.p("ind_arm2"), (1.75, 0.62, 0.62), yaw=150.0, theme="orange_black", pose="reach", scale=0.94
    )
    build_monitor(st, ml, ctx.p("gt_mon"), (1.88, 0.04, 0.62), -1, width=0.48, height=0.30)
    build_gantry_frame(st, ml, ctx.p("gantry_nx"), -2.90, 1.25, sx=0.82, sy=1.55, h=1.95)
    build_alu_robot_table(st, ml, ctx.p("gt_tbl_nx"), -2.90, 1.25, sx=0.72, sy=1.42, h=0.62)
    build_bg_cobot_arm(
        st, ml, ctx.p("ind_arm_nx"), (-2.90, 1.25, 0.62), yaw=-20.0, theme="orange_black", pose="reach", scale=0.95
    )
    build_tool_chest(st, ml, ctx.p("gt_ch_nx"), x0 + 0.34, -1.25, 1, width=1.28, color="dark")
    build_indoor_lights(ctx, style="linear_lab", key_k=5300.0, fill_k=5600.0)
    return {"mats": mats, "whitepoint_k": 5300.0, "ambient": 0.00078}


def build_11_mechatronics_lab(ctx: BuildCtx) -> dict[str, Any]:
    st, ml = ctx.stage, ctx.ml
    x0, x1, _, _, _ = _bounds(ctx)
    mats = _base_mats(
        ml,
        "Plaster002",
        (0.95, 0.95, 0.93),
        "laminate_floor_02",
        (0.94, 0.90, 0.84),
        "Wood048",
        (0.95, 0.88, 0.78),
        ceil_f=None,
        ceil_t=(0.95, 0.95, 0.94),
        base_rgb=(0.62, 0.64, 0.66),
        leg_rgb=(0.24, 0.26, 0.28),
        floor_r=0.46,
    )
    m_top = ml.world("mech_top", folder="ash_veneer", tint=(0.94, 0.91, 0.86), roughness=0.45, tile_m=1.0)
    build_alu_robot_table(st, ml, ctx.p("mech_t"), 1.82, 0.0, sx=0.72, sy=2.85, h=0.72, top_mat=m_top)
    build_bg_cobot_arm(
        st, ml, ctx.p("mech_arm"), (1.76, -0.92, 0.72), yaw=-140.0, theme="titanium_teal", pose="inspect", scale=0.88
    )
    build_monitor(st, ml, ctx.p("m_mon1"), (1.92, -0.12, 0.72), -1, width=0.54, height=0.32)
    add_model_prop(st, ml, ctx.p("m_mm1"), "retro_multimeter", (1.76, 0.44, 0.72), yaw=-155.0, scale=0.95)
    add_model_prop(st, ml, ctx.p("m_mm2"), "retro_multimeter", (1.76, 0.82, 0.72), yaw=-168.0, scale=0.90)
    add_model_prop(st, ml, ctx.p("m_st"), "stationery_supplies", (1.74, 1.18, 0.72), yaw=-120.0, scale=1.05)
    build_pegboard_tool_wall(st, ml, ctx.p("m_peg"), x1, -1, cy=0.35, width=2.2, z_bot=0.82, z_top=1.68, style="steel")
    build_bookshelf(st, ml, ctx.p("m_bk"), x0 + 0.22, -1.25, 1, width=1.45, n_tiers=4, seed=11)
    build_alu_robot_table(st, ml, ctx.p("m_tnx"), x0 + 0.42, 1.20, sx=0.66, sy=1.45, h=0.72)
    build_bg_cobot_arm(
        st, ml, ctx.p("m_arm_nx"), (x0 + 0.42, 1.20, 0.72), yaw=-20.0, theme="white_cobalt", pose="reach", scale=0.90
    )
    build_indoor_lights(ctx, style="linear_lab", key_k=5000.0, fill_k=5400.0)
    return {"mats": mats, "whitepoint_k": 5100.0, "ambient": 0.00078}


def build_12_bio_chem_lab(ctx: BuildCtx) -> dict[str, Any]:
    st, ml = ctx.stage, ctx.ml
    x0, x1, _, _, _ = _bounds(ctx)
    mats = _base_mats(
        ml,
        "PaintedPlaster017",
        (0.92, 0.95, 0.96),
        "Tiles040",
        (0.90, 0.93, 0.94),
        None,
        (0.56, 0.62, 0.66),
        ceil_f=None,
        ceil_t=(0.94, 0.96, 0.97),
        base_rgb=(0.56, 0.68, 0.72),
        leg_rgb=(0.72, 0.76, 0.78),
        floor_r=0.36,
        desk_r=0.38,
    )
    m_cab = ml.solid("bio_cab", (0.86, 0.91, 0.93), roughness=0.34)
    m_epoxy = ml.solid("bio_epx", (0.22, 0.25, 0.28), roughness=0.36)
    m_alu = ml.solid("bio_alu", (0.78, 0.82, 0.85), metallic=0.84, roughness=0.24)
    m_aqua = ml.solid("bio_aq", (0.28, 0.68, 0.74), roughness=0.34)
    add_box(st, ctx.p("b_cab"), (x1 - 0.34, 0.0, 0.40), (0.64, 3.4, 0.80), m_cab)
    add_box(st, ctx.p("b_top"), (x1 - 0.34, 0.0, 0.82), (0.68, 3.44, 0.04), m_epoxy)
    add_box(st, ctx.p("fh_l"), (x1 - 0.36, -1.52, 1.38), (0.66, 0.08, 1.12), m_cab)
    add_box(st, ctx.p("fh_r"), (x1 - 0.36, -0.22, 1.38), (0.66, 0.08, 1.12), m_cab)
    add_box(st, ctx.p("fh_top"), (x1 - 0.36, -0.87, 1.88), (0.68, 1.38, 0.16), m_aqua)
    add_box(st, ctx.p("fh_sash"), (x1 - 0.66, -0.87, 1.32), (0.025, 1.24, 0.03), m_alu)
    build_bg_cobot_arm(
        st, ml, ctx.p("bio_arm"), (x1 - 0.36, 0.56, 0.84), yaw=-160.0, theme="medical_white", pose="pick", scale=0.85
    )
    bottles = (
        (-1.18, (0.24, 0.66, 0.76)),
        (-0.98, (0.86, 0.58, 0.22)),
        (-0.72, (0.34, 0.68, 0.46)),
        (1.12, (0.28, 0.52, 0.82)),
        (1.28, (0.82, 0.32, 0.28)),
    )
    for k, (by, col) in enumerate(bottles):
        add_cyl(
            st,
            ctx.p(f"bot_{k}"),
            (x1 - 0.38, by, 0.94),
            0.042,
            0.20,
            ml.solid(f"bcol_{k}", col, roughness=0.22, specular=0.65),
        )
        add_cyl(st, ctx.p(f"cap_{k}"), (x1 - 0.38, by, 1.05), 0.022, 0.03, m_cab)
    add_model_prop(st, ml, ctx.p("b_cln"), "multi_cleaner_bottle", (x1 - 0.34, -0.45, 0.84), yaw=-25.0, scale=1.08)
    build_gondola_aisle(st, ml, ctx.p("b_sh"), x0 + 0.24, -1.25, 1, width=1.6, seed=12, mode="pharmacy")
    add_box(st, ctx.p("b_cab_nx"), (x0 + 0.34, 1.25, 0.40), (0.60, 1.45, 0.80), m_cab)
    add_box(st, ctx.p("b_top_nx"), (x0 + 0.34, 1.25, 0.82), (0.64, 1.48, 0.04), m_epoxy)
    build_monitor(st, ml, ctx.p("b_mon_nx"), (x0 + 0.34, 1.25, 0.84), 1, medical=True)
    build_indoor_lights(ctx, style="linear_lab", key_k=5600.0, fill_k=5900.0)
    return {"mats": mats, "whitepoint_k": 5550.0, "ambient": 0.00074}


def build_13_perception_lab(ctx: BuildCtx) -> dict[str, Any]:
    st, ml = ctx.stage, ctx.ml
    x0, x1, _, _, _ = _bounds(ctx)
    mats = _base_mats(
        ml,
        "Plaster002",
        (0.96, 0.96, 0.94),
        "Carpet001",
        (0.94, 0.94, 0.92),
        "ash_veneer",
        (0.98, 0.95, 0.90),
        ceil_f=None,
        ceil_t=(0.96, 0.96, 0.95),
        base_rgb=(0.78, 0.78, 0.78),
        leg_rgb=(0.22, 0.24, 0.26),
        floor_r=0.82,
    )
    m_dark = ml.solid("trip_dk", (0.16, 0.17, 0.19), metallic=0.55, roughness=0.38)
    build_framed_quad(st, ml, ctx.p("p_wb"), x1, -1, -0.52, 1.15, 1.38, 0.82, "whiteboard_lab")
    build_framed_quad(st, ml, ctx.p("p_cb"), x1, -1, 0.92, 1.12, 0.78, 0.58, "checkerboard_calib")
    for k, (dx, dy) in enumerate(((-0.18, -0.14), (0.18, -0.14), (0.0, 0.20))):
        add_cyl(
            st,
            ctx.p(f"tr_l_{k}"),
            (1.58 + dx * 0.5, 1.28 + dy * 0.5, 0.54),
            0.014,
            1.12,
            m_dark,
            rot_xyz=(dy * 45, -dx * 45, 0),
        )
    add_box(st, ctx.p("tr_cam"), (1.58, 1.28, 1.14), (0.12, 0.16, 0.10), m_dark)
    add_cyl(
        st,
        ctx.p("tr_lens"),
        (1.50, 1.28, 1.14),
        0.036,
        0.08,
        ml.solid("lens_m", (0.10, 0.12, 0.16), metallic=0.7, roughness=0.18),
        axis="X",
    )
    build_alu_robot_table(st, ml, ctx.p("p_cart"), 1.72, -0.45, sx=0.66, sy=1.55, h=0.68)
    build_bg_cobot_arm(
        st, ml, ctx.p("p_arm"), (1.72, -0.88, 0.68), yaw=-138.0, theme="white_cobalt", pose="inspect", scale=0.92
    )
    build_monitor(st, ml, ctx.p("p_mon"), (1.82, -0.15, 0.68), -1, width=0.50, height=0.30)
    build_bookshelf(st, ml, ctx.p("p_bk_nx"), x0 + 0.22, -1.25, 1, width=1.65, n_tiers=4, seed=13)
    build_bg_mobile_humanoid(st, ml, ctx.p("p_mh_nx"), (-2.60, 1.22, 0.0), yaw=-28.0)
    build_indoor_lights(ctx, style="linear_lab", key_k=5200.0, fill_k=5500.0)
    return {"mats": mats, "whitepoint_k": 5200.0, "ambient": 0.00078}


def build_14_medical_robot_bay(ctx: BuildCtx) -> dict[str, Any]:
    st, ml = ctx.stage, ctx.ml
    x0, x1, _, _, _ = _bounds(ctx)
    mats = _base_mats(
        ml,
        "PaintedPlaster017",
        (0.91, 0.95, 0.95),
        "Terrazzo004",
        (0.90, 0.93, 0.94),
        None,
        (0.60, 0.68, 0.70),
        ceil_f=None,
        ceil_t=(0.93, 0.96, 0.96),
        base_rgb=(0.62, 0.76, 0.78),
        leg_rgb=(0.78, 0.82, 0.84),
        leg_met=0.84,
        floor_r=0.34,
        desk_r=0.36,
    )
    m_aq = ml.solid("med_aq", (0.72, 0.86, 0.88), roughness=0.45)
    m_st = ml.solid("med_st", (0.84, 0.86, 0.88), metallic=0.88, roughness=0.20)
    for i, cy in enumerate((-1.45, 0.0, 1.45)):
        add_box(st, ctx.p(f"mpan_{i}"), (x1 - 0.02, cy, 1.25), (0.03, 1.22, 1.70), m_aq)
    build_alu_robot_table(st, ml, ctx.p("med_cart"), 1.72, 0.0, sx=0.68, sy=2.45, h=0.64, top_mat=m_st)
    build_bg_cobot_arm(
        st, ml, ctx.p("surg_1"), (1.72, -0.74, 0.64), yaw=-145.0, theme="medical_white", pose="reach", scale=0.92
    )
    build_bg_cobot_arm(
        st, ml, ctx.p("surg_2"), (1.72, 0.74, 0.64), yaw=145.0, theme="medical_white", pose="inspect", scale=0.92
    )
    build_monitor(st, ml, ctx.p("med_m1"), (1.84, 0.0, 0.64), -1, width=0.58, height=0.34, medical=True)
    build_alu_robot_table(st, ml, ctx.p("med_nx"), -2.85, 1.20, sx=0.64, sy=1.40, h=0.64, top_mat=m_st)
    build_bg_cobot_arm(
        st, ml, ctx.p("surg_nx"), (-2.85, 1.20, 0.64), yaw=-20.0, theme="medical_white", pose="reach", scale=0.92
    )
    build_gondola_aisle(st, ml, ctx.p("med_sh"), x0 + 0.24, -1.25, 1, width=1.6, seed=14, mode="pharmacy")
    build_indoor_lights(ctx, style="linear_lab", key_k=5600.0, fill_k=6000.0)
    return {"mats": mats, "whitepoint_k": 5550.0, "ambient": 0.00072}


# ==================== DOMAIN 3: OUTDOOR & SEMI-OUTDOOR (6) ====================
def build_15_rooftop_patio(ctx: BuildCtx) -> dict[str, Any]:
    st, ml = ctx.stage, ctx.ml
    x0, x1, _, _, _ = _bounds(ctx)
    mats = _base_mats(
        ml,
        "Concrete034",
        (0.94, 0.92, 0.88),
        "Tiles078",
        (0.98, 0.95, 0.90),
        "Wood048",
        (0.98, 0.90, 0.76),
        ceil_f=None,
        base_rgb=(0.82, 0.80, 0.76),
        leg_rgb=(0.20, 0.20, 0.22),
        floor_r=0.58,
        floor_tile=1.5,
    )
    build_outdoor_sky_enclosure(ctx, sky_key="sky_clear", sun_rot=(-44.0, 28.0, 0.0), sun_kelvin=5350.0, sun_int=1450.0)
    m_para = ml.world("para_st", folder="Plaster003", tint=(0.95, 0.92, 0.87), roughness=0.80, tile_m=1.6, bump=0.22)
    m_cap = ml.world("para_cap", folder="Marble014", tint=(0.97, 0.95, 0.90), roughness=0.52, tile_m=1.0, bump=0.18)
    m_cedar = ml.world("perg_ced", folder="Wood048", tint=(0.94, 0.80, 0.64), roughness=0.56, tile_m=1.2, bump=0.26)
    m_b1, m_b2 = (
        ml.solid("skyline_b", (0.84, 0.87, 0.90), roughness=0.68),
        ml.solid("skyline_b2", (0.76, 0.81, 0.86), roughness=0.68),
    )
    m_win = ml.solid("skyline_w", (0.44, 0.56, 0.68), metallic=0.45, roughness=0.25)
    add_box(st, ctx.p("para_px"), (x1 - 0.22, 0.0, 0.30), (0.28, 5.8, 0.60), m_para)
    add_box(st, ctx.p("pcap_px"), (x1 - 0.22, 0.0, 0.615), (0.34, 5.84, 0.035), m_cap)
    add_box(st, ctx.p("para_nx"), (x0 + 0.22, 0.0, 0.28), (0.28, 5.8, 0.56), m_para)
    add_box(st, ctx.p("pcap_nx"), (x0 + 0.22, 0.0, 0.575), (0.34, 5.84, 0.035), m_cap)
    for i, (by, bw, bh, mt) in enumerate(
        ((-1.55, 0.68, 1.18, m_b1), (-0.78, 0.52, 0.98, m_b2), (0.95, 0.64, 1.12, m_b1), (1.72, 0.58, 1.30, m_b2))
    ):
        add_box(st, ctx.p(f"skyb_{i}"), (x1 - 0.04, by, bh / 2), (0.04, bw, bh), mt)
        for wz in (0.76, 0.92, 1.08):
            if wz < bh - 0.06:
                add_box(st, ctx.p(f"skyw_{i}_{int(wz * 100)}"), (x1 - 0.064, by, wz), (0.01, bw - 0.08, 0.065), m_win)
    for k, (px, py) in enumerate(((x1 - 0.38, -2.05), (x1 - 0.38, 2.05), (x0 + 0.38, -2.05), (x0 + 0.38, 2.05))):
        add_box(st, ctx.p(f"perg_p_{k}"), (px, py, 1.30), (0.14, 0.14, 2.60), m_cedar)
    for j in range(11):
        add_box(
            st,
            ctx.p(f"perg_b_{j:02d}"),
            (x0 + 0.45 + j * ((x1 - x0 - 0.90) / 10), 0.0, 2.52),
            (0.08, 4.4, 0.14),
            m_cedar,
        )
    add_plant_prop(st, ml, ctx.p("rp_pl1"), (x1 - 0.58, -1.35, 0.0), yaw=25.0, scale=1.18)
    add_plant_prop(st, ml, ctx.p("rp_pl2"), (x1 - 0.58, 1.38, 0.0), yaw=-40.0, scale=1.12)
    add_model_prop(st, ml, ctx.p("rp_pot1"), "planter_pot_clay", (x1 - 0.22, -0.45, 0.633), yaw=15.0, scale=0.88)
    add_plant_prop(st, ml, ctx.p("rp_pl3"), (x0 + 0.58, 1.45, 0.0), yaw=-20.0, scale=1.22)
    add_plant_prop(st, ml, ctx.p("rp_pl4"), (x0 + 0.58, -1.45, 0.0), yaw=45.0, scale=1.15)
    return {"mats": mats, "whitepoint_k": 5450.0, "ambient": 0.00086, "outdoor": True}


def build_16_glass_greenhouse(ctx: BuildCtx) -> dict[str, Any]:
    st, ml = ctx.stage, ctx.ml
    x0, x1, _, _, _ = _bounds(ctx)
    mats = _base_mats(
        ml,
        "Plaster002",
        (0.96, 0.96, 0.94),
        "Terrazzo005",
        (0.96, 0.94, 0.90),
        "Planks021",
        (0.98, 0.90, 0.76),
        ceil_f=None,
        base_rgb=(0.20, 0.28, 0.22),
        leg_rgb=(0.16, 0.26, 0.20),
        floor_r=0.62,
    )
    build_outdoor_sky_enclosure(
        ctx, sky_key="sky_bright_garden", sun_rot=(-48.0, 22.0, 0.0), sun_kelvin=5500.0, sun_int=1400.0
    )
    m_gh = ml.solid("gh_iron", (0.16, 0.25, 0.20), metallic=0.65, roughness=0.38)
    m_wood = ml.world("gh_wd", folder="Planks021", tint=(0.94, 0.84, 0.68), roughness=0.64, tile_m=1.1, bump=0.28)
    m_brick = ml.world("gh_brk", folder="Bricks075A", tint=(0.96, 0.88, 0.80), roughness=0.80, tile_m=1.1, bump=0.34)
    add_box(st, ctx.p("knee_px"), (x1 - 0.14, 0.0, 0.24), (0.20, 5.8, 0.48), m_brick)
    add_box(st, ctx.p("knee_nx"), (x0 + 0.14, 0.0, 0.24), (0.20, 5.8, 0.48), m_brick)
    build_hedge_row(st, ml, ctx.p("hdg_px"), x1, -1, -2.5, 2.5, h=0.62)
    for i in range(7):
        yy = -2.4 + i * 0.80
        add_box(st, ctx.p(f"gh_vpx_{i}"), (x1 - 0.14, yy, 1.45), (0.045, 0.045, 2.2), m_gh)
        add_box(st, ctx.p(f"gh_vnx_{i}"), (x0 + 0.14, yy, 1.45), (0.045, 0.045, 2.2), m_gh)
    add_box(st, ctx.p("gh_hpx"), (x1 - 0.14, 0.0, 1.25), (0.04, 5.6, 0.036), m_gh)
    add_box(st, ctx.p("gh_hnx"), (x0 + 0.14, 0.0, 1.25), (0.04, 5.6, 0.036), m_gh)
    add_box(st, ctx.p("pb_px"), (x1 - 0.56, 0.0, 0.68), (0.58, 3.2, 0.045), m_wood)
    for k, ly in enumerate((-1.45, 0.0, 1.45)):
        add_box(st, ctx.p(f"pbl_{k}"), (x1 - 0.56, ly, 0.34), (0.52, 0.06, 0.68), m_wood)
    for k, (py, sc) in enumerate(((-1.05, 0.92), (-0.42, 0.82), (0.35, 0.96), (0.98, 0.86))):
        add_model_prop(st, ml, ctx.p(f"gh_pot_{k}"), "planter_pot_clay", (x1 - 0.54, py, 0.703), yaw=k * 35.0, scale=sc)
    add_plant_prop(st, ml, ctx.p("gh_pl1"), (x1 - 0.56, -1.48, 0.703), yaw=20.0, scale=0.72)
    add_plant_prop(st, ml, ctx.p("gh_pl2"), (x1 - 0.56, 1.42, 0.703), yaw=-35.0, scale=0.76)
    add_plant_prop(st, ml, ctx.p("gh_pl3"), (x1 - 0.54, -0.05, 0.703), yaw=60.0, scale=0.68)
    add_plant_prop(st, ml, ctx.p("gh_pl_nx1"), (x0 + 0.62, 1.38, 0.0), yaw=-25.0, scale=1.22)
    add_plant_prop(st, ml, ctx.p("gh_pl_nx2"), (x0 + 0.62, -1.38, 0.0), yaw=30.0, scale=1.18)
    add_model_prop(st, ml, ctx.p("gh_pot_nx"), "planter_pot_clay", (x0 + 0.72, -0.82, 0.0), yaw=10.0, scale=1.25)
    return {"mats": mats, "whitepoint_k": 5500.0, "ambient": 0.00086, "outdoor": True}


def build_17_loading_dock(ctx: BuildCtx) -> dict[str, Any]:
    st, ml = ctx.stage, ctx.ml
    x0, x1, _, _, _ = _bounds(ctx)
    mats = _base_mats(
        ml,
        "Concrete034",
        (0.92, 0.92, 0.90),
        "Concrete034",
        (0.86, 0.87, 0.87),
        "Chipboard004",
        (0.94, 0.86, 0.72),
        ceil_f=None,
        base_rgb=(0.86, 0.66, 0.14),
        leg_rgb=(0.24, 0.26, 0.28),
        floor_r=0.64,
    )
    build_outdoor_sky_enclosure(
        ctx, sky_key="sky_industrial", sun_rot=(-38.0, 32.0, 0.0), sun_kelvin=5450.0, sun_int=1150.0
    )
    m_conc = ml.world("dk_conc", folder="Concrete034", tint=(0.90, 0.90, 0.88), roughness=0.78, tile_m=1.8, bump=0.26)
    m_yel = ml.solid("dk_bol", (0.90, 0.68, 0.12), metallic=0.25, roughness=0.38)
    m_blk = ml.solid("dk_blk", (0.16, 0.17, 0.19), roughness=0.55)
    m_pal = ml.world("dk_pal", folder="Planks021", tint=(0.88, 0.78, 0.62), roughness=0.76, tile_m=0.8, bump=0.28)
    m_box = ml.world("dk_bx", folder="Chipboard004", tint=(0.86, 0.74, 0.56), roughness=0.84, tile_m=0.6, bump=0.18)
    for yy in (-1.95, 1.95):
        tag = int(yy + 5)
        add_box(st, ctx.p(f"col_px_{tag}"), (x1 - 0.26, yy, 1.35), (0.48, 0.52, 2.70), m_conc)
        add_box(st, ctx.p(f"col_nx_{tag}"), (x0 + 0.26, yy, 1.35), (0.48, 0.52, 2.70), m_conc)
    add_box(st, ctx.p("hdr_px"), (x1 - 0.26, 0.0, 2.42), (0.46, 4.4, 0.52), m_conc)
    build_hazard_tape(st, ml, ctx.p("dk_hz"), x1 - 0.56, -1.7, 1.7, width=0.11)
    for k, (bx, by) in enumerate(((x1 - 0.62, -1.52), (x1 - 0.62, 1.52), (x0 + 0.62, -1.52), (x0 + 0.62, 1.52))):
        add_cyl(st, ctx.p(f"bol_{k}"), (bx, by, 0.48), 0.068, 0.96, m_yel)
        add_cyl(st, ctx.p(f"bolb_{k}"), (bx, by, 0.78), 0.071, 0.12, m_blk)
    for k, (px, py) in enumerate(((1.68, -0.92), (1.72, 0.95), (-2.65, -1.15), (-2.65, 1.18))):
        add_box(st, ctx.p(f"pal_{k}"), (px, py, 0.06), (0.76, 0.86, 0.12), m_pal)
        add_box(st, ctx.p(f"crt1_{k}"), (px, py - 0.16, 0.30), (0.44, 0.42, 0.36), m_box)
        add_box(st, ctx.p(f"crt2_{k}"), (px, py + 0.22, 0.26), (0.42, 0.34, 0.28), m_box)
    return {"mats": mats, "whitepoint_k": 5450.0, "ambient": 0.00088, "outdoor": True}


def build_18_farmers_market(ctx: BuildCtx) -> dict[str, Any]:
    st, ml = ctx.stage, ctx.ml
    x0, x1, _, _, _ = _bounds(ctx)
    mats = _base_mats(
        ml,
        "Plaster003",
        (0.96, 0.92, 0.86),
        "Tiles078",
        (0.96, 0.92, 0.86),
        "Planks021",
        (0.98, 0.90, 0.76),
        ceil_f=None,
        base_rgb=(0.56, 0.42, 0.28),
        leg_rgb=(0.36, 0.26, 0.18),
        leg_met=0.1,
        floor_r=0.66,
    )
    build_outdoor_sky_enclosure(ctx, sky_key="sky_clear", sun_rot=(-40.0, 26.0, 0.0), sun_kelvin=5100.0, sun_int=1050.0)
    m_timb = ml.world("mk_timb", folder="Wood048", tint=(0.90, 0.76, 0.58), roughness=0.62, tile_m=1.1, bump=0.28)
    m_crate = ml.world("mk_crt", folder="Planks021", tint=(0.94, 0.82, 0.64), roughness=0.72, tile_m=0.8, bump=0.28)
    m_awn = ml.uv_image("mk_awn", ml.proc["awning_terracotta"], roughness=0.82, tile_uv=(4.0, 1.0))
    for k, (px, py) in enumerate(((x1 - 0.34, -1.85), (x1 - 0.34, 1.85), (x0 + 0.34, -1.85), (x0 + 0.34, 1.85))):
        add_box(st, ctx.p(f"mk_p_{k}"), (px, py, 1.25), (0.15, 0.15, 2.50), m_timb)
    can_pts = [(x1 - 0.45, -2.1, 2.20), (x1 - 0.45, 2.1, 2.20), (x1 - 0.05, 2.1, 2.55), (x1 - 0.05, -2.1, 2.55)]
    add_uv_quad(st, ctx.p("mk_can"), can_pts, m_awn, 4.0, 1.0)
    build_hedge_row(st, ml, ctx.p("mk_hpx"), x1, -1, -2.4, 2.4, h=0.58)
    add_box(st, ctx.p("mk_st"), (x1 - 0.65, 0.0, 0.34), (0.58, 3.0, 0.68), m_timb)
    produce_cols = ((0.82, 0.22, 0.16), (0.90, 0.68, 0.18), (0.32, 0.58, 0.24), (0.86, 0.44, 0.14), (0.72, 0.24, 0.28))
    for i, cy in enumerate((-1.10, -0.55, 0.0, 0.55, 1.10)):
        add_box(st, ctx.p(f"cr_{i}"), (x1 - 0.65, cy, 0.78), (0.42, 0.46, 0.20), m_crate)
        pm = ml.solid(f"prod_{i}", produce_cols[i], roughness=0.45)
        for j, (dx, dy) in enumerate(((-0.08, -0.09), (0.08, -0.08), (-0.07, 0.09), (0.09, 0.08), (0.0, 0.0))):
            add_sphere(st, ctx.p(f"fr_{i}_{j}"), (x1 - 0.65 + dx, cy + dy, 0.89), 0.068, pm)
    add_plant_prop(st, ml, ctx.p("mk_pl1"), (x0 + 0.62, 1.42, 0.0), yaw=-20.0, scale=1.15)
    add_box(st, ctx.p("mk_st_nx"), (x0 + 0.62, -1.25, 0.36), (0.54, 1.35, 0.72), m_crate)
    return {"mats": mats, "whitepoint_k": 5250.0, "ambient": 0.00086, "outdoor": True}


def build_19_agri_packing_barn(ctx: BuildCtx) -> dict[str, Any]:
    st, ml = ctx.stage, ctx.ml
    x0, x1, _, _, _ = _bounds(ctx)
    mats = _base_mats(
        ml,
        "Planks023A",
        (0.94, 0.86, 0.74),
        "concrete_floor_02",
        (0.92, 0.90, 0.86),
        "Planks021",
        (0.96, 0.86, 0.72),
        ceil_f=None,
        base_rgb=(0.44, 0.34, 0.24),
        leg_rgb=(0.34, 0.26, 0.18),
        leg_met=0.1,
        floor_r=0.68,
    )
    build_outdoor_sky_enclosure(
        ctx, sky_key="sky_bright_garden", sun_rot=(-36.0, 30.0, 0.0), sun_kelvin=5100.0, sun_int=1080.0
    )
    m_barn = ml.world("barn_tm", folder="Wood049", tint=(0.86, 0.72, 0.56), roughness=0.68, tile_m=1.2, bump=0.30)
    m_crate = ml.world("barn_cr", folder="Planks021", tint=(0.94, 0.84, 0.68), roughness=0.72, tile_m=0.8, bump=0.28)
    m_bin = ml.solid("barn_grn", (0.24, 0.48, 0.28), roughness=0.46)
    for k, (px, py) in enumerate(((x1 - 0.28, -1.65), (x1 - 0.28, 1.65), (x0 + 0.28, -1.65), (x0 + 0.28, 1.65))):
        add_box(st, ctx.p(f"bp_{k}"), (px, py, 1.30), (0.18, 0.18, 2.60), m_barn)
    add_box(st, ctx.p("b_hdr"), (x1 - 0.28, 0.0, 2.38), (0.18, 4.2, 0.22), m_barn)
    build_hedge_row(st, ml, ctx.p("b_hdg"), x1, -1, -2.5, 2.5, h=0.64)
    for i, (py, n_stk) in enumerate(((-1.12, 2), (-0.52, 1), (0.62, 2), (1.18, 1))):
        for s in range(n_stk):
            mt = m_crate if (i + s) % 2 == 0 else m_bin
            add_box(st, ctx.p(f"hc_{i}_{s}"), (x1 - 0.62, py, 0.18 + s * 0.36), (0.48, 0.52, 0.34), mt)
    for i, py in enumerate((-1.25, 1.25)):
        add_box(st, ctx.p(f"hc_nx1_{i}"), (x0 + 0.65, py, 0.18), (0.50, 0.54, 0.34), m_crate)
        add_box(st, ctx.p(f"hc_nx2_{i}"), (x0 + 0.65, py, 0.54), (0.48, 0.52, 0.34), m_bin)
    return {"mats": mats, "whitepoint_k": 5250.0, "ambient": 0.00086, "outdoor": True}


def build_20_cafe_terrace(ctx: BuildCtx) -> dict[str, Any]:
    st, ml = ctx.stage, ctx.ml
    x0, x1, _, _, _ = _bounds(ctx)
    mats = _base_mats(
        ml,
        "Plaster003",
        (0.96, 0.92, 0.85),
        "Tiles078",
        (0.96, 0.92, 0.86),
        "Wood048",
        (0.98, 0.88, 0.74),
        ceil_f=None,
        base_rgb=(0.68, 0.56, 0.44),
        leg_rgb=(0.18, 0.18, 0.19),
        floor_r=0.58,
    )
    build_outdoor_sky_enclosure(
        ctx, sky_key="sky_golden", sun_rot=(-34.0, 34.0, 0.0), sun_kelvin=4600.0, sun_int=1050.0
    )
    m_cedar = ml.world("ter_ced", folder="Wood058", tint=(0.96, 0.82, 0.66), roughness=0.54, tile_m=1.0, bump=0.26)
    m_stone = ml.world("ter_st", folder="Marble014", tint=(0.96, 0.94, 0.89), roughness=0.50, tile_m=1.0, bump=0.18)
    m_blk = ml.solid("ter_blk", (0.16, 0.17, 0.18), metallic=0.55, roughness=0.38)
    for i in range(6):
        zz = 0.10 + i * 0.12
        add_box(st, ctx.p(f"sl_px_{i}"), (x1 - 0.16, 0.0, zz), (0.032, 5.4, 0.092), m_cedar)
        add_box(st, ctx.p(f"sl_nx_{i}"), (x0 + 0.16, 0.0, zz), (0.032, 5.4, 0.092), m_cedar)
    for k, py in enumerate((-2.0, -0.68, 0.68, 2.0)):
        add_box(st, ctx.p(f"fp_px_{k}"), (x1 - 0.18, py, 0.42), (0.06, 0.06, 0.84), m_blk)
    add_box(st, ctx.p("t_bench"), (x1 - 0.46, 0.0, 0.28), (0.44, 1.95, 0.56), m_stone)
    add_model_prop(
        st,
        ml,
        ctx.p("t_jug"),
        "jug_01",
        (x1 - 0.46, 0.52, 0.56),
        yaw=-35.0,
        scale=1.18,
        mat=ml.solid("t_cer", (0.94, 0.90, 0.84), roughness=0.34),
    )
    add_model_prop(st, ml, ctx.p("t_pot"), "planter_pot_clay", (x1 - 0.46, -0.52, 0.56), yaw=20.0, scale=0.88)
    add_plant_prop(st, ml, ctx.p("t_pl1"), (x1 - 0.54, -1.42, 0.0), yaw=25.0, scale=1.18)
    add_plant_prop(st, ml, ctx.p("t_pl2"), (x1 - 0.54, 1.42, 0.0), yaw=-35.0, scale=1.15)
    add_plant_prop(st, ml, ctx.p("t_pl3"), (x0 + 0.58, 1.38, 0.0), yaw=-25.0, scale=1.18)
    add_plant_prop(st, ml, ctx.p("t_pl4"), (x0 + 0.58, -1.38, 0.0), yaw=35.0, scale=1.14)
    return {"mats": mats, "whitepoint_k": 4950.0, "ambient": 0.00084, "outdoor": True}


# ==================== DOMAIN 4: HOME & DOMESTIC (8) ====================
def build_21_sage_kitchen(ctx: BuildCtx) -> dict[str, Any]:
    st, ml = ctx.stage, ctx.ml
    x0, x1, _, _, _ = _bounds(ctx)
    mats = _base_mats(
        ml,
        "Plaster003",
        (0.96, 0.92, 0.85),
        "WoodFloor040",
        (0.98, 0.94, 0.88),
        "Wood049",
        (0.95, 0.82, 0.68),
        base_rgb=(0.88, 0.84, 0.76),
        leg_rgb=(0.18, 0.18, 0.19),
    )
    m_cab = ml.solid("sk_cab", (0.60, 0.64, 0.57), roughness=0.56)
    m_gap = ml.solid("sk_gap", (0.24, 0.25, 0.22), roughness=0.80)
    m_trav = ml.world("sk_tr", folder="Marble014", tint=(0.98, 0.96, 0.91), roughness=0.38, tile_m=0.9, bump=0.22)
    m_tile = ml.world("sk_tl", folder="Tiles036", tint=(0.98, 0.96, 0.92), roughness=0.30, tile_m=0.72, bump=0.32)
    m_brass = ml.solid("sk_br", (0.74, 0.60, 0.36), metallic=0.84, roughness=0.28)
    m_oak = ml.world("sk_ok", folder="oak_veneer_01", tint=(0.96, 0.88, 0.76), roughness=0.46, tile_m=1.1, bump=0.28)
    add_box(st, ctx.p("cab"), (x1 - 0.30, 0.0, 0.44), (0.58, 3.60, 0.88), m_cab)
    add_box(st, ctx.p("toe"), (x1 - 0.56, 0.0, 0.045), (0.06, 3.60, 0.09), m_gap)
    for i in range(6):
        dy = -1.50 + i * 0.60
        add_box(st, ctx.p(f"sm_{i}"), (x1 - 0.594, dy - 0.30, 0.48), (0.008, 0.008, 0.76), m_gap)
        add_cyl(st, ctx.p(f"pl_{i}"), (x1 - 0.606, dy + 0.18, 0.72), 0.008, 0.14, m_brass)
    add_box(st, ctx.p("cnt"), (x1 - 0.31, 0.0, 0.902), (0.62, 3.64, 0.044), m_trav)
    add_box(st, ctx.p("bsp"), (x1 - 0.015, 0.0, 1.32), (0.025, 3.64, 0.80), m_tile)
    add_box(st, ctx.p("shf"), (x1 - 0.14, 0.0, 1.34), (0.24, 2.20, 0.036), m_oak)
    add_model_prop(
        st,
        ml,
        ctx.p("jug"),
        "jug_01",
        (x1 - 0.32, 0.82, 0.924),
        yaw=-40.0,
        scale=1.15,
        mat=ml.solid("sk_cer", (0.94, 0.91, 0.85), roughness=0.34),
    )
    add_model_prop(st, ml, ctx.p("cut"), "wooden_cutting_board", (x1 - 0.32, -0.42, 0.924), yaw=12.0, scale=0.95)
    add_plant_prop(st, ml, ctx.p("plnt"), (x1 - 0.34, -1.48, 0.924), yaw=20.0, scale=0.68)
    add_box(st, ctx.p("sb"), (x0 + 0.28, -0.35, 0.41), (0.46, 1.85, 0.72), m_cab)
    add_box(st, ctx.p("sbt"), (x0 + 0.28, -0.35, 0.785), (0.48, 1.88, 0.032), m_trav)
    add_plant_prop(st, ml, ctx.p("dp"), (x0 + 0.42, 1.40, 0.0), yaw=-35.0, scale=1.15)
    build_indoor_lights(ctx, style="nordic", key_k=4750.0, fill_k=5600.0, key_w=340.0, sky_w=82.0)
    return {"mats": mats, "whitepoint_k": 5050.0, "ambient": 0.00080}


def build_22_marble_kitchen(ctx: BuildCtx) -> dict[str, Any]:
    st, ml = ctx.stage, ctx.ml
    x0, x1, _, _, _ = _bounds(ctx)
    mats = _base_mats(
        ml,
        "Plaster002",
        (0.97, 0.96, 0.94),
        "herringbone_parquet",
        (0.98, 0.95, 0.90),
        "Marble012",
        (0.98, 0.98, 0.98),
        base_rgb=(0.90, 0.89, 0.86),
        leg_rgb=(0.14, 0.14, 0.15),
        floor_r=0.40,
        desk_r=0.28,
    )
    m_wal = ml.world("mk_wal", folder="Wood049", tint=(0.76, 0.62, 0.50), roughness=0.44, tile_m=1.1, bump=0.28)
    m_marb = ml.world("mk_mb", folder="Marble012", tint=(0.98, 0.98, 0.98), roughness=0.28, tile_m=1.1, bump=0.16)
    m_st = ml.solid("mk_st", (0.80, 0.82, 0.85), metallic=0.86, roughness=0.22)
    m_gap = ml.solid("mk_gp", (0.16, 0.14, 0.12), roughness=0.78)
    add_box(st, ctx.p("cab"), (x1 - 0.30, 0.0, 0.44), (0.58, 3.60, 0.88), m_wal)
    for i in range(6):
        dy = -1.50 + i * 0.60
        add_box(st, ctx.p(f"sm_{i}"), (x1 - 0.594, dy - 0.30, 0.48), (0.008, 0.008, 0.78), m_gap)
        add_box(st, ctx.p(f"mk_pull_{i}"), (x1 - 0.606, dy, 0.79), (0.014, 0.18, 0.014), m_st)
    add_box(st, ctx.p("cnt"), (x1 - 0.31, 0.0, 0.902), (0.62, 3.64, 0.044), m_marb)
    add_box(st, ctx.p("bsp"), (x1 - 0.015, 0.0, 1.38), (0.024, 3.64, 0.92), m_marb)
    add_cyl(st, ctx.p("rail"), (x1 - 0.055, 0.0, 1.24), 0.010, 2.20, m_st, axis="Y")
    add_model_prop(
        st,
        ml,
        ctx.p("jug"),
        "jug_01",
        (x1 - 0.32, -0.78, 0.924),
        yaw=30.0,
        scale=1.15,
        mat=ml.solid("mk_c", (0.20, 0.22, 0.24), roughness=0.32),
    )
    add_model_prop(st, ml, ctx.p("cut"), "wooden_cutting_board", (x1 - 0.32, 0.46, 0.924), yaw=-10.0, scale=0.98)
    add_plant_prop(st, ml, ctx.p("pl_px"), (x1 - 0.36, 1.48, 0.924), yaw=-25.0, scale=0.68)
    add_box(st, ctx.p("sb_nx"), (x0 + 0.28, 0.95, 0.42), (0.46, 1.75, 0.76), m_wal)
    add_box(st, ctx.p("sbt_nx"), (x0 + 0.28, 0.95, 0.815), (0.48, 1.78, 0.034), m_marb)
    add_plant_prop(st, ml, ctx.p("pl_nx"), (x0 + 0.42, -1.38, 0.0), yaw=25.0, scale=1.15)
    build_indoor_lights(ctx, style="nordic", key_k=5100.0, fill_k=5500.0, key_w=320.0, sky_w=80.0, key_side="ny")
    return {"mats": mats, "whitepoint_k": 5150.0, "ambient": 0.00078}


def build_23_family_living(ctx: BuildCtx) -> dict[str, Any]:
    st, ml = ctx.stage, ctx.ml
    x0, x1, _, y1, _ = _bounds(ctx)
    mats = _base_mats(
        ml,
        "Plaster003",
        (0.96, 0.93, 0.88),
        "WoodFloor044",
        (0.98, 0.94, 0.88),
        "cherry_veneer",
        (0.98, 0.92, 0.84),
        base_rgb=(0.90, 0.87, 0.82),
        leg_rgb=(0.24, 0.20, 0.16),
        leg_met=0.2,
    )
    m_rug = ml.world("lv_rug", folder="Carpet014", tint=(0.96, 0.94, 0.89), roughness=0.90, tile_m=1.4, bump=0.28)
    m_wal = ml.world("lv_wal", folder="Wood049", tint=(0.86, 0.72, 0.56), roughness=0.46, tile_m=1.0, bump=0.26)
    m_brass = ml.solid("lv_br", (0.76, 0.62, 0.36), metallic=0.84, roughness=0.28)
    build_rug(st, ctx.p("rug_px"), 1.38, 0.0, 1.25, 2.95, m_rug)
    build_rug(st, ctx.p("rug_nx"), -2.35, 0.0, 1.55, 3.10, m_rug)
    add_box(st, ctx.p("cred"), (x1 - 0.28, 0.0, 0.40), (0.44, 2.25, 0.44), m_wal)
    for k, (lx, ly) in enumerate(((x1 - 0.14, -0.96), (x1 - 0.42, -0.96), (x1 - 0.14, 0.96), (x1 - 0.42, 0.96))):
        add_cyl(st, ctx.p(f"cl_{k}"), (lx, ly, 0.09), 0.015, 0.18, m_brass)
    add_model_prop(
        st,
        ml,
        ctx.p("lv_j"),
        "jug_01",
        (x1 - 0.28, -0.68, 0.62),
        yaw=25.0,
        scale=1.18,
        mat=ml.solid("lv_c", (0.94, 0.90, 0.84), roughness=0.34),
    )
    add_model_prop(st, ml, ctx.p("lv_p"), "planter_pot_clay", (x1 - 0.28, 0.64, 0.62), yaw=-15.0, scale=0.82)
    build_framed_quad(st, ml, ctx.p("art1"), x1, -1, -0.45, 1.12, 0.56, 0.72, "art_bauhaus_warm")
    build_framed_quad(st, ml, ctx.p("art2"), x1, -1, 0.45, 1.12, 0.56, 0.72, "art_botanical_sage")
    add_plant_prop(st, ml, ctx.p("lv_pl1"), (x1 - 0.44, -1.56, 0.0), yaw=30.0, scale=1.18)
    m_sofa = ml.world("lv_sof", folder="Fabric036", tint=(0.86, 0.82, 0.74), roughness=0.88, tile_m=0.7, bump=0.25)
    add_box(st, ctx.p("sof_s"), (x0 + 0.48, -1.15, 0.26), (0.78, 1.65, 0.36), m_sofa)
    add_box(st, ctx.p("sof_b"), (x0 + 0.16, -1.15, 0.60), (0.18, 1.65, 0.48), m_sofa)
    build_bookshelf(st, ml, ctx.p("lv_bk"), x0 + 0.22, 1.25, 1, width=1.45, n_tiers=4, wood_mat=m_wal, seed=23)
    build_window_wall(st, ml, ctx.p("lv_win"), "Y", y1, -1, span=2.8, z0=0.50, z1=2.25)
    build_indoor_lights(ctx, style="nordic", key_k=4400.0, fill_k=5400.0, key_w=340.0, sky_w=78.0)
    return {"mats": mats, "whitepoint_k": 4800.0, "ambient": 0.00080}


def build_24_laundry_utility(ctx: BuildCtx) -> dict[str, Any]:
    st, ml = ctx.stage, ctx.ml
    x0, x1, _, _, _ = _bounds(ctx)
    mats = _base_mats(
        ml,
        "Tiles002",
        (0.96, 0.97, 0.97),
        "Tiles040",
        (0.94, 0.95, 0.96),
        "oak_veneer_01",
        (0.98, 0.94, 0.86),
        base_rgb=(0.86, 0.88, 0.89),
        leg_rgb=(0.90, 0.91, 0.92),
        leg_met=0.25,
        wall_r=0.34,
        wall_tile=0.85,
        floor_r=0.36,
    )
    build_laundry_appliances(st, ml, ctx.p("lnd_px"), x1, -1, cy=-0.28)
    m_bsk = ml.world("lnd_bsk", folder="Carpet016", tint=(0.94, 0.90, 0.82), roughness=0.88, tile_m=0.45, bump=0.28)
    add_smooth_cyl(st, ctx.p("hamp"), (x1 - 0.42, -1.42, 0.28), 0.23, 0.56, m_bsk, segs=32)
    build_gondola_aisle(st, ml, ctx.p("lnd_sh"), x0 + 0.24, 1.25, 1, width=1.6, seed=24, mode="pantry")
    add_smooth_cyl(st, ctx.p("hamp_nx"), (x0 + 0.52, -1.25, 0.28), 0.25, 0.56, m_bsk, segs=32)
    add_plant_prop(st, ml, ctx.p("lnd_pl"), (x0 + 0.48, -1.78, 0.0), yaw=20.0, scale=0.95)
    build_indoor_lights(ctx, style="linear_lab", key_k=5200.0, fill_k=5500.0)
    return {"mats": mats, "whitepoint_k": 5250.0, "ambient": 0.00078}


def build_25_oak_library(ctx: BuildCtx) -> dict[str, Any]:
    st, ml = ctx.stage, ctx.ml
    x0, x1, _, _, _ = _bounds(ctx)
    mats = _base_mats(
        ml,
        "Plaster003",
        (0.94, 0.90, 0.84),
        "WoodFloor034",
        (0.96, 0.90, 0.82),
        "cherry_veneer",
        (0.96, 0.88, 0.78),
        base_rgb=(0.46, 0.34, 0.24),
        leg_rgb=(0.24, 0.18, 0.14),
        leg_met=0.2,
    )
    m_oak = ml.world("lib_oak", folder="oak_veneer_01", tint=(0.94, 0.84, 0.70), roughness=0.46, tile_m=1.0, bump=0.26)
    m_rug = ml.world("lib_rug", folder="Carpet016", tint=(0.94, 0.89, 0.80), roughness=0.90, tile_m=1.3, bump=0.28)
    build_rug(st, ctx.p("lrug_px"), 1.35, 0.0, 1.25, 3.1, m_rug)
    build_rug(st, ctx.p("lrug_nx"), -2.35, 0.0, 1.55, 3.1, m_rug)
    build_bookshelf(st, ml, ctx.p("bk_px1"), x1 - 0.20, -0.95, -1, width=1.80, n_tiers=5, wood_mat=m_oak, seed=25)
    build_bookshelf(st, ml, ctx.p("bk_px2"), x1 - 0.20, 0.95, -1, width=1.80, n_tiers=5, wood_mat=m_oak, seed=125)
    build_bookshelf(st, ml, ctx.p("bk_nx1"), x0 + 0.20, -1.15, 1, width=1.80, n_tiers=5, wood_mat=m_oak, seed=225)
    build_bookshelf(st, ml, ctx.p("bk_nx2"), x0 + 0.20, 1.15, 1, width=1.80, n_tiers=5, wood_mat=m_oak, seed=325)
    build_indoor_lights(ctx, style="nordic", key_k=4100.0, fill_k=5000.0, key_w=340.0, sky_w=82.0)
    return {"mats": mats, "whitepoint_k": 4650.0, "ambient": 0.00084}


def build_26_japandi_tatami(ctx: BuildCtx) -> dict[str, Any]:
    st, ml = ctx.stage, ctx.ml
    x0, x1, _, _, _ = _bounds(ctx)
    mats = _base_mats(
        ml,
        "Plaster003",
        (0.95, 0.92, 0.85),
        "Tatami001",
        (0.98, 0.96, 0.88),
        "bamboo_veneer",
        (0.98, 0.94, 0.84),
        base_rgb=(0.30, 0.25, 0.20),
        leg_rgb=(0.24, 0.20, 0.16),
        leg_met=0.1,
        floor_r=0.76,
        floor_tile=1.4,
    )
    m_hinoki = ml.world("jp_hin", folder="Planks021", tint=(0.98, 0.92, 0.78), roughness=0.48, tile_m=1.0, bump=0.22)
    m_heri = ml.solid("jp_heri", (0.18, 0.22, 0.19), roughness=0.84)
    for k, xx in enumerate((0.95, 1.85, -1.75, -2.75)):
        add_box(st, ctx.p(f"heri_x_{k}"), (xx, 0.0, 0.009), (0.04, 5.8, 0.006), m_heri)
    for k, yy in enumerate((-1.4, 0.0, 1.4)):
        add_box(st, ctx.p(f"heri_y_{k}"), (-0.7, yy, 0.009), (5.8, 0.04, 0.006), m_heri)
    build_shoji_wall(st, ml, ctx.p("shoji_px"), x1, -1, width=4.4, h=2.45)
    build_shoji_wall(st, ml, ctx.p("shoji_nx"), x0, 1, width=4.4, h=2.45)
    add_box(st, ctx.p("tok_px"), (x1 - 0.30, 0.0, 0.22), (0.44, 1.95, 0.06), m_hinoki)
    add_box(st, ctx.p("tok_l1"), (x1 - 0.30, -0.82, 0.10), (0.40, 0.06, 0.20), m_hinoki)
    add_box(st, ctx.p("tok_l2"), (x1 - 0.30, 0.82, 0.10), (0.40, 0.06, 0.20), m_hinoki)
    add_model_prop(
        st,
        ml,
        ctx.p("jp_jug"),
        "jug_01",
        (x1 - 0.30, 0.45, 0.25),
        yaw=-40.0,
        scale=1.18,
        mat=ml.solid("jp_cer", (0.28, 0.26, 0.24), roughness=0.42),
    )
    add_plant_prop(st, ml, ctx.p("jp_pl"), (x1 - 0.48, -1.42, 0.0), yaw=25.0, scale=1.08)
    add_plant_prop(st, ml, ctx.p("jp_pl_nx"), (x0 + 0.48, 1.38, 0.0), yaw=-30.0, scale=1.12)
    build_indoor_lights(ctx, style="nordic", key_k=4700.0, fill_k=5300.0, key_w=310.0, sky_w=76.0)
    return {"mats": mats, "whitepoint_k": 5000.0, "ambient": 0.00078}


def build_27_walkin_pantry(ctx: BuildCtx) -> dict[str, Any]:
    st, ml = ctx.stage, ctx.ml
    x0, x1, _, _, _ = _bounds(ctx)
    mats = _base_mats(
        ml,
        "beige_wall_001",
        (0.98, 0.96, 0.92),
        "Tiles078",
        (0.96, 0.94, 0.90),
        "Planks021",
        (0.98, 0.92, 0.80),
        base_rgb=(0.88, 0.85, 0.80),
        leg_rgb=(0.24, 0.22, 0.20),
        floor_r=0.52,
    )
    build_gondola_aisle(st, ml, ctx.p("pan_px"), x1 - 0.24, 0.0, -1, width=3.4, seed=27, mode="pantry")
    build_gondola_aisle(st, ml, ctx.p("pan_nx"), x0 + 0.24, 0.0, 1, width=3.4, seed=127, mode="pantry")
    build_indoor_lights(ctx, style="nordic", key_k=4800.0, fill_k=5200.0, key_w=320.0, sky_w=82.0)
    return {"mats": mats, "whitepoint_k": 5000.0, "ambient": 0.00080}


def build_28_sunroom_balcony(ctx: BuildCtx) -> dict[str, Any]:
    st, ml = ctx.stage, ctx.ml
    x0, x1, _, _, _ = _bounds(ctx)
    mats = _base_mats(
        ml,
        "Plaster002",
        (0.98, 0.97, 0.94),
        "WoodFloor044",
        (0.98, 0.95, 0.89),
        "ash_veneer",
        (0.99, 0.96, 0.91),
        base_rgb=(0.94, 0.93, 0.90),
        leg_rgb=(0.18, 0.19, 0.20),
    )
    m_rug = ml.world("sr_rug", folder="Carpet014", tint=(0.97, 0.95, 0.90), roughness=0.90, tile_m=1.3, bump=0.25)
    m_bench = ml.world("sr_bn", folder="oak_veneer_01", tint=(0.98, 0.92, 0.82), roughness=0.46, tile_m=1.0, bump=0.24)
    build_window_wall(
        st,
        ml,
        ctx.p("sr_wpx"),
        "X",
        x1,
        -1,
        span=4.6,
        z0=0.28,
        z1=2.35,
        mull_rgb=(0.15, 0.16, 0.18),
        sky_tex="sky_clear",
    )
    build_window_wall(
        st,
        ml,
        ctx.p("sr_wnx"),
        "X",
        x0,
        1,
        span=4.6,
        z0=0.28,
        z1=2.35,
        mull_rgb=(0.15, 0.16, 0.18),
        sky_tex="sky_clear",
    )
    build_rug(st, ctx.p("sr_rug"), 1.32, 0.0, 1.15, 2.7, m_rug)
    add_box(st, ctx.p("sr_bn"), (x1 - 0.34, 0.0, 0.36), (0.42, 2.20, 0.05), m_bench)
    for k, ly in enumerate((-0.95, 0.95)):
        add_box(st, ctx.p(f"sr_bl_{k}"), (x1 - 0.34, ly, 0.17), (0.38, 0.05, 0.34), m_bench)
    add_model_prop(st, ml, ctx.p("sr_pot"), "planter_pot_clay", (x1 - 0.34, 0.56, 0.386), yaw=15.0, scale=0.88)
    add_plant_prop(st, ml, ctx.p("sr_pl1"), (x1 - 0.44, -1.42, 0.0), yaw=25.0, scale=1.18)
    add_plant_prop(st, ml, ctx.p("sr_pl2"), (x1 - 0.44, 1.42, 0.0), yaw=-35.0, scale=1.15)
    add_plant_prop(st, ml, ctx.p("sr_pl3"), (x0 + 0.44, 1.38, 0.0), yaw=-20.0, scale=1.20)
    add_plant_prop(st, ml, ctx.p("sr_pl4"), (x0 + 0.44, -1.38, 0.0), yaw=35.0, scale=1.15)
    build_indoor_lights(ctx, style="nordic", key_k=5200.0, fill_k=5600.0, key_w=340.0, sky_w=84.0)
    return {"mats": mats, "whitepoint_k": 5300.0, "ambient": 0.00080}


# ==================== DOMAIN 5: COMMERCIAL, RETAIL & MEDICAL (6) ====================
def build_29_grocery_aisle(ctx: BuildCtx) -> dict[str, Any]:
    st, ml = ctx.stage, ctx.ml
    x0, x1, _, _, _ = _bounds(ctx)
    mats = _base_mats(
        ml,
        "PaintedPlaster017",
        (0.94, 0.94, 0.92),
        "Tiles040",
        (0.92, 0.92, 0.91),
        "Plastic010",
        (0.82, 0.83, 0.84),
        ceil_f=None,
        ceil_t=(0.94, 0.94, 0.94),
        base_rgb=(0.24, 0.26, 0.28),
        leg_rgb=(0.76, 0.78, 0.80),
        floor_r=0.34,
        desk_r=0.38,
    )
    build_gondola_aisle(st, ml, ctx.p("gr_px"), x1 - 0.25, 0.0, -1, width=3.8, seed=29, mode="grocery")
    build_gondola_aisle(st, ml, ctx.p("gr_nx"), x0 + 0.25, 0.0, 1, width=3.8, seed=129, mode="grocery")
    build_indoor_lights(ctx, style="linear_lab", key_k=5400.0, fill_k=5600.0)
    return {"mats": mats, "whitepoint_k": 5400.0, "ambient": 0.00078}


def build_30_restaurant_prep(ctx: BuildCtx) -> dict[str, Any]:
    st, ml = ctx.stage, ctx.ml
    x0, x1, _, _, _ = _bounds(ctx)
    mats = _base_mats(
        ml,
        "Tiles105",
        (0.92, 0.94, 0.94),
        "Tiles040",
        (0.82, 0.84, 0.85),
        None,
        (0.62, 0.66, 0.69),
        ceil_f=None,
        ceil_t=(0.92, 0.93, 0.94),
        base_rgb=(0.70, 0.73, 0.76),
        leg_rgb=(0.78, 0.80, 0.82),
        leg_met=0.86,
        wall_r=0.32,
        wall_tile=0.75,
        floor_r=0.42,
        desk_r=0.32,
        desk_met=0.76,
    )
    m_ss = ml.solid("rst_ss", (0.80, 0.83, 0.86), metallic=0.88, roughness=0.24)
    m_ss_dk = ml.solid("rst_ssd", (0.66, 0.70, 0.74), metallic=0.84, roughness=0.30)
    m_pan = ml.solid("rst_pan", (0.84, 0.86, 0.88), metallic=0.90, roughness=0.18)
    add_box(st, ctx.p("ss_top"), (x1 - 0.36, 0.0, 0.84), (0.64, 3.4, 0.045), m_ss)
    add_box(st, ctx.p("ss_bot"), (x1 - 0.36, 0.0, 0.24), (0.60, 3.3, 0.032), m_ss_dk)
    for k, ly in enumerate((-1.55, -0.52, 0.52, 1.55)):
        add_cyl(st, ctx.p(f"sslF_{k}"), (x1 - 0.64, ly, 0.42), 0.020, 0.84, m_ss)
        add_cyl(st, ctx.p(f"sslB_{k}"), (x1 - 0.08, ly, 0.42), 0.020, 0.84, m_ss)
    for k, py in enumerate((-1.15, -0.55, 0.65, 1.18)):
        for s in range(3):
            add_box(st, ctx.p(f"pan_{k}_{s}"), (x1 - 0.36, py, 0.89 + s * 0.046), (0.32, 0.42, 0.036), m_pan)
    add_model_prop(st, ml, ctx.p("rst_cut"), "wooden_cutting_board", (x1 - 0.36, 0.06, 0.864), yaw=4.0, scale=1.05)
    add_model_prop(st, ml, ctx.p("rst_jug"), "jug_01", (x1 - 0.36, -0.10, 0.864), yaw=-35.0, scale=1.12, mat=m_ss)
    add_box(st, ctx.p("ss_shf"), (x1 - 0.16, 0.0, 1.28), (0.28, 3.0, 0.03), m_ss)
    for sz in (0.22, 0.62, 1.02, 1.42):
        add_box(st, ctx.p(f"mr_{int(sz * 100)}"), (x0 + 0.34, -1.25, sz), (0.48, 1.48, 0.024), m_ss)
    for k, (px, py) in enumerate(((x0 + 0.12, -1.96), (x0 + 0.56, -1.96), (x0 + 0.12, -0.54), (x0 + 0.56, -0.54))):
        add_cyl(st, ctx.p(f"mrp_{k}"), (px, py, 0.82), 0.016, 1.64, m_ss)
    add_box(st, ctx.p("ss_nx"), (x0 + 0.36, 1.20, 0.84), (0.62, 1.45, 0.045), m_ss)
    for k, ly in enumerate((0.55, 1.85)):
        add_cyl(st, ctx.p(f"ssnl_{k}"), (x0 + 0.62, ly, 0.42), 0.020, 0.84, m_ss)
    build_indoor_lights(ctx, style="linear_lab", key_k=5500.0, fill_k=5800.0)
    return {"mats": mats, "whitepoint_k": 5500.0, "ambient": 0.00076}


def build_31_hospital_pharmacy(ctx: BuildCtx) -> dict[str, Any]:
    st, ml = ctx.stage, ctx.ml
    x0, x1, _, _, _ = _bounds(ctx)
    mats = _base_mats(
        ml,
        "PaintedPlaster017",
        (0.92, 0.95, 0.96),
        "Terrazzo004",
        (0.90, 0.93, 0.94),
        None,
        (0.62, 0.69, 0.74),
        ceil_f=None,
        ceil_t=(0.94, 0.96, 0.97),
        base_rgb=(0.58, 0.72, 0.78),
        leg_rgb=(0.76, 0.80, 0.82),
        leg_met=0.82,
        floor_r=0.34,
        desk_r=0.36,
    )
    m_cab = ml.solid("ph_cab", (0.93, 0.95, 0.96), roughness=0.34)
    m_blu = ml.solid("ph_blu", (0.28, 0.58, 0.74), roughness=0.38)
    m_gap = ml.solid("ph_gp", (0.64, 0.68, 0.72), roughness=0.55)
    add_box(st, ctx.p("ph_base"), (x1 - 0.32, 0.0, 0.42), (0.58, 3.6, 0.84), m_cab)
    add_box(st, ctx.p("ph_top"), (x1 - 0.32, 0.0, 0.86), (0.62, 3.64, 0.036), m_blu)
    for c in range(6):
        dy = -1.50 + c * 0.60
        for r, dz in enumerate((0.18, 0.36, 0.54, 0.72)):
            add_box(st, ctx.p(f"dr_{c}_{r}"), (x1 - 0.614, dy, dz), (0.008, 0.54, 0.14), m_cab)
            add_box(
                st,
                ctx.p(f"lb_{c}_{r}"),
                (x1 - 0.620, dy, dz + 0.02),
                (0.008, 0.18, 0.024),
                m_blu if (c + r) % 2 == 0 else m_gap,
            )
    build_monitor(st, ml, ctx.p("ph_m1"), (x1 - 0.32, -0.45, 0.88), -1, width=0.54, height=0.32, medical=True)
    build_monitor(st, ml, ctx.p("ph_m2"), (x1 - 0.32, 0.35, 0.88), -1, width=0.54, height=0.32, medical=True)
    add_model_prop(st, ml, ctx.p("ph_bt"), "multi_cleaner_bottle", (x1 - 0.34, 1.15, 0.88), yaw=-20.0, scale=1.05)
    build_gondola_aisle(st, ml, ctx.p("ph_sh_nx"), x0 + 0.24, 0.0, 1, width=3.4, seed=31, mode="pharmacy")
    build_indoor_lights(ctx, style="linear_lab", key_k=5600.0, fill_k=5900.0)
    return {"mats": mats, "whitepoint_k": 5550.0, "ambient": 0.00074}


def build_32_coffee_bakery(ctx: BuildCtx) -> dict[str, Any]:
    st, ml = ctx.stage, ctx.ml
    x0, x1, _, _, _ = _bounds(ctx)
    mats = _base_mats(
        ml,
        "Bricks075A",
        (0.94, 0.88, 0.82),
        "WoodFloor041",
        (0.98, 0.92, 0.84),
        "Wood049",
        (0.96, 0.84, 0.70),
        base_rgb=(0.24, 0.20, 0.16),
        leg_rgb=(0.16, 0.16, 0.17),
        wall_tile=1.3,
    )
    m_tile = ml.world("cf_tl", folder="Tiles036", tint=(0.98, 0.96, 0.92), roughness=0.28, tile_m=0.68, bump=0.30)
    m_wal = ml.world("cf_wl", folder="Wood049", tint=(0.82, 0.66, 0.50), roughness=0.44, tile_m=1.0, bump=0.26)
    m_marb = ml.world("cf_mb", folder="Marble014", tint=(0.97, 0.95, 0.90), roughness=0.34, tile_m=0.9, bump=0.18)
    m_espr = ml.solid("cf_esp", (0.82, 0.84, 0.86), metallic=0.88, roughness=0.20)
    m_dark = ml.solid("cf_dk", (0.16, 0.15, 0.14), metallic=0.45, roughness=0.38)
    m_brass = ml.solid("cf_br", (0.76, 0.62, 0.36), metallic=0.84, roughness=0.28)
    add_box(st, ctx.p("cf_cnt"), (x1 - 0.32, 0.0, 0.44), (0.60, 3.6, 0.88), m_wal)
    for i in range(18):
        add_box(st, ctx.p(f"cf_sl_{i:02d}"), (x1 - 0.628, -1.70 + i * 0.20, 0.44), (0.016, 0.06, 0.84), m_dark)
    add_box(st, ctx.p("cf_top"), (x1 - 0.33, 0.0, 0.902), (0.64, 3.64, 0.044), m_marb)
    add_box(st, ctx.p("cf_bsp"), (x1 - 0.018, 0.0, 1.38), (0.026, 3.64, 0.92), m_tile)
    add_box(st, ctx.p("esp_b"), (x1 - 0.34, -0.58, 1.08), (0.42, 0.66, 0.32), m_espr)
    add_box(st, ctx.p("esp_f"), (x1 - 0.56, -0.58, 1.14), (0.04, 0.62, 0.14), m_dark)
    for g in (-0.16, 0.16):
        add_cyl(st, ctx.p(f"grp_{int((g + 1) * 10)}"), (x1 - 0.59, -0.58 + g, 1.06), 0.032, 0.07, m_brass)
    add_model_prop(
        st,
        ml,
        ctx.p("cf_jug"),
        "jug_01",
        (x1 - 0.34, 0.32, 0.924),
        yaw=-35.0,
        scale=1.15,
        mat=ml.solid("cf_cer", (0.94, 0.91, 0.85), roughness=0.34),
    )
    add_model_prop(st, ml, ctx.p("cf_cut"), "wooden_cutting_board", (x1 - 0.34, 0.96, 0.924), yaw=-8.0, scale=0.95)
    add_box(st, ctx.p("cf_shf"), (x1 - 0.14, 0.35, 1.36), (0.24, 2.2, 0.036), m_wal)
    add_box(st, ctx.p("cf_nx"), (x0 + 0.32, -0.95, 0.44), (0.52, 1.85, 0.88), m_wal)
    add_box(st, ctx.p("cf_nxt"), (x0 + 0.32, -0.95, 0.90), (0.56, 1.88, 0.04), m_marb)
    add_plant_prop(st, ml, ctx.p("cf_pl"), (x0 + 0.44, 1.38, 0.0), yaw=-25.0, scale=1.15)
    build_indoor_lights(ctx, style="nordic", key_k=4350.0, fill_k=5300.0, key_w=420.0, sky_w=105.0)
    return {"mats": mats, "whitepoint_k": 4750.0, "ambient": 0.00100}


def build_33_office_mailroom(ctx: BuildCtx) -> dict[str, Any]:
    st, ml = ctx.stage, ctx.ml
    x0, x1, _, _, _ = _bounds(ctx)
    mats = _base_mats(
        ml,
        "PaintedPlaster017",
        (0.96, 0.96, 0.95),
        "Carpet001",
        (0.92, 0.92, 0.90),
        "ash_veneer",
        (0.97, 0.95, 0.91),
        base_rgb=(0.30, 0.32, 0.34),
        leg_rgb=(0.24, 0.26, 0.28),
        floor_r=0.84,
    )
    m_wood = ml.world("mr_wd", folder="oak_veneer_01", tint=(0.96, 0.88, 0.76), roughness=0.48, tile_m=1.0, bump=0.22)
    m_box = ml.world("mr_bx", folder="Chipboard004", tint=(0.88, 0.76, 0.58), roughness=0.82, tile_m=0.6, bump=0.18)
    m_env = ml.solid("mr_env", (0.94, 0.92, 0.86), roughness=0.72)
    m_fld = ml.solid("mr_fld", (0.24, 0.50, 0.74), roughness=0.58)
    add_box(st, ctx.p("mr_cnt"), (x1 - 0.32, 0.0, 0.38), (0.58, 3.2, 0.76), m_wood)
    for c in range(7):
        add_box(st, ctx.p(f"cv_{c}"), (x1 - 0.22, -1.50 + c * 0.50, 1.22), (0.38, 0.024, 0.88), m_wood)
    for r in range(4):
        zz = 0.78 + r * 0.28
        add_box(st, ctx.p(f"ch_{r}"), (x1 - 0.22, 0.0, zz), (0.38, 3.02, 0.022), m_wood)
        if r < 3:
            for c in range(6):
                mt = m_box if (c + r) % 3 == 0 else (m_fld if (c + r) % 2 == 0 else m_env)
                add_box(st, ctx.p(f"ml_{r}_{c}"), (x1 - 0.26, -1.25 + c * 0.50, zz + 0.08), (0.28, 0.36, 0.12), mt)
    add_model_prop(st, ml, ctx.p("mr_stp"), "vintage_stapler", (x1 - 0.50, -0.82, 0.76), yaw=-140.0, scale=1.0)
    add_model_prop(st, ml, ctx.p("mr_sta"), "stationery_supplies", (x1 - 0.50, 0.85, 0.76), yaw=-150.0, scale=1.05)
    build_framed_quad(st, ml, ctx.p("mr_wb"), x0, 1, -1.15, 1.15, 1.35, 0.78, "whiteboard_lab")
    build_pallet_rack(st, ml, ctx.p("mr_rk"), x0 + 0.34, 1.25, width=1.6, depth=0.54, seed=33)
    build_indoor_lights(ctx, style="linear_lab", key_k=5000.0, fill_k=5400.0)
    return {"mats": mats, "whitepoint_k": 5100.0, "ambient": 0.00078}


def build_34_boutique_fulfillment(ctx: BuildCtx) -> dict[str, Any]:
    st, ml = ctx.stage, ctx.ml
    x0, x1, _, _, _ = _bounds(ctx)
    mats = _base_mats(
        ml,
        "Plaster003",
        (0.96, 0.94, 0.90),
        "herringbone_parquet",
        (0.98, 0.95, 0.90),
        "Marble014",
        (0.97, 0.95, 0.90),
        base_rgb=(0.88, 0.85, 0.80),
        leg_rgb=(0.74, 0.60, 0.36),
        leg_met=0.82,
        floor_r=0.40,
        desk_r=0.38,
    )
    m_trav = ml.world("bt_tr", folder="Marble014", tint=(0.96, 0.94, 0.89), roughness=0.44, tile_m=0.9, bump=0.18)
    m_br = ml.solid("bt_br", (0.76, 0.62, 0.36), metallic=0.84, roughness=0.26)
    f_mats = (
        ml.solid("bt_f1", (0.90, 0.87, 0.82), roughness=0.86),
        ml.solid("bt_f2", (0.68, 0.64, 0.58), roughness=0.86),
        ml.solid("bt_f3", (0.24, 0.28, 0.32), roughness=0.86),
    )
    m_bx = ml.solid("bt_bx", (0.86, 0.80, 0.72), roughness=0.55)
    for py in (-1.45, -0.48, 0.48, 1.45):
        tag = int(py * 10 + 20)
        add_cyl(st, ctx.p(f"bpF_{tag}"), (x1 - 0.42, py, 1.05), 0.012, 2.10, m_br)
        add_cyl(st, ctx.p(f"bpB_{tag}"), (x1 - 0.08, py, 1.05), 0.012, 2.10, m_br)
    for t, sz in enumerate((0.26, 0.66, 1.06, 1.46)):
        add_box(st, ctx.p(f"bsh_{t}"), (x1 - 0.25, 0.0, sz), (0.38, 2.98, 0.028), m_trav)
        if t < 3:
            for bay_i, by in enumerate((-0.96, 0.0, 0.96)):
                for s in range(3):
                    mt = f_mats[(bay_i + s + t) % 3] if t > 0 else m_bx
                    add_box(
                        st,
                        ctx.p(f"app_{t}_{bay_i}_{s}"),
                        (x1 - 0.26, by, sz + 0.048 + s * 0.058),
                        (0.28, 0.38, 0.052),
                        mt,
                    )
    add_plant_prop(st, ml, ctx.p("bt_pl"), (x1 - 0.42, -1.78, 0.0), yaw=25.0, scale=1.15)
    add_box(st, ctx.p("bt_plth"), (x0 + 0.36, 1.35, 0.44), (0.42, 0.42, 0.88), m_trav)
    add_model_prop(st, ml, ctx.p("bt_jg"), "jug_01", (x0 + 0.36, 1.35, 0.882), yaw=-20.0, scale=1.18, mat=f_mats[0])
    build_framed_quad(st, ml, ctx.p("bt_art"), x0, 1, -1.15, 1.12, 0.84, 0.62, "art_modern_horizon", frame_mat=m_br)
    build_indoor_lights(ctx, style="nordic", key_k=4700.0, fill_k=5300.0, key_w=320.0, sky_w=80.0)
    return {"mats": mats, "whitepoint_k": 4950.0, "ambient": 0.00080}


# ==================== DOMAIN 6: WORKSHOPS & REFERENCE STUDIOS (6) ====================
def build_woodworking_shop(ctx: BuildCtx) -> dict[str, Any]:
    st, ml = ctx.stage, ctx.ml
    x0, x1, _, _, _ = _bounds(ctx)
    mats = _base_mats(
        ml,
        "Chipboard004",
        (0.96, 0.90, 0.80),
        "concrete_floor_02",
        (0.94, 0.92, 0.88),
        "Planks021",
        (0.98, 0.90, 0.74),
        ceil_f=None,
        ceil_t=(0.90, 0.88, 0.84),
        base_rgb=(0.56, 0.44, 0.30),
        leg_rgb=(0.48, 0.36, 0.24),
        leg_met=0.08,
        wall_r=0.72,
        wall_tile=1.4,
    )
    m_plank = ml.world("ww_plk", folder="Wood048", tint=(0.96, 0.86, 0.70), roughness=0.58, tile_m=1.2, bump=0.28)
    m_wal = ml.world("ww_wal", folder="Wood049", tint=(0.86, 0.72, 0.56), roughness=0.56, tile_m=1.2, bump=0.28)
    m_bench = ml.world("ww_bn", folder="Planks021", tint=(0.96, 0.88, 0.72), roughness=0.54, tile_m=1.0, bump=0.26)
    add_box(st, ctx.p("ww_top"), (x1 - 0.34, 0.0, 0.78), (0.62, 3.0, 0.07), m_bench)
    for k, ly in enumerate((-1.32, 0.0, 1.32)):
        add_box(st, ctx.p(f"ww_l_{k}"), (x1 - 0.34, ly, 0.38), (0.54, 0.08, 0.74), m_bench)
    build_pegboard_tool_wall(st, ml, ctx.p("ww_peg"), x1, -1, cy=0.0, width=2.8, z_bot=0.84, z_top=1.74, style="wood")
    add_model_prop(st, ml, ctx.p("ww_cut"), "wooden_cutting_board", (x1 - 0.34, -0.58, 0.816), yaw=15.0, scale=1.05)
    for k, rz in enumerate((0.36, 0.76, 1.16)):
        add_box(st, ctx.p(f"lum_{k}"), (x0 + 0.24, -1.15, rz), (0.36, 1.95, 0.08), m_plank if k % 2 == 0 else m_wal)
    add_box(st, ctx.p("ww_nx"), (x0 + 0.34, 1.20, 0.78), (0.58, 1.35, 0.07), m_bench)
    for k, ly in enumerate((0.62, 1.78)):
        add_box(st, ctx.p(f"ww_nl_{k}"), (x0 + 0.34, ly, 0.38), (0.50, 0.08, 0.74), m_bench)
    build_indoor_lights(ctx, style="highbay_factory", key_k=4900.0, fill_k=5400.0)
    return {"mats": mats, "whitepoint_k": 5050.0, "ambient": 0.00084}


def build_36_tailor_textile(ctx: BuildCtx) -> dict[str, Any]:
    st, ml = ctx.stage, ctx.ml
    x0, x1, _, _, _ = _bounds(ctx)
    mats = _base_mats(
        ml,
        "Plaster002",
        (0.97, 0.95, 0.91),
        "WoodFloor051",
        (0.98, 0.94, 0.88),
        "Fabric036",
        (0.96, 0.94, 0.90),
        base_rgb=(0.88, 0.85, 0.80),
        leg_rgb=(0.24, 0.22, 0.20),
        desk_r=0.82,
    )
    m_cork = ml.world("tl_crk", folder="Cork001", tint=(0.98, 0.94, 0.88), roughness=0.82, tile_m=0.8, bump=0.32)
    m_oak = ml.world("tl_ok", folder="oak_veneer_01", tint=(0.96, 0.88, 0.76), roughness=0.46, tile_m=1.0, bump=0.24)
    bolt_cols = (
        (0.22, 0.34, 0.48),
        (0.76, 0.44, 0.32),
        (0.48, 0.58, 0.48),
        (0.90, 0.86, 0.78),
        (0.78, 0.64, 0.34),
        (0.46, 0.42, 0.48),
    )
    bmats = [ml.solid(f"bolt_{i}", rgb, roughness=0.84) for i, rgb in enumerate(bolt_cols)]
    add_box(st, ctx.p("cork_b"), (x1 - 0.025, -0.82, 1.08), (0.036, 1.55, 1.05), m_cork)
    m_pat = ml.solid("pat_p", (0.96, 0.94, 0.88), roughness=0.78)
    for k, (py, pz, pw, ph) in enumerate(
        ((-1.22, 1.12, 0.36, 0.46), (-0.76, 1.04, 0.40, 0.36), (-0.34, 1.18, 0.32, 0.42))
    ):
        add_box(st, ctx.p(f"pat_{k}"), (x1 - 0.048, py, pz), (0.008, pw, ph), m_pat)
    for t, sz in enumerate((0.24, 0.64, 1.04, 1.44)):
        add_box(st, ctx.p(f"fsh_{t}"), (x1 - 0.28, 0.92, sz), (0.44, 1.55, 0.028), m_oak)
        if t < 3:
            for b in range(6):
                add_cyl(
                    st,
                    ctx.p(f"blt_{t}_{b}"),
                    (x1 - 0.28, 0.28 + b * 0.25, sz + 0.14),
                    0.082,
                    0.38,
                    bmats[(b + t * 2) % len(bmats)],
                    axis="X",
                )
    for t, sz in enumerate((0.24, 0.64, 1.04)):
        add_box(st, ctx.p(f"fsh_nx_{t}"), (x0 + 0.28, -1.15, sz), (0.44, 1.55, 0.028), m_oak)
        for b in range(5):
            add_cyl(
                st,
                ctx.p(f"blt_nx_{t}_{b}"),
                (x0 + 0.28, -1.72 + b * 0.28, sz + 0.14),
                0.082,
                0.38,
                bmats[(b + t) % len(bmats)],
                axis="X",
            )
    add_plant_prop(st, ml, ctx.p("tl_pl"), (x0 + 0.44, 1.38, 0.0), yaw=-25.0, scale=1.15)
    build_indoor_lights(ctx, style="nordic", key_k=5000.0, fill_k=5500.0, key_w=320.0, sky_w=82.0)
    return {"mats": mats, "whitepoint_k": 5150.0, "ambient": 0.00080}


def build_37_pottery_atelier(ctx: BuildCtx) -> dict[str, Any]:
    st, ml = ctx.stage, ctx.ml
    x0, x1, _, _, _ = _bounds(ctx)
    mats = _base_mats(
        ml,
        "Plaster004",
        (0.96, 0.90, 0.82),
        "Tiles078",
        (0.96, 0.92, 0.86),
        "Wood048",
        (0.96, 0.88, 0.76),
        base_rgb=(0.82, 0.76, 0.68),
        leg_rgb=(0.26, 0.24, 0.22),
        floor_r=0.58,
    )
    m_timb = ml.world("pt_tm", folder="Planks021", tint=(0.94, 0.84, 0.70), roughness=0.58, tile_m=1.1, bump=0.26)
    glazes = (
        ml.solid("gl_cream", (0.94, 0.91, 0.85), roughness=0.34),
        ml.solid("gl_terra", (0.76, 0.44, 0.30), roughness=0.58),
        ml.solid("gl_sage", (0.58, 0.66, 0.58), roughness=0.32),
        ml.solid("gl_slate", (0.36, 0.42, 0.46), roughness=0.30),
        ml.solid("gl_ochre", (0.80, 0.64, 0.36), roughness=0.38),
    )
    for py in (-1.45, -0.48, 0.48, 1.45):
        add_box(st, ctx.p(f"pp_{int(py * 10 + 20)}"), (x1 - 0.28, py, 0.95), (0.42, 0.045, 1.90), m_timb)
    for t, sz in enumerate((0.28, 0.72, 1.16, 1.60)):
        add_box(st, ctx.p(f"psh_{t}"), (x1 - 0.28, 0.0, sz), (0.44, 3.04, 0.036), m_timb)
    vessels = (
        (-1.12, 0.74, "jug_01", 0),
        (-0.68, 0.74, "planter_pot_clay", 1),
        (-0.14, 0.74, "jug_01", 2),
        (0.32, 0.74, "planter_pot_clay", 3),
        (0.95, 0.74, "jug_01", 4),
        (-0.96, 1.18, "planter_pot_clay", 2),
        (-0.18, 1.18, "jug_01", 0),
        (0.76, 1.18, "planter_pot_clay", 1),
        (-0.92, 0.30, "planter_pot_clay", 1),
        (0.05, 0.30, "jug_01", 3),
        (0.98, 0.30, "planter_pot_clay", 0),
    )
    for i, (py, sz, mod, gi) in enumerate(vessels):
        add_model_prop(
            st,
            ml,
            ctx.p(f"pot_{i:02d}"),
            mod,
            (x1 - 0.28, py, sz),
            yaw=i * 28.0 - 40.0,
            scale=0.92 if mod == "planter_pot_clay" else 1.10,
            mat=glazes[gi],
        )
    for t, sz in enumerate((0.32, 0.78, 1.24)):
        add_box(st, ctx.p(f"psh_nx_{t}"), (x0 + 0.28, -1.15, sz), (0.42, 1.55, 0.036), m_timb)
    add_model_prop(st, ml, ctx.p("pot_nx1"), "jug_01", (x0 + 0.28, -1.45, 0.80), yaw=20.0, scale=1.12, mat=glazes[0])
    add_model_prop(
        st, ml, ctx.p("pot_nx2"), "planter_pot_clay", (x0 + 0.28, -0.82, 0.80), yaw=-20.0, scale=0.92, mat=glazes[2]
    )
    add_plant_prop(st, ml, ctx.p("pt_pl"), (x0 + 0.44, 1.38, 0.0), yaw=-30.0, scale=1.18)
    build_indoor_lights(ctx, style="nordic", key_k=4600.0, fill_k=5400.0, key_w=340.0, sky_w=82.0)
    return {"mats": mats, "whitepoint_k": 4950.0, "ambient": 0.00084}


def build_38_brick_loft(ctx: BuildCtx) -> dict[str, Any]:
    st, ml = ctx.stage, ctx.ml
    x0, x1, _, y1, _ = _bounds(ctx)
    mats = _base_mats(
        ml,
        "Bricks075A",
        (0.98, 0.88, 0.80),
        "WoodFloor040",
        (0.96, 0.90, 0.82),
        "Wood049",
        (0.94, 0.82, 0.68),
        base_rgb=(0.18, 0.18, 0.19),
        leg_rgb=(0.14, 0.15, 0.16),
        wall_r=0.80,
        wall_tile=1.35,
    )
    m_blk = ml.solid("lf_blk", (0.14, 0.15, 0.16), metallic=0.68, roughness=0.36)
    m_wood = ml.world("lf_wd", folder="Wood049", tint=(0.86, 0.72, 0.56), roughness=0.48, tile_m=1.0, bump=0.26)
    for py in (-1.35, -0.45, 0.45, 1.35):
        tag = int(py * 10 + 20)
        add_cyl(st, ctx.p(f"lpF_{tag}"), (x1 - 0.42, py, 0.95), 0.014, 1.90, m_blk)
        add_cyl(st, ctx.p(f"lpB_{tag}"), (x1 - 0.08, py, 0.95), 0.014, 1.90, m_blk)
    for t, sz in enumerate((0.28, 0.72, 1.16, 1.60)):
        add_box(st, ctx.p(f"lsh_{t}"), (x1 - 0.25, 0.0, sz), (0.38, 2.84, 0.032), m_wood)
    add_model_prop(st, ml, ctx.p("lf_cam"), "Camera_01", (x1 - 0.26, -0.88, 0.74), yaw=-145.0, scale=1.15, mat=m_blk)
    add_model_prop(
        st,
        ml,
        ctx.p("lf_jug"),
        "jug_01",
        (x1 - 0.26, 0.0, 0.74),
        yaw=-35.0,
        scale=1.15,
        mat=ml.solid("lf_cer", (0.94, 0.91, 0.85), roughness=0.34),
    )
    add_model_prop(st, ml, ctx.p("lf_pot"), "planter_pot_clay", (x1 - 0.26, 0.88, 0.74), yaw=20.0, scale=0.88)
    add_plant_prop(st, ml, ctx.p("lf_pl"), (x1 - 0.46, -1.68, 0.0), yaw=25.0, scale=1.18)
    build_window_wall(st, ml, ctx.p("lf_win"), "Y", y1, -1, span=3.2, z0=0.45, z1=2.30)
    build_bookshelf(st, ml, ctx.p("lf_bk"), x0 + 0.22, -1.25, 1, width=1.45, n_tiers=4, wood_mat=m_wood, seed=38)
    add_plant_prop(st, ml, ctx.p("lf_pl_nx"), (x0 + 0.44, 1.38, 0.0), yaw=-25.0, scale=1.18)
    build_indoor_lights(ctx, style="nordic", key_k=4800.0, fill_k=5450.0, key_w=430.0, sky_w=106.0)
    return {"mats": mats, "whitepoint_k": 5050.0, "ambient": 0.00102}


def build_39_nordic_atelier(ctx: BuildCtx) -> dict[str, Any]:
    st, ml = ctx.stage, ctx.ml
    x0, x1, _, y1, _ = _bounds(ctx)
    mats = _base_mats(
        ml,
        "Plaster002",
        (0.97, 0.94, 0.89),
        "WoodFloor039",
        (1.0, 0.98, 0.93),
        "oak_veneer_01",
        (1.0, 0.97, 0.92),
        base_rgb=(0.88, 0.85, 0.79),
        leg_rgb=(0.16, 0.16, 0.17),
    )
    m_slat = ml.world("na_sl", folder="oak_veneer_01", tint=(0.96, 0.89, 0.78), roughness=0.48, tile_m=1.2, bump=0.28)
    m_felt = ml.solid("na_fl", (0.14, 0.13, 0.12), roughness=0.92, specular=0.12)
    m_metal = ml.solid("na_mt", (0.16, 0.16, 0.17), metallic=0.65, roughness=0.38)
    m_stone = ml.world("na_st", folder="Marble014", tint=(0.97, 0.95, 0.90), roughness=0.48, tile_m=0.8, bump=0.20)
    add_box(st, ctx.p("sb_px"), (x1 - 0.012, 0.0, 1.32), (0.02, 2.75, 2.40), m_felt)
    for i in range(32):
        add_box(st, ctx.p(f"sl_px_{i:02d}"), (x1 - 0.036, -1.32 + i * (2.64 / 31), 1.32), (0.032, 0.044, 2.38), m_slat)
    add_box(st, ctx.p("cr_b"), (x1 - 0.26, 0.0, 0.36), (0.42, 2.04, 0.42), m_slat)
    add_box(st, ctx.p("cr_t"), (x1 - 0.26, 0.0, 0.582), (0.44, 2.08, 0.026), m_stone)
    for k, (lx, ly) in enumerate(((x1 - 0.12, -0.90), (x1 - 0.40, -0.90), (x1 - 0.12, 0.90), (x1 - 0.40, 0.90))):
        add_cyl(st, ctx.p(f"cr_l_{k}"), (lx, ly, 0.075), 0.014, 0.15, m_metal)
    add_model_prop(
        st,
        ml,
        ctx.p("na_jug"),
        "jug_01",
        (x1 - 0.26, 0.58, 0.595),
        yaw=-35.0,
        scale=1.22,
        mat=ml.solid("na_cer", (0.94, 0.91, 0.85), roughness=0.34),
    )
    add_model_prop(st, ml, ctx.p("na_pot"), "planter_pot_clay", (x1 - 0.26, -0.48, 0.595), yaw=18.0, scale=0.84)
    add_plant_prop(st, ml, ctx.p("na_pl"), (x1 - 0.42, -1.56, 0.0), yaw=30.0, scale=1.08)
    add_box(st, ctx.p("sb_nx"), (x0 + 0.012, 0.0, 1.32), (0.02, 2.30, 2.32), m_felt)
    for i in range(26):
        add_box(st, ctx.p(f"sl_nx_{i:02d}"), (x0 + 0.036, -1.10 + i * (2.20 / 25), 1.32), (0.030, 0.044, 2.30), m_slat)
    add_box(st, ctx.p("bn_nx"), (x0 + 0.28, -0.55, 0.42), (0.40, 1.35, 0.055), m_slat)
    add_plant_prop(st, ml, ctx.p("na_pl_nx"), (x0 + 0.42, 1.48, 0.0), yaw=-35.0, scale=1.15)
    build_window_wall(st, ml, ctx.p("na_win"), "Y", y1, -1, span=2.6, z0=0.56, z1=2.34)
    build_indoor_lights(ctx, style="nordic", key_k=4950.0, fill_k=5400.0, key_w=320.0, sky_w=76.0)
    return {"mats": mats, "whitepoint_k": 5200.0, "ambient": 0.00076}


def build_40_gallery_studio(ctx: BuildCtx) -> dict[str, Any]:
    st, ml = ctx.stage, ctx.ml
    x0, x1, _, _, _ = _bounds(ctx)
    mats = _base_mats(
        ml,
        "Plaster002",
        (0.98, 0.96, 0.93),
        "Marble014",
        (0.96, 0.94, 0.90),
        "ash_veneer",
        (1.0, 0.98, 0.95),
        ceil_f=None,
        ceil_t=(0.98, 0.97, 0.95),
        base_rgb=(0.90, 0.88, 0.84),
        leg_rgb=(0.76, 0.78, 0.80),
        leg_met=0.76,
        floor_r=0.42,
    )
    m_rib = ml.world("gl_rib", folder="Plaster002", tint=(0.96, 0.94, 0.90), roughness=0.78, tile_m=1.8, bump=0.15)
    m_pl = ml.world("gl_pl", folder="Marble014", tint=(0.94, 0.91, 0.86), roughness=0.46, tile_m=0.8, bump=0.18)
    for i in range(36):
        add_box(st, ctx.p(f"rib_px_{i:02d}"), (x1 - 0.022, -2.20 + i * (4.40 / 35), 1.32), (0.028, 0.056, 2.40), m_rib)
    for i in range(28):
        add_box(st, ctx.p(f"rib_nx_{i:02d}"), (x0 + 0.022, -1.65 + i * (3.30 / 27), 1.32), (0.028, 0.056, 2.40), m_rib)
    add_box(st, ctx.p("plinth_nx"), (x0 + 0.36, 1.68, 0.42), (0.36, 0.36, 0.84), m_pl)
    add_model_prop(
        st,
        ml,
        ctx.p("pl_jug"),
        "jug_01",
        (x0 + 0.36, 1.68, 0.842),
        yaw=-20.0,
        scale=1.2,
        mat=ml.solid("gl_v", (0.90, 0.87, 0.82), roughness=0.38),
    )
    build_indoor_lights(ctx, style="gallery_3pt", key_k=5200.0, fill_k=5400.0)
    return {"mats": mats, "whitepoint_k": 5200.0, "ambient": 0.00080}


ROOM_BUILDERS: dict[str, Callable[[BuildCtx], dict[str, Any]]] = {
    "01_conveyor_assembly": build_01_conveyor_assembly,
    "02_pegboard_tool_line": build_02_pegboard_tool_line,
    "03_warehouse_packing": build_03_warehouse_packing,
    "04_electronics_pcb": build_04_electronics_pcb,
    "05_cleanroom_battery": build_05_cleanroom_battery,
    "06_cnc_metalwork": build_06_cnc_metalwork,
    "07_sorting_conveyor": build_07_sorting_conveyor,
    "08_multi_robot_lab": build_08_multi_robot_lab,
    "09_humanoid_arena": build_09_humanoid_arena,
    "10_gantry_cell": build_10_gantry_cell,
    "11_mechatronics_lab": build_11_mechatronics_lab,
    "12_bio_chem_lab": build_12_bio_chem_lab,
    "13_perception_lab": build_13_perception_lab,
    "14_medical_robot_bay": build_14_medical_robot_bay,
    "15_rooftop_patio": build_15_rooftop_patio,
    "16_glass_greenhouse": build_16_glass_greenhouse,
    "17_loading_dock": build_17_loading_dock,
    "18_farmers_market": build_18_farmers_market,
    "19_agri_packing_barn": build_19_agri_packing_barn,
    "20_cafe_terrace": build_20_cafe_terrace,
    "21_sage_kitchen": build_21_sage_kitchen,
    "22_marble_kitchen": build_22_marble_kitchen,
    "23_family_living": build_23_family_living,
    "24_laundry_utility": build_24_laundry_utility,
    "25_oak_library": build_25_oak_library,
    "26_japandi_tatami": build_26_japandi_tatami,
    "27_walkin_pantry": build_27_walkin_pantry,
    "28_sunroom_balcony": build_28_sunroom_balcony,
    "29_grocery_aisle": build_29_grocery_aisle,
    "30_restaurant_prep": build_30_restaurant_prep,
    "31_hospital_pharmacy": build_31_hospital_pharmacy,
    "32_coffee_bakery": build_32_coffee_bakery,
    "33_office_mailroom": build_33_office_mailroom,
    "34_boutique_fulfillment": build_34_boutique_fulfillment,
    "35_woodworking_shop": build_woodworking_shop,
    "36_tailor_textile": build_36_tailor_textile,
    "37_pottery_atelier": build_37_pottery_atelier,
    "38_brick_loft": build_38_brick_loft,
    "39_nordic_atelier": build_39_nordic_atelier,
    "40_gallery_studio": build_40_gallery_studio,
}

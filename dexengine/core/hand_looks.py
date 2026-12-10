"""Render appearance of each hand (the manufacturer's official look) — the single owner of the values.

The render-body generator (dexengine/robots/usd/render_body.py) paints the hand visual meshes by this declaration
(dexengine/robots/usd/hand_look.py apply), and the oracle in the same module (problems) measures the output USD
against it. The training plate (collision, joints, mass) is untouched — only visual materials of the render plate
change (cross-check: dexengine/robots/usd/render_plate.py parity).

Rules (per hand, in order, first match wins): (link regex, material regex, [mesh regex,] paint). Link names are matched
with the side removed (the word `right`/`left` → `{side}`); the material name is the prim name of the material bound to
the mesh ("" = none bound). Paint None keeps the original colour (a part that already matches the official look). A
hand-link (`{side}_…`) mesh that matches no rule makes the generator and the oracle raise (an unseen part is never
passed silently). Hand parts merged into the wrist (EE) link are painted only when a rule matches (the rest is arm);
a rule names that link by the token EE_TOKEN (``\\{ee\\}`` in the regex), which the painter replaces with the arm's EE
link (ArmSpec.ee_body_name, side removed) — the look stays a hand fact on any arm.
A hand without a declaration keeps its original colours (merged URDF, vendor meshes) and the generator says so.

Values were chosen by placing the official photo (source URL) next to a render from the same angle. OmniPBR inputs
(diffuse_color_constant is linear, metallic_constant, reflection_roughness_constant) plus optional procedural 3-channel
triplanar PBR textures (`pattern` in `pbr_tex.PATTERNS` when `micro_grain > 0`).
Dependency-free module (the generator, the oracle and CPU checks load it by path).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Paint:
    diffuse: tuple[float, float, float]
    metallic: float
    roughness: float
    specular: float | None = None
    """OmniPBR specular_level (specular strength, default 0.5). None = not set (shader default)."""
    micro_grain: float = 0.0
    """Procedural 3-channel PBR texture intensity (0 = flat constant material; >0 generates albedo/rough/normal)."""
    pattern: str = "beadblast"
    """Surface texture pattern in `pbr_tex.PATTERNS` (`brushed`, `beadblast`, `silicone`, `fabric`, ...)."""
    tex_scale: float = 38.0
    """Object-space triplanar texture repeat scale."""


Rule3 = tuple[str, str, Paint | None]
Rule4 = tuple[str, str, str, Paint | None]


def unpack_rule(rule: Rule3 | Rule4) -> tuple[str, str, str, Paint | None]:
    """Normalize a 3-tuple `(link_re, mat_re, paint)` or 4-tuple `(link_re, mat_re, mesh_re, paint)`."""
    if len(rule) == 4:
        return rule[0], rule[1], rule[2], rule[3]
    return rule[0], rule[1], r".*", rule[2]


@dataclass(frozen=True)
class HandLook:
    sources: tuple[str, ...]
    """Official (manufacturer) photo URLs — a reseller photo when the manufacturer site has none, noted in why."""
    rules: tuple[Rule3 | Rule4, ...]
    why: str


#: Marker — the line prefix of the generator and the oracle.
TAG = "[HAND_LOOK]"
#: The arm's EE link in a rule's link regex (hand_look.rules_for replaces it).
EE_TOKEN = r"\{ee\}"

# 1) Sharpa Wave W01 official vendor 4-tone finish (matched directly to official SharpaWave W01 product photo:
#    dark anodized ribbed wrist + bright CNC brushed silver knuckles + cool anodized slate-silver shells + matching
#    cool slate-grey matte silicone tactile fingertips — NOT black!)
SHARPA_WRIST = Paint(
    (0.11, 0.12, 0.14),
    metallic=0.58,
    roughness=0.36,
    specular=0.48,
    micro_grain=0.05,
    pattern="beadblast",
    tex_scale=42.0,
)
SHARPA_JOINT_METAL = Paint(
    (0.76, 0.78, 0.82),
    metallic=0.90,
    roughness=0.22,
    specular=0.62,
    micro_grain=0.04,
    pattern="brushed",
    tex_scale=44.0,
)
SHARPA_SHELL = Paint(
    (0.29, 0.31, 0.36),
    metallic=0.38,
    roughness=0.40,
    specular=0.52,
    micro_grain=0.05,
    pattern="beadblast",
    tex_scale=38.0,
)
SHARPA_TIP = Paint(
    (0.22, 0.24, 0.28),
    metallic=0.0,
    roughness=0.72,
    specular=0.26,
    micro_grain=0.06,
    pattern="silicone",
    tex_scale=48.0,
)

# 2) Tesollo DG-5F-S: brushed titanium finger links + tactile off-white silicone fingertips (white/green cover kept)
DG5F_FINGER = Paint(
    (0.40, 0.41, 0.43),
    metallic=0.78,
    roughness=0.33,
    specular=0.55,
    micro_grain=0.04,
    pattern="brushed",
    tex_scale=44.0,
)
DG5F_TIP = Paint(
    (0.74, 0.75, 0.76),
    metallic=0.0,
    roughness=0.72,
    specular=0.25,
    micro_grain=0.05,
    pattern="silicone",
    tex_scale=48.0,
)

# 3) Wuji2: woven matte-black technical fabric glove (fine twill/cross-knit albedo + roughness + normal)
WUJI2_GLOVE = Paint(
    (0.036, 0.038, 0.042),
    metallic=0.0,
    roughness=0.86,
    specular=0.14,
    micro_grain=0.08,
    pattern="fabric",
    tex_scale=46.0,
)

# 4) XHand Pro: satin pearl-white dorsal shells + anodized dark-slate frame + brushed wrist + silicone sensor tips
XHAND_SHELL_WHITE = Paint(
    (0.84, 0.85, 0.87),
    metallic=0.06,
    roughness=0.38,
    specular=0.48,
    micro_grain=0.04,
    pattern="beadblast",
    tex_scale=38.0,
)
XHAND_SENSOR_TIP = Paint(
    (0.06, 0.064, 0.072),
    metallic=0.0,
    roughness=0.76,
    specular=0.22,
    micro_grain=0.06,
    pattern="silicone",
    tex_scale=48.0,
)
XHAND_FRAME_DARK = Paint(
    (0.11, 0.12, 0.135),
    metallic=0.42,
    roughness=0.40,
    specular=0.48,
    micro_grain=0.05,
    pattern="beadblast",
    tex_scale=40.0,
)
XHAND_WRIST_METAL = Paint(
    (0.54, 0.56, 0.59),
    metallic=0.80,
    roughness=0.30,
    specular=0.55,
    micro_grain=0.04,
    pattern="brushed",
    tex_scale=42.0,
)

HAND_LOOKS: dict[str, HandLook] = {
    "sharpa_wave": HandLook(
        sources=(
            "https://www.sharpa.com/pages/wave",
            "https://www.sharpa.com/cdn/shop/files/Codex_2026_8_17_17_57_19.jpg",
            "https://github.com/sharpa-robotics/sharpa-urdf-usd-xml",
        ),
        rules=(
            (r"\{ee\}|\{side\}_hand_(flange|wrist)", r"material_CAD1EE", r"(flange|wrist)_.*", SHARPA_WRIST),
            (r"\{side\}_.*_VL", r"material_CAD1EE", r".*_VL(_visual)?.*", SHARPA_JOINT_METAL),
            (r"\{side\}_.*|\{ee\}", r"material_CAD1EE", r".*", SHARPA_SHELL),
            (r"\{side\}_.*_(DP|elastomer)", r"material_(3310033|1910033)", r".*", SHARPA_TIP),
        ),
        why="Official Sharpa Wave W01 4-tone finish with 3-channel PBR textures matched to the vendor photo: dark "
        "anodized ribbed wrist collar, bright CNC brushed silver-titanium knuckle yokes (*_VL), cool anodized satin "
        "slate-silver palm/phalanx shells, and matching cool slate-grey matte tactile silicone fingertips.",
    ),
    "dg5f_s": HandLook(
        sources=(
            "https://www.tesollo.com/products/grippers/dg-5f-s",
            "https://cdn.tesollo.com/site/products/2026/08/146d4c2b-d994-494a-ad50-d38c48ffed34.webp",
        ),
        rules=(
            (r"\{side\}_link_\d_4", r"silicon|Material_001", DG5F_TIP),
            (r"\{side\}_link_\d_\d", r"dsilver", DG5F_FINGER),
            (r"\{side\}_link_5_1", r"lsilver|", None),
        ),
        why="Official DG-5F-S has a white back cover with green logo (preserved), brushed titanium-aluminum finger "
        "links (dsilver -> 3-channel brushed metal), and soft-touch off-white silicone tactile fingertips.",
    ),
    "wuji2": HandLook(
        sources=("https://humanoid.guide/product/wuji-hand-two/",),
        rules=(
            (r"\{side\}_.*", r".*", WUJI2_GLOVE),
            (r"\{ee\}", r"material_(left|right)_wrist_g\d+", WUJI2_GLOVE),
        ),
        why="wuji2 wears a matte-black technical cloth glove: 3-channel woven twill/knit fabric albedo, roughness, "
        "and normal maps keep finger joints and crease details crisp instead of a flat black blob.",
    ),
    "xhand_pro": HandLook(
        sources=("https://www.robotera.com/xhand",),
        rules=(
            (r"\{side\}_.*|\{ee\}", r"material_F0F0F0", r".*", XHAND_SHELL_WHITE),
            (r"\{side\}_.*", r"material_EE10", r".*sensor.*", XHAND_SENSOR_TIP),
            (r"\{side\}_.*|\{ee\}", r"material_EE10", r".*", XHAND_FRAME_DARK),
            (r"\{side\}_.*|\{ee\}", r"material_808080", r".*", XHAND_WRIST_METAL),
            (r"\{side\}_.*|\{ee\}", r"material_8DAB100", r".*", None),
        ),
        why="XHand Pro multi-tone finish with 3-channel PBR textures: satin bead-blasted pearl-white dorsal shells "
        "(material_F0F0F0), velvety dark silicone tactile sensors (*sensor*), anodized dark-slate finger/palm frames "
        "(material_EE10), brushed aluminum wrist coupler (material_808080), and preserved cyan status light bar.",
    ),
}

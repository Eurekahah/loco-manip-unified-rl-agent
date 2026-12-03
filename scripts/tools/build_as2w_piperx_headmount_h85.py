"""Build the AS2W-PiperX-HeadMount with the full AS2_H85_D435 platform.

Unlike ``build_as2w_piperx_headmount_d435.py`` (which only used the isolated
backplate), this builder imports the complete low-profile platform from
``deep_robotics_model/前置D435低位版/AS2_H85_D435.step``:

* 4 mm folded aluminium deck, transverse ties, shoulder splices, arm backing,
  head bridge, six rear seats, four head bosses and the D435 backplate;
* the Piper X arm base is placed on the platform's arm seat at CAD
  ``(148, 0, 89) mm``;
* the D435 bracket datum is at CAD ``(187, 0, 89) mm``, i.e. exactly 39 mm
  ahead of the arm base, as required by the CAD;
* the platform's robot-frame mount is computed from the actual
  ``base_link.STL``: ``(55, 0, 90.3) mm``.  At this pose the six rear seats and
  four front head bosses are within 0.3..4.4 mm of the body surface, so the
  remaining gap is taken up by machined shims rather than moving the arm base.

The builder never writes into ``AS2W_PiperX`` or ``AS2W_PiperX_HeadMount``.

Run with the system Python that provides OCP and trimesh::

    python scripts/tools/build_as2w_piperx_headmount_h85.py --force
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np
import trimesh


REPO_ROOT = Path(__file__).resolve().parents[2]
CAD_DIR = REPO_ROOT / "deep_robotics_model" / "前置D435低位版"
DEFAULT_STEP = CAD_DIR / "AS2_H85_D435.step"
DEFAULT_HEADMOUNT_URDF = (
    REPO_ROOT / "deep_robotics_model" / "AS2W_PiperX_HeadMount" / "urdf" / "AS2W_PiperX_HeadMount.urdf"
)
DEFAULT_OUT_DIR = REPO_ROOT / "deep_robotics_model" / "AS2W_PiperX_HeadMount_H85D435"

ALUMINIUM_DENSITY = 2700.0  # kg/m^3, 6061-T6

# Platform placement in the robot base_link frame.  dx aligns the platform's
# six rear seats with the actual body shoulder; dz is the smallest level
# offset that keeps every seat/boss out of the body (0.3 mm minimum gap).
PLATFORM_DX = 0.055
PLATFORM_DZ = 0.0903

# Exact CAD relations inside the platform frame (metres).
ARM_BASE_IN_PLATFORM = (0.148, 0.0, 0.089)
BRACKET_DATUM_IN_PLATFORM = (0.187, 0.0, 0.089)
CAMERA_IN_BRACKET = (0.0225, 0.0, 0.019)

# STEP solid indices.  The full assembly has 48 solids; these are the
# structural 6061-T6 parts, the D435 backplate and the D435 envelope.
STRUCTURAL_IDS = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]
D435_BRACKET_ID = 38
CAMERA_ID = 39

# Volumes in mm^3 from the STEP, used as a guard against reading the wrong file.
EXPECTED_VOLUMES = {
    0: 510782.5,
    1: 12470.6,
    2: 12470.6,
    3: 13634.9,
    4: 13634.9,
    5: 29882.4,
    7: 519.3,
    8: 519.3,
    9: 519.3,
    10: 519.3,
    11: 1060.0,
    12: 1055.3,
    13: 1053.8,
    14: 1060.5,
    15: 1055.3,
    16: 1053.3,
    17: 19319.8,
    18: 234.7,
    19: 234.7,
    20: 275.5,
    21: 275.5,
    38: 8125.5,
    39: 55153.2,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--step", type=Path, default=DEFAULT_STEP)
    parser.add_argument("--headmount-urdf", type=Path, default=DEFAULT_HEADMOUNT_URDF)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def fmt(value: float) -> str:
    text = f"{value:.9f}".rstrip("0").rstrip(".")
    return text if text not in ("", "-0") else "0"


def triplet(values: tuple[float, float, float] | list[float]) -> str:
    return " ".join(fmt(float(v)) for v in values)


def read_solids(step_path: Path) -> list:
    from OCP.STEPControl import STEPControl_Reader
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    reader = STEPControl_Reader()
    if not reader.ReadFile(str(step_path)):
        raise RuntimeError(f"OpenCASCADE could not read {step_path}")
    reader.TransferRoots()
    shape = reader.OneShape()
    solids = []
    explorer = TopExp_Explorer(shape, TopAbs_SOLID)
    while explorer.More():
        solids.append(TopoDS.Solid(explorer.Current()))
        explorer.Next()
    if len(solids) != 48:
        raise RuntimeError(f"expected 48 solids in {step_path}, got {len(solids)}")
    return solids


def solid_props(solid, density: float, frame_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> dict:
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    bnd = Bnd_Box()
    BRepBndLib.Add_s(solid, bnd)
    mn, mx = bnd.CornerMin(), bnd.CornerMax()
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(solid, props)
    # The STEP is in millimetres: convert volume, CoM and second moments to SI.
    volume = float(props.Mass()) * 1.0e-9
    com = props.CentreOfMass()
    matrix = props.MatrixOfInertia()
    inertia = [
        [density * matrix.Value(i + 1, j + 1) * 1.0e-15 for j in range(3)] for i in range(3)
    ]
    offset = np.asarray(frame_offset, dtype=float)
    return {
        "volume_m3": volume,
        "mass_kg": volume * density,
        "com_m": (np.array([float(com.X()), float(com.Y()), float(com.Z())]) * 1.0e-3 - offset).tolist(),
        "inertia_kg_m2": inertia,
        "bounds_m": (
            np.array(
                [
                    [float(mn.X()), float(mn.Y()), float(mn.Z())],
                    [float(mx.X()), float(mx.Y()), float(mx.Z())],
                ]
            )
            * 1.0e-3
            - offset
        ).tolist(),
    }


def combine_props(items: list[dict]) -> dict:
    total = sum(item["mass_kg"] for item in items)
    com = np.zeros(3)
    for item in items:
        com += item["mass_kg"] * np.asarray(item["com_m"])
    com /= total
    inertia = np.zeros((3, 3))
    for item in items:
        m = item["mass_kg"]
        d = np.asarray(item["com_m"]) - com
        inertia += np.asarray(item["inertia_kg_m2"])
        inertia += m * ((float(d @ d)) * np.eye(3) - np.outer(d, d))
    return {
        "volume_m3": sum(item["volume_m3"] for item in items),
        "mass_kg": total,
        "com_m": com.tolist(),
        "inertia_kg_m2": inertia.tolist(),
    }


def export_solid(solid, path: Path) -> None:
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.StlAPI import StlAPI_Writer

    BRepMesh_IncrementalMesh(solid, 0.05, False, 0.25, True)
    writer = StlAPI_Writer()
    writer.ASCIIMode = False
    writer.Write(solid, str(path))


def mesh_from_solids(solids: list, ids: list[int], temp_dir: Path, translate=(0.0, 0.0, 0.0)) -> trimesh.Trimesh:
    meshes = []
    for index in ids:
        path = temp_dir / f"solid_{index:02d}.stl"
        if not path.exists():
            export_solid(solids[index], path)
        mesh = trimesh.load(path, force="mesh")
        mesh.apply_scale(0.001)
        if any(translate):
            mesh.apply_translation(translate)
        meshes.append(mesh)
    return trimesh.util.concatenate(meshes)


def contact_gaps(solids: list, body_stl: Path, dx: float, dz: float) -> dict:
    """Vertical gaps between the ten platform seats/bosses and the body STL."""
    labels = {
        11: "rear_seat_x122_left",
        12: "rear_seat_x62_left",
        13: "rear_seat_x2_left",
        14: "rear_seat_x122_right",
        15: "rear_seat_x62_right",
        16: "rear_seat_x2_right",
        18: "head_boss_x140_left",
        19: "head_boss_x140_right",
        20: "head_boss_x175_left",
        21: "head_boss_x175_right",
    }
    body = trimesh.load(body_stl, force="mesh")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        result = {}
        for index, label in labels.items():
            path = tmp_dir / f"contact_{index:02d}.stl"
            export_solid(solids[index], path)
            mesh = trimesh.load(path, force="mesh")
            vertices = mesh.vertices
            low = vertices[vertices[:, 2] < vertices[:, 2].min() + 0.3]
            points = low[:, :2] / 1000.0 + np.array([dx, 0.0])
            origins = np.column_stack([points[:, 0], points[:, 1], np.full(len(points), 0.3)])
            directions = np.tile([0.0, 0.0, -1.0], (len(points), 1))
            locations, _, _ = body.ray.intersects_location(origins, directions, multiple_hits=False)
            tops = np.full(len(points), np.nan)
            for point in locations:
                nearest = np.argmin(np.abs(points[:, 0] - point[0]) + np.abs(points[:, 1] - point[1]))
                if np.isnan(tops[nearest]) or point[2] > tops[nearest]:
                    tops[nearest] = point[2]
            valid = ~np.isnan(tops)
            if not np.any(valid):
                result[label] = {"valid": 0}
                continue
            gap = (low[valid, 2] / 1000.0 + dz - tops[valid]) * 1000.0
            result[label] = {
                "valid": int(valid.sum()),
                "gap_mm_min": float(gap.min()),
                "gap_mm_max": float(gap.max()),
            }
        all_gaps = [v for item in result.values() for v in (item.get("gap_mm_min"), item.get("gap_mm_max")) if v is not None]
        return {"per_part": result, "global_gap_mm_min": min(all_gaps), "global_gap_mm_max": max(all_gaps)}


def inertial_xml(props: dict, indent: str = "    ") -> str:
    inertia = props["inertia_kg_m2"]
    return (
        f"{indent}<inertial>\n"
        f"{indent}  <origin xyz=\"{triplet(props['com_m'])}\" rpy=\"0 0 0\" />\n"
        f"{indent}  <mass value=\"{fmt(props['mass_kg'])}\" />\n"
        f"{indent}  <inertia ixx=\"{fmt(inertia[0][0])}\" ixy=\"{fmt(inertia[0][1])}\" "
        f"ixz=\"{fmt(inertia[0][2])}\" iyy=\"{fmt(inertia[1][1])}\" "
        f"iyz=\"{fmt(inertia[1][2])}\" izz=\"{fmt(inertia[2][2])}\" />\n"
        f"{indent}</inertial>\n"
    )


def material_xml(rgba: str = "0.72 0.74 0.78 1", name: str = "Aluminium6061") -> str:
    return (
        "    <material name=\"%s\">\n"
        "      <color rgba=\"%s\" />\n"
        "    </material>\n" % (name, rgba)
    )


def fixed_joint_xml(name: str, parent: str, child: str, xyz: tuple[float, float, float]) -> str:
    return (
        f"  <joint name=\"{name}\" type=\"fixed\">\n"
        f"    <parent link=\"{parent}\" />\n"
        f"    <child link=\"{child}\" />\n"
        f"    <origin xyz=\"{triplet(xyz)}\" rpy=\"0 0 0\" />\n"
        "  </joint>\n"
    )


def gazebo_friction_xml(reference: str, mu1: float, mu2: float, kp: float, kd: float) -> str:
    return (
        f"  <gazebo reference=\"{reference}\">\n"
        f"    <mu1>{fmt(mu1)}</mu1>\n"
        f"    <mu2>{fmt(mu2)}</mu2>\n"
        f"    <kp>{fmt(kp)}</kp>\n"
        f"    <kd>{fmt(kd)}</kd>\n"
        "  </gazebo>\n"
    )


def platform_link_xml(props: dict, mesh_name: str) -> str:
    return (
        "  <!-- Full AS2_H85_D435 6061-T6 platform.  Frame = CAD origin (deck underside z=0). -->\n"
        "  <link name=\"h85_platform_link\">\n"
        + inertial_xml(props)
        + "    <visual>\n"
        "      <origin xyz=\"0 0 0\" rpy=\"0 0 0\" />\n"
        "      <geometry>\n"
        f"        <mesh filename=\"./meshes/{mesh_name}\" />\n"
        "      </geometry>\n"
        + material_xml(rgba="0.62 0.66 0.72 1", name="Aluminium6061")
        + "    </visual>\n"
        "    <collision>\n"
        "      <origin xyz=\"0 0 0\" rpy=\"0 0 0\" />\n"
        "      <geometry>\n"
        f"        <mesh filename=\"./meshes/{mesh_name}\" />\n"
        "      </geometry>\n"
        "    </collision>\n"
        "  </link>\n"
    )


def bracket_link_xml(props: dict, mesh_name: str) -> str:
    return (
        "  <!-- D435 backplate extracted from AS2_H85_D435.step, 2.5 mm 6061-T6. -->\n"
        "  <link name=\"d435_bracket_link\">\n"
        + inertial_xml(props)
        + "    <visual>\n"
        "      <origin xyz=\"0 0 0\" rpy=\"0 0 0\" />\n"
        "      <geometry>\n"
        f"        <mesh filename=\"./meshes/{mesh_name}\" />\n"
        "      </geometry>\n"
        + material_xml()
        + "    </visual>\n"
        "    <collision>\n"
        "      <origin xyz=\"0 0 0\" rpy=\"0 0 0\" />\n"
        "      <geometry>\n"
        f"        <mesh filename=\"./meshes/{mesh_name}\" />\n"
        "      </geometry>\n"
        "    </collision>\n"
        "  </link>\n"
    )


def camera_link_xml(props: dict, mesh_name: str) -> str:
    return (
        "  <!-- Intel RealSense D435 simplified envelope: 25 x 90 x 25 mm, 72 g. -->\n"
        "  <link name=\"d435_camera_link\">\n"
        + inertial_xml(props)
        + "    <visual>\n"
        "      <origin xyz=\"0 0 0\" rpy=\"0 0 0\" />\n"
        "      <geometry>\n"
        f"        <mesh filename=\"./meshes/{mesh_name}\" />\n"
        "      </geometry>\n"
        + material_xml(rgba="0.12 0.13 0.15 1", name="D435Shell")
        + "    </visual>\n"
        "    <collision>\n"
        "      <origin xyz=\"0.0125 0 0\" rpy=\"0 0 0\" />\n"
        "      <geometry>\n"
        "        <box size=\"0.025 0.09 0.025\" />\n"
        "      </geometry>\n"
        "    </collision>\n"
        "  </link>\n"
    )


def insert_before_robot_close(text: str, block: str) -> str:
    idx = text.rfind("</robot>")
    if idx < 0:
        raise RuntimeError("URDF has no closing </robot>")
    return text[:idx] + block + text[idx:]


def replace_base_to_arm(text: str, xyz: tuple[float, float, float]) -> str:
    pattern = re.compile(r"<joint name=\"base_to_arm\".*?</joint>", re.DOTALL)
    new_joint = fixed_joint_xml("base_to_arm", "h85_platform_link", "arm_base_link", xyz)
    text, count = pattern.subn(new_joint, text, count=1)
    if count != 1:
        raise RuntimeError("could not locate base_to_arm in HeadMount URDF")
    return text


def build_robot_urdf(
    args: argparse.Namespace,
    platform: dict,
    bracket: dict,
    camera: dict,
    platform_mesh: str,
    bracket_mesh: str,
    camera_mesh: str,
) -> Path:
    text = args.headmount_urdf.read_text(encoding="utf-8")
    text = text.replace('<robot name="AS2W_PiperX_HeadMount">', '<robot name="AS2W_PiperX_HeadMount_H85D435">', 1)
    header_pattern = re.compile(r"  <!-- AS2-W X \+ Piper X, head-mount variant\..*?-->", re.DOTALL)
    new_header = (
        "  <!-- AS2-W X + Piper X, full AS2_H85_D435 platform.\n"
        "       Platform frame is placed in base_link at (0.055, 0, 0.0903) m.\n"
        "       Arm base is at platform (0.148, 0, 0.089) m; D435 bracket datum is\n"
        "       at platform (0.187, 0, 0.089) m, exactly 39 mm ahead. -->"
    )
    text, header_count = header_pattern.subn(new_header, text, count=1)
    if header_count != 1:
        raise RuntimeError("could not locate the HeadMount URDF header comment")
    text = replace_base_to_arm(text, ARM_BASE_IN_PLATFORM)

    block = (
        "\n  <!-- ===== Full AS2_H85_D435 platform + D435 camera ===== -->\n"
        + platform_link_xml(platform, platform_mesh)
        + bracket_link_xml(bracket, bracket_mesh)
        + camera_link_xml(camera, camera_mesh)
        + fixed_joint_xml(
            "base_to_h85_platform",
            "base_link",
            "h85_platform_link",
            (PLATFORM_DX, 0.0, PLATFORM_DZ),
        )
        + fixed_joint_xml(
            "h85_platform_to_d435_bracket",
            "h85_platform_link",
            "d435_bracket_link",
            BRACKET_DATUM_IN_PLATFORM,
        )
        + fixed_joint_xml(
            "d435_bracket_to_camera",
            "d435_bracket_link",
            "d435_camera_link",
            CAMERA_IN_BRACKET,
        )
        + gazebo_friction_xml("h85_platform_link", 0.60, 0.45, 1.0e6, 100.0)
        + gazebo_friction_xml("d435_bracket_link", 0.60, 0.45, 1.0e6, 100.0)
        + gazebo_friction_xml("d435_camera_link", 0.50, 0.40, 1.0e6, 100.0)
    )
    text = insert_before_robot_close(text, block)

    out_urdf = args.out_dir / "urdf" / "AS2W_PiperX_HeadMount_H85D435.urdf"
    out_urdf.parent.mkdir(parents=True, exist_ok=True)
    out_urdf.write_text(text, encoding="utf-8")
    return out_urdf


def build_standalone_urdf(
    args: argparse.Namespace,
    platform: dict,
    bracket: dict,
    camera: dict,
    platform_mesh: str,
    bracket_mesh: str,
    camera_mesh: str,
) -> Path:
    path = CAD_DIR / "urdf" / "as2_h85_d435_platform.urdf"
    text = (
        "<?xml version=\"1.0\"?>\n"
        "<!-- Standalone AS2_H85_D435 platform. Root = platform CAD origin\n"
        "     (deck underside z=0).  Arm seat at (0.148,0,0.089), D435 datum\n"
        "     at (0.187,0,0.089). -->\n"
        "<robot name=\"as2_h85_d435_platform\">\n"
        + platform_link_xml(platform, platform_mesh)
        + bracket_link_xml(bracket, bracket_mesh)
        + camera_link_xml(camera, camera_mesh)
        + fixed_joint_xml(
            "h85_platform_to_d435_bracket",
            "h85_platform_link",
            "d435_bracket_link",
            BRACKET_DATUM_IN_PLATFORM,
        )
        + fixed_joint_xml(
            "d435_bracket_to_camera",
            "d435_bracket_link",
            "d435_camera_link",
            CAMERA_IN_BRACKET,
        )
        + gazebo_friction_xml("h85_platform_link", 0.60, 0.45, 1.0e6, 100.0)
        + gazebo_friction_xml("d435_bracket_link", 0.60, 0.45, 1.0e6, 100.0)
        + gazebo_friction_xml("d435_camera_link", 0.50, 0.40, 1.0e6, 100.0)
        + "</robot>\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def main() -> None:
    args = parse_args()
    if args.out_dir.exists() and not args.force:
        raise SystemExit(f"{args.out_dir} exists; pass --force to overwrite")

    solids = read_solids(args.step)
    for index, expected in EXPECTED_VOLUMES.items():
        actual = solid_props(solids[index], 1.0)["volume_m3"] * 1.0e9
        if abs(actual - expected) > max(5.0, expected * 0.01):
            raise RuntimeError(f"solid {index} volume {actual:.1f} mm^3 != expected {expected:.1f} mm^3")

    structural_props = [solid_props(solids[index], ALUMINIUM_DENSITY) for index in STRUCTURAL_IDS]
    platform = combine_props(structural_props)
    bracket = solid_props(
        solids[D435_BRACKET_ID], ALUMINIUM_DENSITY, frame_offset=BRACKET_DATUM_IN_PLATFORM
    )
    camera_link_offset = (0.2095, 0.0, 0.108)
    camera = solid_props(
        solids[CAMERA_ID],
        0.072 / solid_props(solids[CAMERA_ID], 1.0)["volume_m3"],
        frame_offset=camera_link_offset,
    )
    camera["mass_kg"] = 0.072  # datasheet / envelope value

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        platform_mesh_obj = mesh_from_solids(solids, STRUCTURAL_IDS, tmp_dir)
        bracket_mesh_obj = mesh_from_solids(
            solids,
            [D435_BRACKET_ID],
            tmp_dir,
            translate=(-BRACKET_DATUM_IN_PLATFORM[0], -BRACKET_DATUM_IN_PLATFORM[1], -BRACKET_DATUM_IN_PLATFORM[2]),
        )
        camera_mesh_obj = mesh_from_solids(
            solids,
            [CAMERA_ID],
            tmp_dir,
            translate=(-0.2095, 0.0, -0.108),
        )
        gaps = contact_gaps(solids, args.headmount_urdf.parent / "meshes" / "base_link.STL", PLATFORM_DX, PLATFORM_DZ)

    if args.out_dir.exists():
        shutil.rmtree(args.out_dir)
    mesh_dir = args.out_dir / "urdf" / "meshes"
    mesh_dir.mkdir(parents=True)
    source_mesh_dir = args.headmount_urdf.parent / "meshes"
    for source in sorted(source_mesh_dir.glob("*.STL")):
        shutil.copy2(source, mesh_dir / source.name)
    platform_mesh_obj.export(mesh_dir / "h85_platform.STL", file_type="stl")
    bracket_mesh_obj.export(mesh_dir / "d435_bracket.STL", file_type="stl")
    camera_mesh_obj.export(mesh_dir / "d435_camera.STL", file_type="stl")

    # Standalone copies, relative to the CAD folder.
    standalone_mesh_dir = CAD_DIR / "urdf" / "meshes"
    standalone_mesh_dir.mkdir(parents=True, exist_ok=True)
    platform_mesh_obj.export(standalone_mesh_dir / "h85_platform.STL", file_type="stl")
    bracket_mesh_obj.export(standalone_mesh_dir / "d435_bracket.STL", file_type="stl")
    camera_mesh_obj.export(standalone_mesh_dir / "d435_camera.STL", file_type="stl")

    robot_urdf = build_robot_urdf(
        args,
        platform,
        bracket,
        camera,
        "h85_platform.STL",
        "d435_bracket.STL",
        "d435_camera.STL",
    )
    standalone_urdf = build_standalone_urdf(
        args,
        platform,
        bracket,
        camera,
        "h85_platform.STL",
        "d435_bracket.STL",
        "d435_camera.STL",
    )

    metrics = {
        "source_step": str(args.step.relative_to(REPO_ROOT)),
        "density_kg_m3": ALUMINIUM_DENSITY,
        "platform": platform,
        "d435_bracket": bracket,
        "d435_camera": camera,
        "mount": {
            "platform_in_base_link_xyz_m": [PLATFORM_DX, 0.0, PLATFORM_DZ],
            "arm_base_in_platform_xyz_m": list(ARM_BASE_IN_PLATFORM),
            "arm_base_in_base_link_xyz_m": [
                PLATFORM_DX + ARM_BASE_IN_PLATFORM[0],
                0.0,
                PLATFORM_DZ + ARM_BASE_IN_PLATFORM[2],
            ],
            "bracket_datum_in_platform_xyz_m": list(BRACKET_DATUM_IN_PLATFORM),
            "bracket_datum_minus_arm_base_x_m": BRACKET_DATUM_IN_PLATFORM[0] - ARM_BASE_IN_PLATFORM[0],
            "camera_in_bracket_xyz_m": list(CAMERA_IN_BRACKET),
        },
        "contact_gaps": gaps,
    }
    metrics_path = args.out_dir / "h85_mass_properties.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    total = platform["mass_kg"] + bracket["mass_kg"] + camera["mass_kg"]
    print(f"platform {platform['mass_kg'] * 1000:8.2f} g")
    print(f"bracket  {bracket['mass_kg'] * 1000:8.2f} g")
    print(f"camera   {camera['mass_kg'] * 1000:8.2f} g")
    print(f"total    {total * 1000:8.2f} g")
    print(f"contact gap min/max {gaps['global_gap_mm_min']:.2f} / {gaps['global_gap_mm_max']:.2f} mm")
    print(f"robot URDF      : {robot_urdf.relative_to(REPO_ROOT)}")
    print(f"standalone URDF : {standalone_urdf.relative_to(REPO_ROOT)}")
    print(f"metrics         : {metrics_path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()

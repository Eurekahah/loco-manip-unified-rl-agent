"""Build the AS2W-PiperX-HeadMount + front D435 bracket asset.

The camera bracket is the isolated backplate from
``deep_robotics_model/前置D435低位版/AS2_H85_D435_背板.step``.  The STEP is
read with OpenCASCADE (``OCP``), tessellated to STL in metres, and its mass
properties are recomputed from the tessellation with 6061-T6 density
(2.70 g/cm^3).  The CAD nominal plate volume is 8125.5 mm^3; the tessellated
mesh gives 21.93 g, within 0.1 % of the 21.9 g figure in the CAD notes.

Coordinate convention
---------------------
CAD is in millimetres.  The bracket link frame is placed at the centre of the
four M3 feet on the deck plane:

    datum = (187.0, 0.0, 89.0) mm

so the bracket mesh in the link frame spans x [-12, +22.5] mm,
y [-60, +60] mm, z [0, 29.5] mm.

The official AS2-W ``base_link`` has a narrow, crowned front sensor head, not
the 120 mm-wide flat deck the CAD was drawn against.  The bracket therefore
sits on a milled aluminium adapter with a stepped top:

* two outer rails (z = 0.137..0.145 m) carry the bracket fork legs;
* a central deck (z = 0.1435..0.1475 m) carries the Piper X base;
* a rear crossbar ties the rails to the existing head-mount plate.

The arm base is moved from HeadMount's (0.20, 0, 0.145) to
(0.215, 0, 0.1475).  This keeps the CAD relation
``bracket_datum_x - arm_base_x = 39 mm`` while giving the D435 a horizontal
line of sight over the nose.  All 24 actuated joints, names, axes, limits,
inertials and meshes are otherwise identical to ``AS2W_PiperX_HeadMount``.

Run with the system Python (the one that provides OCP and trimesh)::

    python scripts/tools/build_as2w_piperx_headmount_d435.py --force

The script never writes into the source HeadMount asset.  It writes:

* ``deep_robotics_model/AS2W_PiperX_HeadMount_D435/`` (full robot asset);
* ``deep_robotics_model/前置D435低位版/urdf/`` (standalone bracket asset).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
from pathlib import Path

import numpy as np
import trimesh


REPO_ROOT = Path(__file__).resolve().parents[2]
CAD_DIR = REPO_ROOT / "deep_robotics_model" / "前置D435低位版"
DEFAULT_STEP = CAD_DIR / "AS2_H85_D435_背板.step"
DEFAULT_HEADMOUNT_URDF = (
    REPO_ROOT / "deep_robotics_model" / "AS2W_PiperX_HeadMount" / "urdf" / "AS2W_PiperX_HeadMount.urdf"
)
DEFAULT_ROBOT_DIR = REPO_ROOT / "deep_robotics_model" / "AS2W_PiperX_HeadMount_D435"
DEFAULT_BRACKET_DIR = CAD_DIR / "urdf"

ALUMINIUM_DENSITY = 2700.0  # kg/m^3, 6061-T6


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--step", type=Path, default=DEFAULT_STEP)
    parser.add_argument("--headmount-urdf", type=Path, default=DEFAULT_HEADMOUNT_URDF)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_ROBOT_DIR)
    parser.add_argument("--bracket-dir", type=Path, default=DEFAULT_BRACKET_DIR)
    parser.add_argument("--arm-base-x", type=float, default=0.215)
    parser.add_argument("--arm-base-z", type=float, default=0.1475)
    parser.add_argument("--bracket-datum-x", type=float, default=0.254)
    parser.add_argument("--bracket-datum-z", type=float, default=0.145)
    parser.add_argument("--adapter-x", type=float, default=0.205)
    parser.add_argument("--adapter-z", type=float, default=0.137)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def fmt(value: float) -> str:
    text = f"{value:.9f}".rstrip("0").rstrip(".")
    return text if text not in ("", "-0") else "0"


def triplet(values: tuple[float, float, float] | list[float]) -> str:
    return " ".join(fmt(float(v)) for v in values)


def import_step_mesh(step_path: Path, linear_deflection_mm: float = 0.02) -> trimesh.Trimesh:
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_Reader
    from OCP.StlAPI import StlAPI_Writer

    reader = STEPControl_Reader()
    if reader.ReadFile(str(step_path)) != IFSelect_RetDone:
        raise RuntimeError(f"OpenCASCADE could not read {step_path}")
    reader.TransferRoots()
    shape = reader.OneShape()
    BRepMesh_IncrementalMesh(shape, linear_deflection_mm, False, 0.25, True)

    tmp = Path(__file__).with_suffix(".tmp.stl")
    writer = StlAPI_Writer()
    writer.ASCIIMode = False
    writer.Write(shape, str(tmp))
    mesh = trimesh.load(tmp, force="mesh")
    tmp.unlink(missing_ok=True)
    return mesh


def mass_props(mesh: trimesh.Trimesh, density: float) -> dict:
    mesh.density = density
    props = mesh.mass_properties
    inertia = props.inertia
    return {
        "volume_m3": float(props.volume),
        "mass_kg": float(props.mass),
        "com_m": [float(v) for v in props.center_mass],
        "inertia_kg_m2": [[float(inertia[i, j]) for j in range(3)] for i in range(3)],
        "bounds_m": [[float(v) for v in mesh.bounds[0]], [float(v) for v in mesh.bounds[1]]],
    }


def box(extents: tuple[float, float, float], center: tuple[float, float, float]) -> trimesh.Trimesh:
    mesh = trimesh.creation.box(extents=extents)
    mesh.apply_translation(center)
    return mesh


def write_stl(mesh: trimesh.Trimesh, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(path, file_type="stl")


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


def collision_box_xml(origin: tuple[float, float, float], size: tuple[float, float, float]) -> str:
    return (
        "    <collision>\n"
        f"      <origin xyz=\"{triplet(origin)}\" rpy=\"0 0 0\" />\n"
        "      <geometry>\n"
        f"        <box size=\"{triplet(size)}\" />\n"
        "      </geometry>\n"
        "    </collision>\n"
    )


def build_bracket_asset(args: argparse.Namespace) -> tuple[dict, Path]:
    """Tessellate the STEP, write the metre-scaled STL and return its mass props."""
    raw = import_step_mesh(args.step)
    raw.apply_scale(0.001)
    raw.apply_translation((-0.187, 0.0, -0.089))
    raw.density = ALUMINIUM_DENSITY
    props = mass_props(raw, ALUMINIUM_DENSITY)

    mesh_dir = args.bracket_dir / "meshes"
    write_stl(raw, mesh_dir / "d435_bracket.STL")
    return props, mesh_dir / "d435_bracket.STL"


def build_adapter_asset(args: argparse.Namespace) -> tuple[trimesh.Trimesh, dict]:
    """Stepped aluminium adapter, mesh frame at (adapter_x, 0, adapter_z)."""
    parts = [
        # two outer rails: 69 x 26 x 8 mm
        box((0.069, 0.026, 0.008), (0.0345, 0.047, 0.004)),
        box((0.069, 0.026, 0.008), (0.0345, -0.047, 0.004)),
        # central deck: 59 x 68 x 4 mm, top flush with the arm base
        box((0.059, 0.068, 0.004), (0.0395, 0.0, 0.0085)),
        # rear crossbar: 10 x 120 x 8 mm
        box((0.010, 0.120, 0.008), (0.005, 0.0, 0.004)),
    ]
    mesh = trimesh.util.concatenate(parts)
    props = mass_props(mesh, ALUMINIUM_DENSITY)
    return mesh, props


def build_camera_asset(args: argparse.Namespace) -> tuple[trimesh.Trimesh, dict]:
    """D435 envelope 25 x 90 x 25 mm, frame at the rear-face centre."""
    mesh = box((0.025, 0.090, 0.025), (0.0125, 0.0, 0.0))
    mass = 0.072
    density = mass / float(mesh.volume)
    props = mass_props(mesh, density)
    # Make the reported mass exactly the datasheet value.
    props["mass_kg"] = mass
    return mesh, props


def bracket_link_xml(props: dict, mesh_name: str) -> str:
    return (
        "  <!-- D435 camera bracket: STEP AS2_H85_D435_背板, 6061-T6, 2.5 mm sheet. -->\n"
        "  <link name=\"d435_bracket_link\">\n"
        + inertial_xml(props)
        + "    <visual>\n"
        "      <origin xyz=\"0 0 0\" rpy=\"0 0 0\" />\n"
        "      <geometry>\n"
        f"        <mesh filename=\"./meshes/{mesh_name}\" />\n"
        "      </geometry>\n"
        + material_xml()
        + "    </visual>\n"
        + collision_box_xml((0.00365, 0.047, 0.00125), (0.0313, 0.026, 0.0025))
        + collision_box_xml((0.00365, -0.047, 0.00125), (0.0313, 0.026, 0.0025))
        + collision_box_xml((0.02125, 0.0, 0.016), (0.0025, 0.068, 0.027))
        + collision_box_xml((0.02075, 0.0, 0.00125), (0.0035, 0.068, 0.0025))
        + "  </link>\n"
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
        + "    <collision>\n"
        "      <origin xyz=\"0.0125 0 0\" rpy=\"0 0 0\" />\n"
        "      <geometry>\n"
        "        <box size=\"0.025 0.09 0.025\" />\n"
        "      </geometry>\n"
        "    </collision>\n"
        "  </link>\n"
    )


def adapter_link_xml(props: dict, mesh_name: str) -> str:
    return (
        "  <!-- Milled 6061-T6 head adapter: two rails + central deck + rear crossbar. -->\n"
        "  <link name=\"d435_head_adapter_link\">\n"
        + inertial_xml(props)
        + "    <visual>\n"
        "      <origin xyz=\"0 0 0\" rpy=\"0 0 0\" />\n"
        "      <geometry>\n"
        f"        <mesh filename=\"./meshes/{mesh_name}\" />\n"
        "      </geometry>\n"
        + material_xml(rgba="0.66 0.68 0.72 1", name="Aluminium6061")
        + "    </visual>\n"
        + collision_box_xml((0.0345, 0.047, 0.004), (0.069, 0.026, 0.008))
        + collision_box_xml((0.0345, -0.047, 0.004), (0.069, 0.026, 0.008))
        + collision_box_xml((0.0395, 0.0, 0.0085), (0.059, 0.068, 0.004))
        + collision_box_xml((0.005, 0.0, 0.004), (0.010, 0.120, 0.008))
        + "  </link>\n"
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


def insert_before_robot_close(text: str, block: str) -> str:
    idx = text.rfind("</robot>")
    if idx < 0:
        raise RuntimeError("URDF has no closing </robot>")
    return text[:idx] + block + text[idx:]


def replace_base_to_arm(text: str, xyz: tuple[float, float, float]) -> str:
    import re

    pattern = re.compile(
        r"(<joint name=\"base_to_arm\"[^>]*>.*?<origin xyz=\")[^\"]*(\"[^>]*/>)",
        re.DOTALL,
    )
    new_text, count = pattern.subn(lambda m: m.group(1) + triplet(xyz) + m.group(2), text, count=1)
    if count != 1:
        raise RuntimeError("could not locate base_to_arm origin in HeadMount URDF")
    return new_text


def build_standalone_bracket_urdf(args: argparse.Namespace, bracket: dict, camera: dict) -> Path:
    path = args.bracket_dir / "d435_bracket.urdf"
    text = (
        "<?xml version=\"1.0\"?>\n"
        "<!-- Standalone front D435 bracket. Root frame = bracket datum\n"
        "     (centre of the four M3 feet on the deck plane); +x forward, +z up. -->\n"
        "<robot name=\"d435_bracket\">\n"
        + bracket_link_xml(bracket, "d435_bracket.STL")
        + camera_link_xml(camera, "d435_camera.STL")
        + fixed_joint_xml("d435_bracket_to_camera", "d435_bracket_link", "d435_camera_link", (0.0225, 0.0, 0.019))
        + gazebo_friction_xml("d435_bracket_link", 0.60, 0.45, 1.0e6, 100.0)
        + gazebo_friction_xml("d435_camera_link", 0.50, 0.40, 1.0e6, 100.0)
        + "</robot>\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def build_robot_urdf(args: argparse.Namespace, bracket: dict, camera: dict, adapter: dict) -> Path:
    text = args.headmount_urdf.read_text(encoding="utf-8")
    text = text.replace('<robot name="AS2W_PiperX_HeadMount">', '<robot name="AS2W_PiperX_HeadMount_D435">', 1)
    header_pattern = re.compile(r"  <!-- AS2-W X \+ Piper X, head-mount variant\..*?-->", re.DOTALL)
    new_header = (
        "  <!-- AS2-W X + Piper X, HeadMount-D435 variant. base_to_arm xyz=(0.215, 0, 0.1475), rpy=(0, 0, 0).\n"
        "       The arm base is shifted forward/up to match the CAD D435 bracket datum (0.254, 0, 0.145).\n"
        "       A milled 6061 stepped adapter sits on the crowned front sensor hood; the bracket and D435\n"
        "       envelope are appended as fixed links. Piper X +x faces robot +x. -->"
    )
    text, header_count = header_pattern.subn(new_header, text, count=1)
    if header_count != 1:
        raise RuntimeError("could not locate the HeadMount URDF header comment")
    text = replace_base_to_arm(text, (args.arm_base_x, 0.0, args.arm_base_z))

    bracket_joint_xyz = (
        args.bracket_datum_x - args.adapter_x,
        0.0,
        args.bracket_datum_z - args.adapter_z,
    )
    block = (
        "\n  <!-- ===== Front D435 camera bracket + milled head adapter ===== -->\n"
        "  <!-- Arm base moved to match the bracket: bracket datum = arm base + 39 mm in x, -->\n"
        "  <!-- and both flange top and arm-base bottom are at z = 0.1475 m. -->\n"
        + adapter_link_xml(adapter, "d435_head_adapter.STL")
        + bracket_link_xml(bracket, "d435_bracket.STL")
        + camera_link_xml(camera, "d435_camera.STL")
        + fixed_joint_xml(
            "base_to_d435_head_adapter",
            "base_link",
            "d435_head_adapter_link",
            (args.adapter_x, 0.0, args.adapter_z),
        )
        + fixed_joint_xml(
            "d435_head_adapter_to_bracket",
            "d435_head_adapter_link",
            "d435_bracket_link",
            bracket_joint_xyz,
        )
        + fixed_joint_xml(
            "d435_bracket_to_camera",
            "d435_bracket_link",
            "d435_camera_link",
            (0.0225, 0.0, 0.019),
        )
        + gazebo_friction_xml("d435_head_adapter_link", 0.60, 0.45, 1.0e6, 100.0)
        + gazebo_friction_xml("d435_bracket_link", 0.60, 0.45, 1.0e6, 100.0)
        + gazebo_friction_xml("d435_camera_link", 0.50, 0.40, 1.0e6, 100.0)
    )
    text = insert_before_robot_close(text, block)

    out_urdf = args.out_dir / "urdf" / "AS2W_PiperX_HeadMount_D435.urdf"
    out_urdf.parent.mkdir(parents=True, exist_ok=True)
    out_urdf.write_text(text, encoding="utf-8")
    return out_urdf


def main() -> None:
    args = parse_args()
    if args.out_dir.exists() and not args.force:
        raise SystemExit(f"{args.out_dir} exists; pass --force to overwrite")

    bracket, bracket_stl = build_bracket_asset(args)
    adapter_mesh, adapter = build_adapter_asset(args)
    camera_mesh, camera = build_camera_asset(args)

    # Robot asset directory.
    if args.out_dir.exists():
        shutil.rmtree(args.out_dir)
    mesh_dir = args.out_dir / "urdf" / "meshes"
    mesh_dir.mkdir(parents=True)
    source_mesh_dir = args.headmount_urdf.parent / "meshes"
    for source in sorted(source_mesh_dir.glob("*.STL")):
        shutil.copy2(source, mesh_dir / source.name)
    shutil.copy2(bracket_stl, mesh_dir / "d435_bracket.STL")
    write_stl(adapter_mesh, mesh_dir / "d435_head_adapter.STL")
    write_stl(camera_mesh, mesh_dir / "d435_camera.STL")

    # Standalone bracket asset (same meshes, relative to the CAD folder).
    write_stl(camera_mesh, args.bracket_dir / "meshes" / "d435_camera.STL")
    write_stl(adapter_mesh, args.bracket_dir / "meshes" / "d435_head_adapter.STL")

    robot_urdf = build_robot_urdf(args, bracket, camera, adapter)
    bracket_urdf = build_standalone_bracket_urdf(args, bracket, camera)

    metrics = {
        "source_step": str(args.step.relative_to(REPO_ROOT)),
        "density_kg_m3": ALUMINIUM_DENSITY,
        "bracket": bracket,
        "head_adapter": adapter,
        "camera": camera,
        "mount": {
            "arm_base_xyz_m": [args.arm_base_x, 0.0, args.arm_base_z],
            "bracket_datum_xyz_m": [args.bracket_datum_x, 0.0, args.bracket_datum_z],
            "adapter_origin_xyz_m": [args.adapter_x, 0.0, args.adapter_z],
            "bracket_datum_minus_arm_base_x_m": args.bracket_datum_x - args.arm_base_x,
        },
    }
    metrics_path = args.out_dir / "d435_mass_properties.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    total = bracket["mass_kg"] + adapter["mass_kg"] + camera["mass_kg"]
    print(f"bracket  {bracket['mass_kg'] * 1000:8.2f} g")
    print(f"adapter  {adapter['mass_kg'] * 1000:8.2f} g")
    print(f"camera   {camera['mass_kg'] * 1000:8.2f} g")
    print(f"total    {total * 1000:8.2f} g")
    print(f"robot URDF   : {robot_urdf.relative_to(REPO_ROOT)}")
    print(f"bracket URDF : {bracket_urdf.relative_to(REPO_ROOT)}")
    print(f"metrics      : {metrics_path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()

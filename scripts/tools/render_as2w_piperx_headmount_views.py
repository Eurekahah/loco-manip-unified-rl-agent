"""Render inspection images for the AS2-W X + Piper X head-mount variant.

This is a lightweight, offline VTK renderer (no Isaac Sim startup). It parses the
URDF, applies forward kinematics for a chosen pose, and renders four orthographic
views plus an annotated side detail of the head mount.

Example:

    python scripts/tools/render_as2w_piperx_headmount_views.py
"""

from __future__ import annotations

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh
import vtk
from PIL import Image, ImageDraw, ImageFont
from vtk.util.numpy_support import numpy_to_vtk
from vtk.util.numpy_support import numpy_to_vtkIdTypeArray


REPO_ROOT = Path(__file__).resolve().parents[2]
RIGID_DIR = REPO_ROOT / "deep_robotics_model" / "AS2W_PiperX_HeadMount"
FLEX_DIR = REPO_ROOT / "deep_robotics_model" / "AS2W_PiperX_HeadMount_Flex"
D435_DIR = REPO_ROOT / "deep_robotics_model" / "AS2W_PiperX_HeadMount_D435"
H85D435_DIR = REPO_ROOT / "deep_robotics_model" / "AS2W_PiperX_HeadMount_H85D435"

VARIANTS = {
    "rigid": {
        "urdf": RIGID_DIR / "urdf" / "AS2W_PiperX_HeadMount.urdf",
        "views": REPO_ROOT / "docs" / "imgs" / "as2w_piperx_headmount_views.png",
        "detail": REPO_ROOT / "docs" / "imgs" / "as2w_piperx_headmount_side_detail.png",
        "profile": REPO_ROOT / "docs" / "imgs" / "as2w_piperx_headmount_profile.png",
        "title": "AS2-W X + Piper X  |  rigid head-mount variant  (base_to_arm xyz = 0.20, 0, 0.145 m)",
        "legend": "gray = AS2-W X body / wheels      red = Piper X base plate (mount)      orange = Piper X arm      teal = JT128 lidar",
    },
    "flex": {
        "urdf": FLEX_DIR / "urdf" / "AS2W_PiperX_HeadMount_Flex.urdf",
        "views": REPO_ROOT / "docs" / "imgs" / "as2w_piperx_headmount_flex_views.png",
        "detail": REPO_ROOT / "docs" / "imgs" / "as2w_piperx_headmount_flex_side_detail.png",
        "profile": REPO_ROOT / "docs" / "imgs" / "as2w_piperx_headmount_flex_profile.png",
        "title": "AS2-W X + Piper X  |  head-mount + 6-DOF passive compliance at the six-bolt deck",
        "legend": "gray = AS2-W X body      blue = aluminum bracket (riser + top plate)      red = Piper X base plate      orange = arm      teal = lidar",
    },
    "d435": {
        "urdf": D435_DIR / "urdf" / "AS2W_PiperX_HeadMount_D435.urdf",
        "views": REPO_ROOT / "docs" / "imgs" / "as2w_piperx_headmount_d435_views.png",
        "detail": REPO_ROOT / "docs" / "imgs" / "as2w_piperx_headmount_d435_side_detail.png",
        "profile": REPO_ROOT / "docs" / "imgs" / "as2w_piperx_headmount_d435_profile.png",
        "title": "AS2-W X + Piper X + front D435  |  base_to_arm xyz = 0.215, 0, 0.1475 m",
        "legend": "gray = AS2-W X body / JT128      red = Piper X base      orange = arm      blue = milled 6061 adapter + bracket      black = D435 25 x 90 x 25 mm envelope",
    },
    "h85d435": {
        "urdf": H85D435_DIR / "urdf" / "AS2W_PiperX_HeadMount_H85D435.urdf",
        "views": REPO_ROOT / "docs" / "imgs" / "as2w_piperx_headmount_h85d435_views.png",
        "detail": REPO_ROOT / "docs" / "imgs" / "as2w_piperx_headmount_h85d435_side_detail.png",
        "profile": REPO_ROOT / "docs" / "imgs" / "as2w_piperx_headmount_h85d435_profile.png",
        "title": "AS2-W X + Piper X + full AS2_H85_D435 platform  |  arm base xyz = 0.203, 0, 0.1793 m",
        "legend": "gray = AS2-W X body / JT128      red = Piper X base      orange = arm      steel blue = full milled 6061-T6 H85 platform      dark blue = D435 backplate      black = D435 25 x 90 x 25 mm envelope",
    },
}

READY_JOINT_POS = {"arm_joint2": 0.5, "arm_joint3": -0.5}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", choices=sorted(VARIANTS), default="rigid")
    parser.add_argument("--urdf", type=Path, default=None)
    parser.add_argument("--views-out", type=Path, default=None)
    parser.add_argument("--detail-out", type=Path, default=None)
    parser.add_argument("--profile-out", type=Path, default=None)
    parser.add_argument("--width", type=int, default=880)
    parser.add_argument("--height", type=int, default=760)
    args = parser.parse_args()
    spec = VARIANTS[args.variant]
    args.urdf = args.urdf or spec["urdf"]
    args.views_out = args.views_out or spec["views"]
    args.detail_out = args.detail_out or spec["detail"]
    args.profile_out = args.profile_out or spec["profile"]
    args.title = spec["title"]
    args.legend = spec["legend"]
    return args


def rpy_matrix(rpy: str) -> np.ndarray:
    roll, pitch, yaw = (float(v) for v in rpy.split())
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def origin_matrix(element: ET.Element | None) -> np.ndarray:
    transform = np.eye(4)
    if element is None:
        return transform
    xyz = np.array([float(v) for v in element.get("xyz", "0 0 0").split()])
    transform[:3, :3] = rpy_matrix(element.get("rpy", "0 0 0"))
    transform[:3, 3] = xyz
    return transform


def axis_rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    c, s = np.cos(angle), np.sin(angle)
    one_c = 1.0 - c
    rotation = np.array(
        [
            [c + x * x * one_c, x * y * one_c - z * s, x * z * one_c + y * s],
            [y * x * one_c + z * s, c + y * y * one_c, y * z * one_c - x * s],
            [z * x * one_c - y * s, z * y * one_c + x * s, c + z * z * one_c],
        ]
    )
    transform = np.eye(4)
    transform[:3, :3] = rotation
    return transform


def joint_motion(joint: ET.Element, q: float) -> np.ndarray:
    joint_type = joint.get("type")
    if joint_type in ("fixed", "floating"):
        return np.eye(4)
    axis_element = joint.find("axis")
    axis = np.array([1.0, 0.0, 0.0])
    if axis_element is not None:
        axis = np.array([float(v) for v in axis_element.get("xyz", "1 0 0").split()])
    if joint_type in ("revolute", "continuous"):
        return axis_rotation(axis, q)
    if joint_type == "prismatic":
        transform = np.eye(4)
        transform[:3, 3] = axis / np.linalg.norm(axis) * q
        return transform
    return np.eye(4)


def forward_kinematics(root: ET.Element, joint_pos: dict[str, float]) -> dict[str, np.ndarray]:
    joints = {joint.get("name"): joint for joint in root.findall("joint")}
    children: dict[str, list[tuple[str, ET.Element]]] = {}
    child_links = set()
    for joint in joints.values():
        parent = joint.find("parent").get("link")
        child = joint.find("child").get("link")
        children.setdefault(parent, []).append((child, joint))
        child_links.add(child)
    roots = [link.get("name") for link in root.findall("link") if link.get("name") not in child_links]
    if len(roots) != 1:
        raise ValueError(f"expected a single root link, got {roots}")
    transforms = {roots[0]: np.eye(4)}
    queue = [roots[0]]
    while queue:
        parent = queue.pop(0)
        for child, joint in children.get(parent, []):
            q = joint_pos.get(joint.get("name"), 0.0)
            transforms[child] = transforms[parent] @ origin_matrix(joint.find("origin")) @ joint_motion(joint, q)
            queue.append(child)
    return transforms


def load_link_geometries(urdf: Path, root: ET.Element) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Return (link name, vertices, faces) for every visual mesh."""
    geometries: list[tuple[str, np.ndarray, np.ndarray]] = []
    mesh_cache: dict[Path, trimesh.Trimesh] = {}
    for link in root.findall("link"):
        link_name = link.get("name")
        for visual in link.findall("visual"):
            mesh = visual.find("geometry/mesh")
            box = visual.find("geometry/box")
            cylinder = visual.find("geometry/cylinder")
            if mesh is not None:
                filename = mesh.get("filename")
                path = (urdf.parent / filename).resolve()
                if path not in mesh_cache:
                    loaded = trimesh.load(path, force="mesh")
                    if isinstance(loaded, trimesh.Scene):
                        loaded = loaded.dump(concatenate=True)
                    mesh_cache[path] = loaded
                geometry = mesh_cache[path]
                scale = np.array([float(v) for v in mesh.get("scale", "1 1 1").split()])
                vertices = np.asarray(geometry.vertices, dtype=np.float64) * scale
                faces = np.asarray(geometry.faces, dtype=np.int64)
            elif box is not None:
                size = np.array([float(v) for v in box.get("size").split()])
                geometry = trimesh.creation.box(extents=size)
                vertices = np.asarray(geometry.vertices, dtype=np.float64)
                faces = np.asarray(geometry.faces, dtype=np.int64)
            elif cylinder is not None:
                radius = float(cylinder.get("radius"))
                length = float(cylinder.get("length"))
                geometry = trimesh.creation.cylinder(radius=radius, height=length, sections=40)
                vertices = np.asarray(geometry.vertices, dtype=np.float64)
                faces = np.asarray(geometry.faces, dtype=np.int64)
            else:
                continue
            transform = origin_matrix(visual.find("origin"))
            vertices = vertices @ transform[:3, :3].T + transform[:3, 3]
            geometries.append((link_name, vertices, faces))
    return geometries


def actor_for_geometry(vertices: np.ndarray, faces: np.ndarray, color: tuple[float, float, float], opacity: float) -> vtk.vtkActor:
    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(vertices.astype(np.float64), deep=True))
    cells = vtk.vtkCellArray()
    cells.SetData(3, numpy_to_vtkIdTypeArray(faces.astype(np.int64).ravel(), deep=True))
    polydata = vtk.vtkPolyData()
    polydata.SetPoints(points)
    polydata.SetPolys(cells)
    normals = vtk.vtkPolyDataNormals()
    normals.SetInputData(polydata)
    normals.ComputePointNormalsOn()
    normals.ConsistencyOn()
    normals.SplittingOff()
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(normals.GetOutputPort())
    mapper.ScalarVisibilityOff()
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    prop = actor.GetProperty()
    prop.SetColor(*color)
    prop.SetOpacity(opacity)
    prop.SetAmbient(0.25)
    prop.SetDiffuse(0.75)
    prop.SetSpecular(0.18)
    prop.SetSpecularPower(24.0)
    return actor


def color_for(link_name: str) -> tuple[tuple[float, float, float], float]:
    if link_name == "bracket_link":
        return (0.20, 0.42, 0.78), 1.0
    if link_name == "arm_base_link":
        return (0.92, 0.16, 0.12), 1.0
    if link_name == "d435_head_adapter_link":
        return (0.24, 0.48, 0.82), 1.0
    if link_name == "d435_bracket_link":
        return (0.12, 0.32, 0.68), 1.0
    if link_name == "d435_camera_link":
        return (0.09, 0.10, 0.12), 1.0
    if link_name == "h85_platform_link":
        return (0.18, 0.48, 0.68), 1.0
    if link_name.startswith("arm_link"):
        return (0.90, 0.48, 0.12), 1.0
    if link_name.startswith("gripper_"):
        return (0.72, 0.24, 0.10), 1.0
    if link_name == "JT128":
        return (0.05, 0.60, 0.62), 1.0
    return (0.62, 0.65, 0.69), 1.0


def build_renderer(
    geometries: list[tuple[str, np.ndarray, np.ndarray]],
    transforms: dict[str, np.ndarray],
    ground_z: float,
) -> tuple[vtk.vtkRenderer, vtk.vtkRenderWindow, list[tuple[str, np.ndarray, np.ndarray]]]:
    world_geometries: list[tuple[str, np.ndarray, np.ndarray]] = []
    for link_name, vertices, faces in geometries:
        transform = transforms[link_name]
        world_vertices = vertices @ transform[:3, :3].T + transform[:3, 3]
        world_geometries.append((link_name, world_vertices, faces))

    renderer = vtk.vtkRenderer()
    renderer.SetBackground(1.0, 1.0, 1.0)
    renderer.SetUseDepthPeeling(True)
    renderer.SetMaximumNumberOfPeels(8)
    renderer.SetOcclusionRatio(0.0)

    render_window = vtk.vtkRenderWindow()
    render_window.SetOffScreenRendering(1)
    render_window.SetAlphaBitPlanes(1)
    render_window.SetMultiSamples(0)
    render_window.AddRenderer(renderer)

    ground = vtk.vtkPlaneSource()
    ground.SetOrigin(-1.5, -1.5, ground_z)
    ground.SetPoint1(1.5, -1.5, ground_z)
    ground.SetPoint2(-1.5, 1.5, ground_z)
    ground.SetXResolution(12)
    ground.SetYResolution(12)
    ground_mapper = vtk.vtkPolyDataMapper()
    ground_mapper.SetInputConnection(ground.GetOutputPort())
    ground_actor = vtk.vtkActor()
    ground_actor.SetMapper(ground_mapper)
    ground_actor.GetProperty().SetColor(0.93, 0.94, 0.95)
    ground_actor.GetProperty().SetAmbient(0.75)
    ground_actor.GetProperty().SetDiffuse(0.25)
    renderer.AddActor(ground_actor)

    for link_name, world_vertices, faces in world_geometries:
        color, opacity = color_for(link_name)
        renderer.AddActor(actor_for_geometry(world_vertices, faces, color, opacity))

    key_light = vtk.vtkLight()
    key_light.SetPosition(2.0, -2.5, 3.0)
    key_light.SetFocalPoint(0.1, 0.0, 0.3)
    key_light.SetIntensity(0.85)
    renderer.AddLight(key_light)
    fill_light = vtk.vtkLight()
    fill_light.SetPosition(-2.0, -1.0, 1.0)
    fill_light.SetFocalPoint(0.1, 0.0, 0.3)
    fill_light.SetIntensity(0.45)
    renderer.AddLight(fill_light)
    renderer.LightFollowCameraOn()
    return renderer, render_window, world_geometries


def bounds_of(world_geometries: list[tuple[str, np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    mins = np.full(3, np.inf)
    maxs = np.full(3, -np.inf)
    for _, vertices, _ in world_geometries:
        mins = np.minimum(mins, vertices.min(axis=0))
        maxs = np.maximum(maxs, vertices.max(axis=0))
    return mins, maxs


def setup_camera(renderer: vtk.vtkRenderer, center: np.ndarray, position: np.ndarray, up: np.ndarray, parallel_scale: float) -> None:
    camera = renderer.GetActiveCamera()
    camera.SetFocalPoint(*center)
    camera.SetPosition(*position)
    camera.SetViewUp(*up)
    camera.ParallelProjectionOn()
    camera.SetParallelScale(parallel_scale)
    camera.SetClippingRange(0.01, 20.0)


def render_to_png(render_window: vtk.vtkRenderWindow, path: Path) -> None:
    render_window.Render()
    window_to_image = vtk.vtkWindowToImageFilter()
    window_to_image.SetInput(render_window)
    window_to_image.SetInputBufferTypeToRGB()
    window_to_image.ReadFrontBufferOff()
    window_to_image.Update()
    writer = vtk.vtkPNGWriter()
    writer.SetFileName(str(path))
    writer.SetInputConnection(window_to_image.GetOutputPort())
    writer.Write()


def view_parameters(
    mins: np.ndarray,
    maxs: np.ndarray,
    view: str,
    aspect: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    center = (mins + maxs) / 2.0
    extent = maxs - mins
    distance = float(extent.max() * 4.0 + 1.0)
    if view == "side":
        position = center + np.array([0.0, -distance, 0.0])
        up = np.array([0.0, 0.0, 1.0])
        vertical = extent[2]
        horizontal = extent[0]
    elif view == "front":
        position = center + np.array([distance, 0.0, 0.0])
        up = np.array([0.0, 0.0, 1.0])
        vertical = extent[2]
        horizontal = extent[1]
    elif view == "top":
        position = center + np.array([0.0, 0.0, distance])
        up = np.array([0.0, 1.0, 0.0])
        vertical = extent[1]
        horizontal = extent[0]
    else:
        position = center + np.array([0.85, -1.0, 0.72]) * distance * 0.55
        up = np.array([0.0, 0.0, 1.0])
        vertical = extent[2]
        horizontal = extent[0] + extent[1]
    parallel_scale = max(vertical * 0.5, horizontal * 0.5 / aspect) * 1.16
    return center, position, up, parallel_scale


def load_font(size: int) -> ImageFont.ImageFont:
    for name in ("arial.ttf", "segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def render_pose(
    root: ET.Element,
    geometries: list[tuple[str, np.ndarray, np.ndarray]],
    joint_pos: dict[str, float],
    width: int,
    height: int,
    temp_dir: Path,
) -> list[Image.Image]:
    transforms = forward_kinematics(root, joint_pos)
    min_z = min(
        (vertices @ transforms[link][:3, :3].T + transforms[link][:3, 3])[:, 2].min()
        for link, vertices, _ in geometries
    )
    root_shift = np.eye(4)
    root_shift[2, 3] = -min_z
    transforms = {link: root_shift @ transform for link, transform in transforms.items()}

    renderer, render_window, world_geometries = build_renderer(geometries, transforms, ground_z=0.0)
    render_window.SetSize(width, height)
    mins, maxs = bounds_of(world_geometries)
    aspect = width / height
    images: list[Image.Image] = []
    for view in ("iso", "side", "front", "top"):
        center, position, up, scale = view_parameters(mins, maxs, view, aspect)
        setup_camera(renderer, center, position, up, scale)
        temp_path = temp_dir / f"{view}.png"
        render_to_png(render_window, temp_path)
        images.append(Image.open(temp_path).convert("RGB"))
    render_window.Finalize()
    return images


def compose_views(rows: list[tuple[str, list[Image.Image]]], out: Path, title: str, legend: str) -> None:
    width, height = rows[0][1][0].size
    label_height = 46
    title_height = 86
    legend_height = 62
    canvas = Image.new("RGB", (width * 4, title_height + (height + label_height) * len(rows) + legend_height), "white")
    draw = ImageDraw.Draw(canvas)
    title_font = load_font(30)
    label_font = load_font(22)
    legend_font = load_font(20)
    draw.text(
        (24, 20),
        title,
        fill=(24, 24, 24),
        font=title_font,
    )
    view_names = ["iso (front-right)", "side (+x -> right)", "front (looking back)", "top (+x -> right)"]
    for row_index, (row_label, images) in enumerate(rows):
        y0 = title_height + row_index * (height + label_height)
        for col_index, image in enumerate(images):
            x0 = col_index * width
            canvas.paste(image, (x0, y0 + label_height))
            draw.text((x0 + 12, y0 + 10), f"{row_label}  |  {view_names[col_index]}", fill=(36, 36, 36), font=label_font)
    legend_y = title_height + (height + label_height) * len(rows) + 10
    draw.text(
        (24, legend_y),
        legend,
        fill=(52, 52, 52),
        font=legend_font,
    )
    draw.text(
        (24, legend_y + 28),
        "Ground plane is only for visual reference; the URDF root is shifted so the lowest wheel point touches z = 0.",
        fill=(90, 90, 90),
        font=legend_font,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)


def render_side_detail(
    root: ET.Element,
    geometries: list[tuple[str, np.ndarray, np.ndarray]],
    out: Path,
    width: int = 1400,
    height: int = 1000,
    temp_dir: Path | None = None,
) -> None:
    transforms = forward_kinematics(root, {})
    min_z = min(
        (vertices @ transforms[link][:3, :3].T + transforms[link][:3, 3])[:, 2].min()
        for link, vertices, _ in geometries
    )
    root_shift = np.eye(4)
    root_shift[2, 3] = -min_z
    transforms = {link: root_shift @ transform for link, transform in transforms.items()}
    renderer, render_window, _ = build_renderer(geometries, transforms, ground_z=0.0)
    render_window.SetSize(width, height)
    base_z = root_shift[2, 3]
    center = np.array([0.20, 0.0, base_z + 0.225])
    position = center + np.array([0.0, -3.0, 0.0])
    setup_camera(renderer, center, position, np.array([0.0, 0.0, 1.0]), 0.27)
    temp_path = temp_dir / "side_detail.png"
    render_to_png(render_window, temp_path)
    render_window.Finalize()

    image = Image.open(temp_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    font = load_font(24)
    small = load_font(19)
    draw.text((30, 26), "Head-mount side detail (zero joint pose, base_link frame)", fill=(20, 20, 20), font=font)
    draw.text(
        (30, 60),
        "red = Piper X base plate; gray = AS2-W front sensor hood ('head'); aluminum bracket not modeled yet",
        fill=(60, 60, 60),
        font=small,
    )

    renderer.SetWorldPoint(0.2, 0.0, 0.1326 + base_z, 1.0)
    renderer.WorldToDisplay()
    head_disp = renderer.GetDisplayPoint()
    renderer.SetWorldPoint(0.2, 0.0, 0.145 + base_z, 1.0)
    renderer.WorldToDisplay()
    mount_disp = renderer.GetDisplayPoint()
    head_x, head_y = head_disp[0], height - head_disp[1]
    mount_x, mount_y = mount_disp[0], height - mount_disp[1]
    arrow_x = int(mount_x)
    draw.line([(arrow_x, head_y), (arrow_x, mount_y)], fill=(0, 90, 200), width=3)
    draw.line([(arrow_x - 10, head_y), (arrow_x + 10, head_y)], fill=(0, 90, 200), width=3)
    draw.line([(arrow_x - 10, mount_y), (arrow_x + 10, mount_y)], fill=(0, 90, 200), width=3)
    label_x = arrow_x + 18
    label_y = (head_y + mount_y) / 2 - 14
    draw.rectangle([label_x - 6, label_y - 4, label_x + 170, label_y + 26], fill=(255, 255, 255))
    draw.text((label_x, label_y), "min 12.4 mm clear", fill=(0, 70, 170), font=small)
    draw.rectangle([18, height - 52, width - 18, height - 10], fill=(255, 255, 255))
    draw.text(
        (30, height - 42),
        "Mount plane z = 0.145 m; head apex z = 0.1326 m; plate footprint x = 0.1415..0.24 m.",
        fill=(80, 80, 80),
        font=small,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    image.save(out)


def render_side_detail_flex(
    root: ET.Element,
    geometries: list[tuple[str, np.ndarray, np.ndarray]],
    out: Path,
    width: int = 1400,
    height: int = 1000,
    temp_dir: Path | None = None,
) -> None:
    transforms = forward_kinematics(root, {})
    min_z = min(
        (vertices @ transforms[link][:3, :3].T + transforms[link][:3, 3])[:, 2].min()
        for link, vertices, _ in geometries
    )
    root_shift = np.eye(4)
    root_shift[2, 3] = -min_z
    transforms = {link: root_shift @ transform for link, transform in transforms.items()}
    renderer, render_window, _ = build_renderer(geometries, transforms, ground_z=0.0)
    render_window.SetSize(width, height)
    base_z = root_shift[2, 3]
    center = np.array([0.115, 0.0, base_z + 0.152])
    position = center + np.array([0.0, -3.0, 0.0])
    setup_camera(renderer, center, position, np.array([0.0, 0.0, 1.0]), 0.118)
    temp_path = temp_dir / "flex_side_detail.png"
    render_to_png(render_window, temp_path)
    render_window.Finalize()

    image = Image.open(temp_path).convert("RGB")
    panel = 560
    canvas = Image.new("RGB", (width + panel, height), "white")
    canvas.paste(image, (0, 0))
    draw = ImageDraw.Draw(canvas)
    title_font = load_font(26)
    label_font = load_font(17)
    body_font = load_font(16)

    def display_y(world_z: float) -> float:
        renderer.SetWorldPoint(0.10, 0.0, world_z + base_z, 1.0)
        renderer.WorldToDisplay()
        return height - renderer.GetDisplayPoint()[1]

    guides = [
        (0.1450, (196, 34, 24), "arm base plate  z = 0.1450", -2),
        (0.1370, (32, 82, 176), "bracket plate underside  z = 0.1370", -2),
        (0.13266, (12, 128, 60), "head apex  z = 0.13266  (+4.3 mm)", 14),
        (0.0798, (96, 96, 96), "six-bolt mount plane  z = 0.0798", -16),
        (0.0760, (150, 150, 150), "deck surface  z = 0.0760", 6),
    ]
    for world_z, color, label, dy in guides:
        y = display_y(world_z)
        draw.line([(28, y), (width + 6, y)], fill=color, width=2)
        draw.text((width + 18, y + dy), label, fill=color, font=label_font)

    x0 = width + 18
    draw.text((x0, 16), "FLEX HEAD MOUNT", fill=(20, 20, 20), font=title_font)
    draw.text((x0, 50), "zero pose, side view (+x -> right)", fill=(90, 90, 90), font=label_font)
    draw.text((x0, 92), "blue = aluminum bracket", fill=(32, 82, 176), font=body_font)
    draw.text((x0, 116), "red = Piper X base plate", fill=(196, 34, 24), font=body_font)
    draw.text((x0, 140), "teal = JT128 lidar", fill=(10, 120, 124), font=body_font)
    draw.text((x0, 172), "6 compliance stages are", fill=(80, 80, 80), font=body_font)
    draw.text((x0, 194), "massless URDF frames", fill=(80, 80, 80), font=body_font)

    draw.rectangle([16, height - 92, width - 16, height - 12], fill=(255, 255, 255))
    draw.text(
        (28, height - 82),
        "Passive travel: +/-4 mm translation, +/-0.035 rad rotation.",
        fill=(80, 80, 80),
        font=body_font,
    )
    draw.text(
        (28, height - 56),
        "Stiffness/damping values are placeholders pending bench measurement.",
        fill=(80, 80, 80),
        font=body_font,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)


def render_side_detail_d435(
    root: ET.Element,
    geometries: list[tuple[str, np.ndarray, np.ndarray]],
    out: Path,
    width: int = 1500,
    height: int = 1000,
    temp_dir: Path | None = None,
) -> None:
    transforms = forward_kinematics(root, {})
    min_z = min(
        (vertices @ transforms[link][:3, :3].T + transforms[link][:3, 3])[:, 2].min()
        for link, vertices, _ in geometries
    )
    root_shift = np.eye(4)
    root_shift[2, 3] = -min_z
    transforms = {link: root_shift @ transform for link, transform in transforms.items()}
    renderer, render_window, _ = build_renderer(geometries, transforms, ground_z=0.0)
    render_window.SetSize(width, height)
    base_z = root_shift[2, 3]
    center = np.array([0.23, 0.0, base_z + 0.155])
    position = center + np.array([0.0, -3.0, 0.0])
    setup_camera(renderer, center, position, np.array([0.0, 0.0, 1.0]), 0.115)
    temp_path = temp_dir / "d435_side_detail.png"
    render_to_png(render_window, temp_path)
    render_window.Finalize()

    image = Image.open(temp_path).convert("RGB")
    panel = 610
    canvas = Image.new("RGB", (width + panel, height), "white")
    canvas.paste(image, (0, 0))
    draw = ImageDraw.Draw(canvas)
    title_font = load_font(26)
    label_font = load_font(17)
    body_font = load_font(16)
    small_font = load_font(14)

    def display_xy(x: float, z: float) -> tuple[float, float]:
        renderer.SetWorldPoint(x, 0.0, z + base_z, 1.0)
        renderer.WorldToDisplay()
        point = renderer.GetDisplayPoint()
        return point[0], height - point[1]

    guides = [
        (0.13266, (12, 128, 60), "head apex  z = 0.1327", 9),
        (0.13700, (190, 120, 10), "adapter underside  z = 0.1370", -5),
        (0.14500, (32, 82, 176), "rail top / bracket foot underside  z = 0.1450", 9),
        (0.14750, (196, 34, 24), "arm base underside  z = 0.1475", -5),
        (0.15150, (40, 40, 40), "camera bottom  z = 0.1515", 9),
        (0.17650, (40, 40, 40), "camera top  z = 0.1765", -5),
    ]
    for world_z, color, label, dy in guides:
        _, y = display_xy(0.10, world_z)
        draw.line([(24, y), (width + 6, y)], fill=color, width=2)
        draw.text((width + 18, y + dy), label, fill=color, font=label_font)

    p_low = display_xy(0.206, 0.13266)
    p_high = display_xy(0.206, 0.13700)
    draw.line([p_low, p_high], fill=(190, 120, 10), width=4)
    draw.line([(p_low[0] - 9, p_low[1]), (p_low[0] + 9, p_low[1])], fill=(190, 120, 10), width=2)
    draw.line([(p_high[0] - 9, p_high[1]), (p_high[0] + 9, p_high[1])], fill=(190, 120, 10), width=2)
    draw.text((p_low[0] + 16, (p_low[1] + p_high[1]) * 0.5 - 8), "4.6 mm min clearance", fill=(150, 90, 0), font=small_font)

    x0 = width + 18
    draw.text((x0, 16), "D435 LOW BRACKET", fill=(20, 20, 20), font=title_font)
    draw.text((x0, 50), "zero pose, side view (+x -> right)", fill=(90, 90, 90), font=label_font)
    draw.text((x0, 92), "light blue = milled 6061 head adapter", fill=(32, 82, 176), font=body_font)
    draw.text((x0, 116), "dark blue = original D435 folded bracket", fill=(20, 60, 135), font=body_font)
    draw.text((x0, 140), "black = D435 simplified 25 x 90 x 25 mm", fill=(40, 40, 40), font=body_font)
    draw.text((x0, 164), "red = Piper X base plate", fill=(196, 34, 24), font=body_font)
    draw.line([(x0, 196), (width + panel - 18, 196)], fill=(210, 210, 210), width=1)
    facts = [
        "Arm base x = 0.2150 m after matching the CAD bracket.",
        "Bracket datum x = 0.2540 m; datum - arm base = 39.0 mm.",
        "Adapter footprint x = 0.205..0.274, z = 0.1370..0.1475 m.",
        "Bracket fork feet: 31.3 x 26 x 2.5 mm at y = +/-47 mm.",
        "Camera rear face x = 0.2765 m; lens looks along +X.",
        "Camera envelope: x = 0.2765..0.3015, z = 0.1515..0.1765 m.",
        "Adapter mass 146.75 g, bracket 21.93 g, camera 72 g.",
    ]
    for index, text in enumerate(facts):
        draw.text((x0, 206 + index * 26), text, fill=(70, 70, 70), font=body_font)
    draw.rectangle([x0, 430, width + panel - 18, 570], fill=(246, 247, 249), outline=(210, 214, 220))
    notes = [
        "Fixed-joint model: milled aluminum is treated as rigid.",
        "Friction is imposed by the D435 event term at startup:",
        "adapter/bracket mu = 0.60 / 0.45; camera = 0.50 / 0.40.",
        "Screws and cable strain relief are not modeled.",
    ]
    for index, text in enumerate(notes):
        draw.text((x0 + 10, 442 + index * 28), text, fill=(60, 65, 72), font=small_font)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)


def plot_head_profile_d435(urdf: Path, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mesh = trimesh.load(urdf.parent / "meshes" / "base_link.STL", force="mesh")
    xs = np.arange(-0.18, 0.341, 0.005)
    plt.figure(figsize=(10, 4.8), dpi=160)
    for y, style, label in ((0.0, "-", "base_link top, y = 0"), (0.04, "--", "base_link top, y = +/-0.04")):
        origin = np.c_[xs, np.full_like(xs, y), np.ones_like(xs)]
        directions = np.tile([0.0, 0.0, -1.0], (len(xs), 1))
        locations, ray_indices, _ = mesh.ray.intersects_location(origin, directions, multiple_hits=False)
        z = np.full(len(xs), np.nan)
        z[ray_indices] = locations[:, 2]
        plt.plot(xs, z, style, color="#3b5b8c", linewidth=1.8, label=label)

    ax = plt.gca()
    ax.add_patch(plt.Rectangle((0.205, 0.1370), 0.069, 0.0105, facecolor="#6f9adb", alpha=0.70, edgecolor="#2859a8"))
    ax.add_patch(plt.Rectangle((0.242, 0.1450), 0.0345, 0.0295, facecolor="#3767b6", alpha=0.58, edgecolor="#173f82"))
    ax.add_patch(plt.Rectangle((0.2765, 0.1515), 0.0250, 0.0250, facecolor="#22252b", alpha=0.72, edgecolor="#111111"))
    ax.axvline(0.215, color="#c0261a", linewidth=1.4, linestyle="--")
    ax.axvline(0.254, color="#2859a8", linewidth=1.4, linestyle="--")
    ax.annotate(
        "",
        xy=(0.215, 0.193),
        xytext=(0.254, 0.193),
        arrowprops={"arrowstyle": "<->", "color": "#5b5b5b"},
    )
    ax.text(0.2345, 0.198, "39 mm", ha="center", fontsize=9, color="#404040")
    ax.annotate(
        "4.6 mm min\nclearance",
        xy=(0.206, 0.1350),
        xytext=(0.105, 0.151),
        arrowprops={"arrowstyle": "->", "color": "#a56a00"},
        fontsize=9,
        color="#8a5800",
    )
    ax.annotate(
        "milled head adapter\nx = 0.205..0.274, z = 0.1370..0.1475",
        xy=(0.239, 0.142),
        xytext=(0.005, 0.170),
        arrowprops={"arrowstyle": "->", "color": "#2859a8"},
        fontsize=8,
        color="#214f96",
    )
    ax.annotate(
        "D435 bracket\nx = 0.242..0.2765\nz = 0.1450..0.1745",
        xy=(0.267, 0.166),
        xytext=(0.250, 0.230),
        va="top",
        arrowprops={"arrowstyle": "->", "color": "#173f82"},
        bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": "none", "alpha": 0.9},
        fontsize=8,
        color="#173f82",
    )
    ax.annotate(
        "D435 envelope\n25 x 90 x 25 mm",
        xy=(0.289, 0.164),
        xytext=(0.315, 0.190),
        arrowprops={"arrowstyle": "->", "color": "#222222"},
        fontsize=8,
        color="#222222",
    )
    ax.text(
        0.212,
        0.229,
        "arm base x = 0.215",
        ha="right",
        va="top",
        fontsize=8,
        color="#c0261a",
        bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": "none", "alpha": 0.9},
    )
    plt.title("AS2-W base_link top profile: HeadMount + front low D435 bracket")
    plt.xlabel("x / m (robot forward)")
    plt.ylabel("z / m")
    plt.xlim(-0.18, 0.36)
    plt.ylim(0.06, 0.235)
    plt.grid(alpha=0.25)
    plt.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out)
    plt.close()


def render_side_detail_h85(
    root: ET.Element,
    geometries: list[tuple[str, np.ndarray, np.ndarray]],
    out: Path,
    width: int = 1800,
    height: int = 900,
    temp_dir: Path | None = None,
) -> None:
    transforms = forward_kinematics(root, {})
    min_z = min(
        (vertices @ transforms[link][:3, :3].T + transforms[link][:3, 3])[:, 2].min()
        for link, vertices, _ in geometries
    )
    root_shift = np.eye(4)
    root_shift[2, 3] = -min_z
    transforms = {link: root_shift @ transform for link, transform in transforms.items()}
    renderer, render_window, _ = build_renderer(geometries, transforms, ground_z=0.0)
    render_window.SetSize(width, height)
    base_z = root_shift[2, 3]
    center = np.array([0.070, 0.0, base_z + 0.161])
    position = center + np.array([0.0, -3.0, 0.0])
    setup_camera(renderer, center, position, np.array([0.0, 0.0, 1.0]), 0.140)
    temp_path = temp_dir / "h85d435_side_detail.png"
    render_to_png(render_window, temp_path)
    render_window.Finalize()

    image = Image.open(temp_path).convert("RGB")
    panel = 640
    canvas = Image.new("RGB", (width + panel, height), "white")
    canvas.paste(image, (0, 0))
    draw = ImageDraw.Draw(canvas)
    title_font = load_font(26)
    label_font = load_font(17)
    body_font = load_font(16)
    small_font = load_font(14)

    def display_xy(x: float, z: float) -> tuple[float, float]:
        renderer.SetWorldPoint(x, 0.0, z + base_z, 1.0)
        renderer.WorldToDisplay()
        point = renderer.GetDisplayPoint()
        return point[0], height - point[1]

    guides = [
        (0.0706, (176, 108, 14), "rear seat pads  z ~ 0.0706  (shim 4.14..4.20 mm)", 30, 9),
        (0.1280, (176, 108, 14), "front head bosses  z ~ 0.128..0.130  (shim 0.27..2.22 mm)", 430, 9),
        (0.1793, (196, 34, 24), "arm seat / bracket datum  z = 0.1793", 890, 9),
        (0.1858, (40, 40, 40), "camera bottom  z = 0.1858", 1180, -18),
        (0.2108, (40, 40, 40), "camera top  z = 0.2108", 1180, -18),
    ]
    for world_z, color, label, label_x, dy in guides:
        _, y = display_xy(-0.16, world_z)
        draw.line([(24, y), (width + 6, y)], fill=color, width=2)
        text_box = draw.textbbox((label_x, y + dy), label, font=small_font)
        draw.rectangle((text_box[0] - 3, text_box[1] - 2, text_box[2] + 3, text_box[3] + 2), fill=(255, 255, 255))
        draw.text((label_x, y + dy), label, fill=color, font=small_font)

    arm_x = display_xy(0.203, 0.228)
    bracket_x = display_xy(0.242, 0.228)
    draw.line([arm_x, bracket_x], fill=(72, 72, 72), width=2)
    draw.line([(arm_x[0], arm_x[1] - 8), (arm_x[0], arm_x[1] + 8)], fill=(72, 72, 72), width=2)
    draw.line([(bracket_x[0], bracket_x[1] - 8), (bracket_x[0], bracket_x[1] + 8)], fill=(72, 72, 72), width=2)
    draw.text((arm_x[0] + 12, arm_x[1] - 22), "39.0 mm (CAD)", fill=(64, 64, 64), font=small_font)

    x0 = width + 18
    draw.text((x0, 16), "FULL AS2_H85_D435 PLATFORM", fill=(20, 20, 20), font=title_font)
    draw.text((x0, 50), "zero pose, side view (+x -> right)", fill=(90, 90, 90), font=label_font)
    draw.text((x0, 92), "steel blue = full milled 6061-T6 platform", fill=(32, 96, 148), font=body_font)
    draw.text((x0, 116), "dark blue = D435 backplate", fill=(18, 66, 134), font=body_font)
    draw.text((x0, 140), "black = D435 envelope 25 x 90 x 25 mm", fill=(40, 40, 40), font=body_font)
    draw.text((x0, 164), "red = Piper X base plate", fill=(196, 34, 24), font=body_font)
    draw.line([(x0, 196), (width + panel - 18, 196)], fill=(210, 210, 210), width=1)
    facts = [
        "Platform frame in base_link: (0.055, 0, 0.0903) m.",
        "Arm base in base_link: (0.2030, 0, 0.1793) m (exact CAD seat).",
        "Bracket datum: (0.2420, 0, 0.1793); 39.0 mm ahead of arm.",
        "Camera origin: (0.2645, 0, 0.1983) m; lens looks along +X.",
        "Platform 1.6784 kg; bracket 21.94 g; camera 72 g.",
        "Rear seat gaps 4.14..4.20 mm require machined shims.",
        "Head boss gaps 0.27..2.22 mm; global minimum 0.267 mm.",
    ]
    for index, text in enumerate(facts):
        draw.text((x0, 206 + index * 26), text, fill=(70, 70, 70), font=body_font)
    draw.rectangle([x0, 430, width + panel - 18, 574], fill=(246, 247, 249), outline=(210, 214, 220))
    notes = [
        "Fixed joints: bolts, preload and bracket compliance are not modeled.",
        "Platform/bracket mu = 0.60 / 0.45; camera = 0.50 / 0.40.",
        "HeadMount checkpoint reused; not retrained for +1.772 kg.",
        "0.267 mm minimum gap is below normal machining tolerance.",
    ]
    for index, text in enumerate(notes):
        draw.text((x0 + 10, 442 + index * 28), text, fill=(60, 65, 72), font=small_font)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)


def plot_head_profile_h85(urdf: Path, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mesh = trimesh.load(urdf.parent / "meshes" / "base_link.STL", force="mesh")
    xs = np.arange(-0.18, 0.341, 0.005)
    plt.figure(figsize=(10, 4.8), dpi=160)
    for y, style, label in ((0.0, "-", "base_link top, y = 0"), (0.04, "--", "base_link top, y = +/-0.04")):
        origin = np.c_[xs, np.full_like(xs, y), np.ones_like(xs)]
        directions = np.tile([0.0, 0.0, -1.0], (len(xs), 1))
        locations, ray_indices, _ = mesh.ray.intersects_location(origin, directions, multiple_hits=False)
        z = np.full(len(xs), np.nan)
        z[ray_indices] = locations[:, 2]
        plt.plot(xs, z, style, color="#3b5b8c", linewidth=1.8, label=label)

    platform = trimesh.load(urdf.parent / "meshes" / "h85_platform.STL", force="mesh")
    platform.apply_translation([0.055, 0.0, 0.0903])
    points = platform.vertices[:, [0, 2]]
    from scipy.spatial import ConvexHull

    hull = ConvexHull(points)
    hull_points = points[hull.vertices]
    hull_points = np.vstack([hull_points, hull_points[0]])
    ax = plt.gca()
    ax.fill(hull_points[:, 0], hull_points[:, 1], facecolor="#6fa3c8", alpha=0.22, edgecolor="#2d6f9e", linewidth=1.0)
    ax.add_patch(plt.Rectangle((0.1445, 0.1793), 0.0985, 0.0860, facecolor="#e05a1a", alpha=0.32, edgecolor="#b03a0c"))
    ax.add_patch(plt.Rectangle((0.2420, 0.1793), 0.0345, 0.0295, facecolor="#3767b6", alpha=0.55, edgecolor="#173f82"))
    ax.add_patch(plt.Rectangle((0.2645, 0.1858), 0.0250, 0.0250, facecolor="#22252b", alpha=0.72, edgecolor="#111111"))
    ax.axvline(0.203, color="#c0261a", linewidth=1.4, linestyle="--")
    ax.axvline(0.242, color="#2859a8", linewidth=1.4, linestyle="--")
    ax.annotate("", xy=(0.203, 0.230), xytext=(0.242, 0.230), arrowprops={"arrowstyle": "<->", "color": "#5b5b5b"})
    ax.text(0.2225, 0.235, "39 mm", ha="center", fontsize=9, color="#404040")
    ax.annotate(
        "full H85 platform\nplatform frame (0.055, 0, 0.0903)",
        xy=(-0.12, 0.105),
        xytext=(-0.18, 0.250),
        arrowprops={"arrowstyle": "->", "color": "#2d6f9e"},
        fontsize=8,
        color="#216087",
    )
    ax.annotate(
        "Piper X arm seat\n(0.203, 0, 0.1793)",
        xy=(0.203, 0.181),
        xytext=(0.095, 0.270),
        arrowprops={"arrowstyle": "->", "color": "#b03a0c"},
        fontsize=8,
        color="#8a2c0a",
    )
    ax.annotate(
        "D435 datum\n(0.242, 0, 0.1793)",
        xy=(0.242, 0.183),
        xytext=(0.255, 0.252),
        arrowprops={"arrowstyle": "->", "color": "#173f82"},
        fontsize=8,
        color="#173f82",
    )
    ax.annotate(
        "D435 envelope\n25 x 90 x 25 mm",
        xy=(0.277, 0.198),
        xytext=(0.298, 0.225),
        arrowprops={"arrowstyle": "->", "color": "#222222"},
        fontsize=8,
        color="#222222",
    )
    ax.text(
        -0.195,
        0.190,
        "rear shims 4.14..4.20 mm\nfront boss shims 0.27..2.22 mm",
        ha="left",
        va="top",
        fontsize=8,
        color="#8a5800",
        bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "none", "alpha": 0.88},
    )
    plt.title("AS2-W base_link profile: full AS2_H85_D435 platform + Piper X + D435")
    plt.xlabel("x / m (robot forward)")
    plt.ylabel("z / m")
    plt.xlim(-0.20, 0.32)
    plt.ylim(0.05, 0.29)
    plt.grid(alpha=0.25)
    plt.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out)
    plt.close()


def plot_head_profile(urdf: Path, out: Path, variant: str = "rigid") -> None:
    if variant == "d435":
        return plot_head_profile_d435(urdf, out)
    if variant == "h85d435":
        return plot_head_profile_h85(urdf, out)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mesh = trimesh.load(urdf.parent / "meshes" / "base_link.STL", force="mesh")
    xs = np.arange(-0.18, 0.341, 0.005)
    plt.figure(figsize=(10, 4.8), dpi=160)
    for y, style, label in ((0.0, "-", "y = 0"), (0.04, "--", "y = ±0.04")):
        origin = np.c_[xs, np.full_like(xs, y), np.ones_like(xs)]
        directions = np.tile([0.0, 0.0, -1.0], (len(xs), 1))
        locations, ray_indices, _ = mesh.ray.intersects_location(origin, directions, multiple_hits=False)
        z = np.full(len(xs), np.nan)
        z[ray_indices] = locations[:, 2]
        plt.plot(xs, z, style, color="#3b5b8c", linewidth=1.8, label=label)
    plt.axhline(0.076, color="#999999", linewidth=0.8, linestyle=":")
    plt.gca().add_patch(
        plt.Rectangle((0.1415, 0.145), 0.0985, 0.086, facecolor="#e05a1a", alpha=0.35, edgecolor="#b03a0c")
    )
    plt.gca().add_patch(
        plt.Rectangle(
            (-0.0585, 0.0798), 0.0985, 0.086, facecolor="#777777", alpha=0.18, edgecolor="#555555", linestyle="--"
        )
    )
    plt.annotate(
        "new arm base plate\nx = 0.1415..0.24, z = 0.145",
        xy=(0.19, 0.145),
        xytext=(0.215, 0.075),
        arrowprops={"arrowstyle": "->", "color": "#b03a0c"},
        fontsize=9,
        color="#8a2c0a",
    )
    plt.annotate(
        "original base plate\nx = -0.0585..0.04, z = 0.0798",
        xy=(-0.01, 0.0798),
        xytext=(-0.16, 0.19),
        arrowprops={"arrowstyle": "->", "color": "#555555"},
        fontsize=9,
        color="#444444",
    )
    if variant == "flex":
        plt.gca().add_patch(
            plt.Rectangle((-0.005, 0.137), 0.21, 0.008, facecolor="#2f6ec4", alpha=0.55, edgecolor="#1c4f96")
        )
        plt.gca().add_patch(
            plt.Rectangle((-0.005, 0.076), 0.03, 0.069, facecolor="#5b8fd8", alpha=0.55, edgecolor="#1c4f96")
        )
        plt.annotate(
            "bracket top plate\nz = 0.137..0.145",
            xy=(0.10, 0.141),
            xytext=(0.115, 0.185),
            arrowprops={"arrowstyle": "->", "color": "#1c4f96"},
            fontsize=9,
            color="#1c4f96",
        )
        plt.annotate(
            "4.3 mm",
            xy=(0.199, 0.1348),
            xytext=(0.235, 0.128),
            fontsize=10,
            color="#1c4f96",
        )
        plt.annotate(
            "6-DOF passive node\nat six-bolt deck",
            xy=(0.01, 0.0798),
            xytext=(-0.165, 0.112),
            arrowprops={"arrowstyle": "->", "color": "#1c4f96"},
            fontsize=9,
            color="#1c4f96",
        )
    plt.annotate("12.4 mm", xy=(0.2, 0.1388), xytext=(0.215, 0.138), fontsize=10, color="#0a5a9a")
    title = "AS2-W base_link top profile: head-mount vs original mid-body mount"
    if variant == "flex":
        title = "AS2-W base_link top profile: flex head-mount bracket + 6-DOF passive deck node"
    plt.title(title)
    plt.xlabel("x / m (robot forward)")
    plt.ylabel("z / m")
    plt.xlim(-0.18, 0.34)
    plt.ylim(0.02, 0.26)
    plt.grid(alpha=0.25)
    plt.legend(loc="upper left")
    plt.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out)
    plt.close()


def main() -> None:
    args = parse_args()
    urdf = args.urdf.resolve()
    root = ET.parse(urdf).getroot()
    geometries = load_link_geometries(urdf, root)
    temp_dir = REPO_ROOT / "outputs" / "headmount_render_tmp"
    temp_dir.mkdir(parents=True, exist_ok=True)
    zero_images = render_pose(root, geometries, {}, args.width, args.height, temp_dir)
    ready_images = render_pose(root, geometries, READY_JOINT_POS, args.width, args.height, temp_dir)
    compose_views(
        [
            ("zero q = 0", zero_images),
            ("ready q2 = 0.5, q3 = -0.5", ready_images),
        ],
        args.views_out,
        args.title,
        args.legend,
    )
    if args.variant == "flex":
        render_side_detail_flex(root, geometries, args.detail_out, temp_dir=temp_dir)
    elif args.variant == "d435":
        render_side_detail_d435(root, geometries, args.detail_out, temp_dir=temp_dir)
    elif args.variant == "h85d435":
        render_side_detail_h85(root, geometries, args.detail_out, temp_dir=temp_dir)
    else:
        render_side_detail(root, geometries, args.detail_out, temp_dir=temp_dir)
    plot_head_profile(urdf, args.profile_out, args.variant)
    print(args.views_out)
    print(args.detail_out)
    print(args.profile_out)


if __name__ == "__main__":
    main()

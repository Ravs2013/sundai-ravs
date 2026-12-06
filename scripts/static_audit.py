"""Pure-Python static audit for ChancayPort-RoboGym (runs anywhere without MuJoCo DLL)."""

from __future__ import annotations

import py_compile
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
XML_PATH = ROOT / "chancay_robogym" / "assets" / "chancay_sts.xml"


def main() -> None:
    print("1) Checking Python syntax across all modules...")
    for py_file in sorted(ROOT.glob("chancay_robogym/*.py")) + sorted(ROOT.glob("scripts/*.py")):
        py_compile.compile(str(py_file), doraise=True)
        print(f"   [OK] {py_file.relative_to(ROOT)}")

    print("2) Parsing and auditing chancay_sts.xml...")
    tree = ET.parse(XML_PATH)
    root = tree.getroot()
    assert root.tag == "mujoco"

    joints = {el.attrib["name"] for el in root.findall(".//joint") if "name" in el.attrib}
    bodies = {el.attrib["name"] for el in root.findall(".//body") if "name" in el.attrib}
    sites = {el.attrib["name"] for el in root.findall(".//site") if "name" in el.attrib}
    geoms = {el.attrib["name"] for el in root.findall(".//geom") if "name" in el.attrib}
    cameras = {el.attrib["name"] for el in root.findall(".//camera") if "name" in el.attrib}
    materials = {el.attrib["name"] for el in root.findall(".//material") if "name" in el.attrib}
    textures = {el.attrib["name"] for el in root.findall(".//texture") if "name" in el.attrib}

    # Check all material/texture/site/joint references in XML exist
    for m in root.findall(".//material"):
        if "texture" in m.attrib:
            assert m.attrib["texture"] in textures, f"Missing texture {m.attrib['texture']}"
    for g in root.findall(".//geom"):
        if "material" in g.attrib:
            assert g.attrib["material"] in materials, f"Missing material {g.attrib['material']}"
    for s in root.findall(".//tendon//site"):
        assert s.attrib["site"] in sites, f"Missing tendon site {s.attrib['site']}"
    for a in root.findall(".//actuator/*"):
        assert a.attrib["joint"] in joints, f"Missing actuator joint {a.attrib['joint']}"

    # Verify every name referenced in env.py exists in XML
    env_src = (ROOT / "chancay_robogym" / "env.py").read_text(encoding="utf-8")
    obj_map = {
        "mjOBJ_JOINT": joints,
        "mjOBJ_BODY": bodies,
        "mjOBJ_SITE": sites,
        "mjOBJ_GEOM": geoms,
    }
    for obj_type, name in re.findall(r"mjOBJ_(\w+),\s*\"([^\"]+)\"", env_src):
        key = f"mjOBJ_{obj_type}"
        if key in obj_map:
            assert name in obj_map[key], f"env.py references missing {key}: {name}"
    print(f"   [OK] All XML refs valid! ({len(bodies)} bodies, {len(joints)} joints, {len(geoms)} named geoms, {len(cameras)} cameras)")

    print("3) Verifying camera look directions point at Megapuerto de Chancay work zone...")
    for cam in root.findall(".//camera"):
        name = cam.attrib["name"]
        if "xyaxes" not in cam.attrib:
            continue
        pos = np.array([float(x) for x in cam.attrib["pos"].split()])
        vals = [float(x) for x in cam.attrib["xyaxes"].split()]
        x_ax = np.array(vals[:3])
        y_ax = np.array(vals[3:])
        x_ax /= np.linalg.norm(x_ax)
        y_ax /= np.linalg.norm(y_ax)
        look = -np.cross(x_ax, y_ax)
        # Check distance from ray to work-zone center (0, 2, 8)
        target = np.array([0.0, 2.0, 8.0])
        to_target = target - pos
        proj = float(np.dot(to_target, look))
        assert proj > 5.0, f"Camera {name} looks away from scene! proj={proj:.2f}"
        perp_dist = float(np.linalg.norm(to_target - proj * look))
        print(f"   [OK] Camera '{name}': pos={pos.round(1)}, look={look.round(2)}, offset_from_center={perp_dist:.1f}m")

    print("=== STATIC & GEOMETRIC AUDIT PASSED 100%! ===")


if __name__ == "__main__":
    main()

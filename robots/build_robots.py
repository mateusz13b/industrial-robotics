"""Download the robot descriptions at pinned commits and build plain URDF files.

    pip install xacro pyyaml trimesh pycollada numpy
    python build_robots.py [name ...]

Result: <name>/robot.urdf with meshes next to it (STL and OBJ, metres).
"""
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import trimesh
import xacro
import yaml
from xacro import substitution_args

HERE = Path(__file__).resolve().parent
CACHE = HERE / ".cache"


def git(folder, *args):
    subprocess.run(["git", "-C", str(folder), *args], check=True, capture_output=True, text=True)


def download(name, cfg):
    folder = CACHE / name
    stamp = folder / ".git" / "done"
    key = cfg["commit"] + repr(cfg["paths"])
    if stamp.exists() and stamp.read_text() == key:
        return
    folder.mkdir(parents=True, exist_ok=True)
    git(folder, "init", "-q")
    git(folder, "config", "core.autocrlf", "false")
    git(folder, "sparse-checkout", "set", "--no-cone", *["/" + p for p in cfg["paths"]], "/LICEN*", "/package.xml")
    git(folder, "fetch", "-q", "--depth", "1", "--filter=blob:none", cfg["repo"], cfg["commit"])
    # Lets git download the file contents that the filter left out.
    git(folder, "config", "remote.origin.url", cfg["repo"])
    git(folder, "config", "remote.origin.promisor", "true")
    git(folder, "config", "remote.origin.partialclonefilter", "blob:none")
    git(folder, "checkout", "-q", "FETCH_HEAD")
    stamp.write_text(key)


def convert_mesh(source, target):
    """STL is copied; DAE becomes OBJ in metres, because MuJoCo cannot read DAE."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.suffix.lower() == ".stl":
        shutil.copyfile(source, target)
        return
    mesh = trimesh.load(source, force="mesh")
    unit = re.search(r'<unit[^>]*meter="([^"]+)"', source.read_text(errors="ignore"))
    mesh.apply_scale(float(unit.group(1)) if unit else 1.0)
    target.write_text(trimesh.exchange.obj.export_obj(mesh, include_texture=False, include_color=False))


def build(name, cfg):
    src, out = CACHE / name, HERE / name
    packages = {p: (src / path).resolve() for p, path in cfg["packages"].items()}
    substitution_args._eval_find = lambda pkg: packages[pkg].as_posix()
    entry = src / cfg["entry"] if "entry" in cfg else src / "_top.xacro"
    if "xacro" in cfg:
        entry.write_text(cfg["xacro"])
    robot = ET.fromstring(xacro.process_file(str(entry), mappings=cfg.get("args", {})).toxml())
    robot.set("name", name)

    # Only the description itself: no Gazebo, ros2_control or transmission blocks.
    for child in list(robot):
        if child.tag not in ("link", "joint", "material"):
            robot.remove(child)

    if out.exists():
        shutil.rmtree(out)
    for kind in ("visual", "collision"):
        for mesh in robot.findall(f"link/{kind}/geometry/mesh"):
            package, path = re.match(r"package://([^/]+)/(.+)", mesh.get("filename")).groups()
            source = packages[package] / path
            suffix = ".obj" if source.suffix.lower() == ".dae" else source.suffix.lower()
            target = f"{kind}/{source.stem}{suffix}"
            if not (out / target).exists():
                convert_mesh(source, out / target)
            mesh.set("filename", target)

    # MuJoCo drops folder names and visual meshes unless told otherwise; other tools ignore this block.
    extension = ET.SubElement(robot, "mujoco")
    compiler = ET.SubElement(extension, "compiler", strippath="false", discardvisual="false")
    if cfg.get("balance_inertia"):
        compiler.set("balanceinertia", "true")
    ET.indent(robot)
    header = f"<!-- {cfg['model']}. Built by build_robots.py from {cfg['repo']} at {cfg['commit']}, {cfg['license']}. -->\n"
    (out / "robot.urdf").write_text(header + ET.tostring(robot, encoding="unicode") + "\n", encoding="utf-8")
    for licence in [*src.glob("LICEN*")]:
        if licence.is_file():
            shutil.copyfile(licence, out / "LICENSE")
    print("built", name)


def main():
    robots = yaml.safe_load((HERE / "robots.yaml").read_text(encoding="utf-8"))["robots"]
    names = sys.argv[1:] or list(robots)
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(lambda n: download(n, robots[n]), names))
    for name in names:
        build(name, robots[name])


if __name__ == "__main__":
    main()

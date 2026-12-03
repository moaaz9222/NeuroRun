"""Resolve binary WSL dependencies from official PyPI JSON without big downloads.

Checks Python/platform wheel tags and dependency markers, including and-cuda.
The actual offline pip installation subsequently verifies the resolved constraints.
"""

import json
import socket
import urllib.request
from pathlib import Path

from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.tags import compatible_tags, cpython_tags
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import InvalidVersion, Version

root = Path(__file__).resolve().parents[1]
original_resolve = socket.getaddrinfo
cached = original_resolve("pypi.org", 443, socket.AF_INET, socket.SOCK_STREAM)
socket.getaddrinfo = lambda host, port, *args, **kw: (
    cached if host == "pypi.org" else original_resolve(host, port, *args, **kw)
)
platforms = [f"manylinux_2_{minor}_x86_64" for minor in range(39, 4, -1)]
platforms += ["manylinux2014_x86_64", "manylinux2010_x86_64", "manylinux1_x86_64", "linux_x86_64"]
tags = list(cpython_tags((3, 12), ["cp312"], platforms))
tags += list(compatible_tags((3, 12), "cp312", platforms))
tag_priority = {tag: index for index, tag in enumerate(tags)}
environment = default_environment()
environment.update(
    sys_platform="linux",
    platform_system="Linux",
    platform_machine="x86_64",
    python_version="3.12",
    python_full_version="3.12.3",
    os_name="posix",
)
requirements, extras, selected = {}, {}, {}
cache = {}


def metadata(name, version=None):
    key = name, version
    if key not in cache:
        cache_path = root / "tmp/gpu-metadata" / f"{name}-{version or 'latest'}.json"
        if cache_path.exists():
            cache[key] = json.loads(cache_path.read_text())
            return cache[key]
        url = f"https://pypi.org/pypi/{name}/" + (f"{version}/json" if version else "json")
        with urllib.request.urlopen(url, timeout=45) as response:
            cache[key] = json.load(response)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache[key]))
    return cache[key]


def add(requirement):
    name = canonicalize_name(requirement.name)
    requirements.setdefault(name, [])
    if str(requirement.specifier) not in [str(r.specifier) for r in requirements[name]]:
        requirements[name].append(requirement)
    extras.setdefault(name, set()).update(requirement.extras)


for line in (root / "requirements-gpu-wsl.txt").read_text().splitlines():
    if line and not line.startswith("#"):
        add(Requirement(line))


def fits(version, name):
    return all(version in requirement.specifier for requirement in requirements[name])


for iteration in range(20):
    changed = False
    for name in list(requirements):
        if name in selected and fits(Version(selected[name]["metadata"]["version"]), name):
            continue
        package = metadata(name)
        versions = []
        for text in package["releases"]:
            try:
                version = Version(text)
                if not version.is_prerelease:
                    versions.append(version)
            except InvalidVersion:
                continue
        versions.sort(reverse=True)
        choice = None
        for version in versions:
            if not fits(version, name):
                continue
            item = metadata(name, str(version))
            if Version("3.12.3") not in SpecifierSet(item["info"].get("requires_python") or ""):
                continue
            candidates = []
            for wheel in item["urls"]:
                if wheel["packagetype"] != "bdist_wheel" or wheel.get("yanked"):
                    continue
                _, _, _, wheel_tags = parse_wheel_filename(wheel["filename"])
                matching = [tag_priority[tag] for tag in wheel_tags if tag in tag_priority]
                if matching:
                    candidates.append((min(matching), wheel))
            if not candidates:
                continue
            deps = []
            valid = True
            for text in item["info"].get("requires_dist") or []:
                dependency = Requirement(text)
                contexts = [
                    {**environment, "extra": extra} for extra in extras.get(name, set()) | {""}
                ]
                if dependency.marker and not any(dependency.marker.evaluate(c) for c in contexts):
                    continue
                dep_name = canonicalize_name(dependency.name)
                if dep_name in requirements:
                    pins = [r for r in requirements[dep_name] if str(r.specifier).startswith("==")]
                    if any(Version(str(r.specifier)[2:]) not in dependency.specifier for r in pins):
                        valid = False
                        break
                deps.append(dependency)
            if valid:
                wheel = min(candidates, key=lambda value: value[0])[1]
                choice = {
                    "metadata": {"name": item["info"]["name"], "version": str(version)},
                    "download_info": {
                        "url": wheel["url"],
                        "archive_info": {"hashes": wheel["digests"]},
                    },
                }
                for dependency in deps:
                    add(dependency)
                break
        if choice is None:
            raise ValueError(f"Cannot resolve compatible binary wheel: {name}")
        selected[name] = choice
        changed = True
        print(f"Resolved {name}=={choice['metadata']['version']}", flush=True)
    if not changed and set(selected) == set(requirements):
        break
else:
    raise ValueError("Dependency constraints did not converge")
(root / "tmp/gpu_install_plan.json").write_text(
    json.dumps({"install": list(selected.values())}, indent=2)
)
print(f"Resolved {len(selected)} official Linux wheels", flush=True)

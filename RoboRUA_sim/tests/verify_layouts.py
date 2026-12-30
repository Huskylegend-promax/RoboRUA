"""Check every released layout, instruction and asset without starting Isaac Sim.

Run with system Python. The default check accepts both cached files and
checksummed on-demand assets. Use --require-local to audit an offline install.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import seed_layout as seeds
from seed_assets import manifest, required_files


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def models(layout):
    for kind in seeds.OBJECT_KINDS:
        for category, items in layout.get(kind, {}).items():
            for obj in items:
                source = "Clutter" if obj.get("type") == "cluttered" else kind
                yield (source, category, obj["category_idx"]), obj


def check_files(objects, materials, rooms, fabrics, require_local):
    missing = set()
    for info in sorted(objects):
        metadata = seeds.object_dir(*info) / "metadata.json"
        if not metadata.exists():
            missing.add(str(metadata))
        else:
            read(metadata)
        try:
            file = seeds.object_path(*info)
            with file.open("rb") as stream:
                assert stream.read(4) in (b"PK\x03\x04", b"PXR-", b"#usd"), file
        except FileNotFoundError:
            missing.add(str(metadata.parent / "object.usdz"))

    for name in rooms:
        if name in ("Simple_Room", "Simple_Room_nolight"):
            continue
        room = seeds.EXTRA / "Room" / name / "base0.usd"
        if not room.is_file():
            missing.add(str(room))
    for path in fabrics:
        material = seeds.ASSETS / path.removeprefix("$Robodojo_ASSETS/")
        if not material.exists():
            missing.add(str(material))

    textures = set()
    for name in materials:
        try:
            mdl = seeds.material_path(name)
        except FileNotFoundError as error:
            missing.add(str(error))
            continue
        source = re.sub(r"//[^\n]*|/\*.*?\*/", "", mdl.read_text(encoding="utf-8"), flags=re.S)
        if "..::Templates::OmniUber_Automotive::" in source:
            template = mdl.parent.parent / "Templates/OmniUber_Automotive.mdl"
            if not template.is_file():
                missing.add(str(template))
        for texture in re.findall(r'texture_2d\(\s*"([^"]+)"', source):
            path = mdl.parent / texture
            textures.add(path)
            if not path.is_file():
                missing.add(str(path))

    print(f"{len(objects)} models, {len(materials)} materials, {len(textures)} texture references, "
          f"{len(rooms)} rooms, {len(fabrics)} fabrics")
    catalog = {}
    for group, files in manifest()["groups"].items():
        for filename, (size, digest) in files.items():
            assert size > 0 and re.fullmatch("[0-9a-f]{64}", digest)
            path = seeds.EXTRA / group / filename
            if path.is_file():
                assert path.stat().st_size == size, path
            catalog[str(path)] = size
    unresolved = missing if require_local else missing.difference(catalog)
    if unresolved:
        for entry in sorted(unresolved):
            print("MISSING", entry)
        raise SystemExit(f"{len(unresolved)} missing asset paths")


def verify(data_only, require_local):
    photo_dir = seeds.ASSETS / "Object/RoboDojo/Geometry/photo"
    photo_map = read(photo_dir / "map.json")
    objects, materials, rooms, fabrics, photos = set(), set(), set(), set(), set()
    instructions = defaultdict(set)
    seen = set()
    configs = set()
    deferred = set()
    offline_count = 0
    for task in sorted(seeds.TASKS):
        for variant in seeds.variants(task):
            name = seeds.native_name(task, variant)
            assert seeds.config_path(task, variant).is_file()
            configs.add(name)
            distinct = set()
            for group in range(3):
                folder = seeds.LAYOUTS / str(group)
                for i in seeds.available_seeds(task, variant, group):
                    source = folder / f"{name}_{i}.json"
                    layout = seeds.load_layout(task, i, variant, group)
                    assert layout == read(source), source
                    text = seeds.instruction(task, layout, variant)
                    assert text.strip() and "<" not in text, source
                    second = seeds.load_layout(task, i, variant, group)
                    assert second == layout and second is not layout, source
                    assert text == seeds.instruction(task, second, variant), source
                    instructions[name].add(text)
                    seen.add(source)
                    if not data_only:
                        downloads = {path for path, _, _ in required_files(layout) if not path.is_file()}
                        deferred.update(downloads)
                        offline_count += not downloads
                    distinct.add(hashlib.sha256(json.dumps(layout, sort_keys=True).encode()).digest())
                    rooms.add(layout["Room"]["default"])
                    materials.add(layout["Ground"]["materials"]["default"])
                    if "Table" in layout:
                        materials.add(layout["Table"]["default"])
                    labels = {}
                    for info, item in models(layout):
                        objects.add(info)
                        if item.get("label"):
                            assert item["label"] not in labels, (source, item["label"])
                            labels[item["label"]] = info
                        if info[0] == "Garment":
                            fabrics.add(item["visual"]["visual_usd_path"])
                    if "photo" in labels:
                        _, category, index = labels["target"]
                        photo = photo_map[f"{category}/{index:05d}"]
                        assert int(photo) == labels["photo"][2], source
                        photos.add(photo)
            # Repeated layouts are intentional in several tasks. Only demand
            # variation across the complete official collection for this task.
            assert len(distinct) > 1, name

    assert len(seeds.TASKS) == 42 and len(configs) == 54
    assert seen == set(seeds.LAYOUTS.glob("[012]/*.json"))
    for name in ("classify_objects_by_language", "stack_blocks_by_language", "general_pickup", "pour_by_language"):
        assert len(instructions[name]) > 1, name
    print(f"PASS {len(seen)} native draws, {len(configs)} configs, 3 evaluation seed groups, "
          f"{len(photos)} matched target photos")
    if not data_only:
        picture_hashes = {hashlib.sha256((photo_dir / photo / "resource/img/photo.png").read_bytes()).digest()
                          for photo in photos}
        assert len(picture_hashes) == len(photos)
        check_files(objects, materials, rooms, fabrics, require_local)
        print(f"PASS {offline_count} layouts fully cached; {len(deferred)} files available on demand")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--data-only", action="store_true", help="Skip model and texture checks")
    mode.add_argument("--require-local", action="store_true", help="Require all files on disk")
    args = parser.parse_args()
    verify(args.data_only, args.require_local)

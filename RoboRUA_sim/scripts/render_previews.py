"""Render the launcher's per-robot previews from the local USD stages."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "launcher/images"
manifest = json.loads((ROOT / "scene_manifest.json").read_text(encoding="utf-8"))
scene_ids = [item["id"] for item in manifest["scenes"]]
selection = sys.argv[1:] or scene_ids
if set(selection) - set(scene_ids):
    raise SystemExit(f"Unknown scene IDs: {sorted(set(selection) - set(scene_ids))}")
del sys.argv[1:]

from isaacsim import SimulationApp

app = SimulationApp({
    "headless": True, "width": 1280, "height": 720, "anti_aliasing": 3,
    "multi_gpu": False, "renderer": "RayTracedLighting",
    "extra_args": ["--/app/settings/persistent=false", "--/app/extensions/registryEnabled=false"],
})

import omni.replicator.core as rep
import omni.usd
from PIL import Image
from pxr import UsdGeom


def capture(task, model):
    context = omni.usd.get_context()
    source = ROOT / task / (model + ".usda")
    print(f"Opening {source}", flush=True)
    if not context.open_stage(str(source)):
        raise RuntimeError(f"Failed to open {source}")
    for _ in range(8):
        app.update()
    stage = context.get_stage()
    if stage.GetCompositionErrors():
        raise RuntimeError(stage.GetCompositionErrors())
    stage.SetEditTarget(stage.GetSessionLayer())
    camera = UsdGeom.Camera.Get(stage, "/World/Cameras/Overview")
    camera.GetVerticalApertureAttr().Set(camera.GetHorizontalApertureAttr().Get() * 9 / 16)
    product = rep.create.render_product(str(camera.GetPath()), (1280, 720))
    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb.attach([product])
    try:
        for _ in range(7):
            app.update()
        for _ in range(3):
            rep.orchestrator.step(rt_subframes=6, delta_time=0., pause_timeline=True)
        pixels = rgb.get_data()
        if pixels is None or pixels.shape[:2] != (720, 1280) or pixels[:, :, :3].std() < 2:
            raise RuntimeError(f"Empty render for {source}")
        image = Image.fromarray(pixels[:, :, :3])
        destination = IMAGES / f"{task}_{model}.jpg"
        image.save(destination, quality=94, subsampling=0, optimize=True)
        print(f"Rendered {destination.name}", flush=True)
    finally:
        rgb.detach([product])
        product.destroy()
        for _ in range(4):
            app.update()


try:
    for task in selection:
        for model in manifest["robot_variants"]:
            capture(task, model)
finally:
    app.close()

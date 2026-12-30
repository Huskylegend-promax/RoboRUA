"""Validation-only entry point. Privileged measurements stay on disk, outside RPC."""
import json
import sys

from . import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
import run_scene


class ScoredExperiment(run_scene.Experiment):
    def __init__(self, *args, **kwargs):
        self.marker = None
        super().__init__(*args, **kwargs)
        self.marker = self.path.with_name("measure-start")

    def update(self):
        super().update()
        if self.marker and self.marker.exists():
            self._measure("initial")
            self.marker = None

    def _measure(self, phase):
        from isaac_state import usd_pose
        base = "FR3" if self.meta["robot"] == "fr3" else "Left"
        origin = usd_pose(self.state.stage.GetPrimAtPath("/World/Robots/" + base))[:3]
        objects = {}
        for label in self.state.objects:
            xyz, quat = self.state.pose(label)
            x, y, z = xyz - origin
            # Same +90 degree base rotation as SkyRUA's camera and TCP frames.
            objects[label] = {"xyz": [float(y), float(-x), float(z)], "orientation": quat.tolist()}
        temp = self.path.with_name(phase + ".tmp")
        temp.write_text(json.dumps(objects, allow_nan=False))
        temp.replace(self.path.with_name(phase + ".json"))

    def finish(self):
        super().finish()
        self._measure("final")


if __name__ == "__main__":
    run_scene.Experiment = ScoredExperiment
    sys.exit(run_scene.main())

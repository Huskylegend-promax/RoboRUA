def run(ctx):
    ctx.sense(camera="external", attempts=2)
    ctx.goto(arm="arm", base="pick", offset={"param": "clearance"},
             options={"pitch": 90, "yaw": {"param": "yaw"}, "roll": 0, "path": "auto"})
    ctx.sense(camera="wrist", attempts=2)
    ctx.goto(arm="arm", base="pick", offset=[0, 0, 0],
             options={"pitch": 90, "yaw": {"param": "yaw"}, "roll": 0, "path": "line"})
    ctx.gripper(arm="arm", opening="close", expected_mm=[12, 66])
    ctx.goto(arm="arm", base="pick", offset={"param": "clearance"},
             options={"pitch": 90, "yaw": {"param": "yaw"}, "roll": 0, "path": "line"})
    ctx.goto(arm="arm", base="place", offset={"param": "clearance"},
             options={"pitch": 90, "yaw": {"param": "place_yaw"}, "roll": 0, "path": "line"})
    ctx.goto(arm="arm", base="place", offset=[0, 0, 0],
             options={"pitch": 90, "yaw": {"param": "place_yaw"}, "roll": 0, "path": "line"})
    ctx.gripper(arm="arm", opening="open", expected_mm=[76, 82])
    ctx.goto(arm="arm", base="place", offset={"param": "clearance"},
             options={"pitch": 90, "yaw": {"param": "place_yaw"}, "roll": 0, "path": "line"})
    ctx.sense(camera="wrist", attempts=2)

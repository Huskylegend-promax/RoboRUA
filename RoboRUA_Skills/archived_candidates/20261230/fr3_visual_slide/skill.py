def run(ctx):
    ctx.sense(camera="external", save="tile", attempts=2,
              feature={'top_z_m': [0.0139, 0.0158], 'short_m': [0.054, 0.064], 'long_m': [0.064, 0.084], 'center': 'boundary'})
    ctx.goto(arm="arm", base="tile", offset=[0, 0, 0.043],
             options={"pitch": 90, "yaw": {"param": "yaw"}, "roll": 0, "path": "auto"})
    ctx.sense(camera="wrist", save="fine", prior="tile", attempts=2,
              feature={'top_z_m': [0.0139, 0.0158], 'short_m': [0.054, 0.064], 'long_m': [0.064, 0.084], 'center': 'boundary'})
    ctx.goto(arm="arm", base="fine", offset={"param": "grasp_offset"},
             options={"pitch": 90, "yaw": {"param": "yaw"}, "roll": 0, "path": "line"})
    ctx.gripper(arm="arm", opening="close", expected_mm=[16, 24])
    ctx.goto(arm="arm", base="goal", offset=[0, 0, 0],
             options={"pitch": 90, "yaw": {"param": "goal_yaw"}, "roll": 0, "path": "line"})
    ctx.gripper(arm="arm", opening="open", expected_mm=[76, 82])
    ctx.goto(arm="arm", base="goal", offset=[0, 0, 0.04],
             options={"pitch": 90, "yaw": {"param": "goal_yaw"}, "roll": 0, "path": "line"})
    ctx.sense(camera="wrist", attempts=2)

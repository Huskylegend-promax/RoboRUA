def run(ctx):
    ctx.sense(camera='external', attempts=2)
    ctx.goto(base='pick', arm='arm', offset=[0, 0, 0.095], options={'pitch': 90, 'yaw': {'param': 'yaw'}, 'roll': 0, 'path': 'auto'})
    ctx.sense(camera='wrist', attempts=2)
    ctx.goto(base='pick', arm='arm', offset=[0, 0, 0], options={'pitch': 90, 'yaw': {'param': 'yaw'}, 'roll': 0, 'path': 'line'})
    ctx.gripper(arm='arm', opening='close', expected_mm=[12, 75])
    ctx.goto(base='pick', arm='arm', offset={'param': 'rise'}, options={'pitch': 90, 'yaw': {'param': 'yaw'}, 'roll': 0, 'path': 'line'})
    ctx.sense(camera='wrist', attempts=2)

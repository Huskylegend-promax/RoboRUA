def run(ctx):
    ctx.sense(camera='head', attempts=2)
    ctx.goto(base='stop', arm='right', offset=[0, 0, 0.05], options={'pitch': 80, 'yaw': -90, 'roll': 180, 'path': 'auto'})
    ctx.sense(camera='right_wrist', attempts=2)
    ctx.goto(base='stop', arm='right', offset=[0, 0, 0], options={'pitch': 80, 'yaw': -90, 'roll': 180, 'path': 'line'})
    ctx.sense(camera='right_wrist', attempts=2)

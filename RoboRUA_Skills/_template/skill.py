def run(ctx):
    ctx.sense(camera="external")
    ctx.goto(arm="arm", base="tcp", offset={"param": "delta"}, options={"path": "line"})

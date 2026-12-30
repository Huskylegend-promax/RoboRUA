def run(ctx):
    ctx.sense(camera='head')
    ctx.goto(arm='left', base='tcp', offset={'param': 'delta_2'}, options={'path': 'line', 'contact': False, 'gentle': False})
    ctx.gripper(arm='left', opening={'param': 'opening_3'}, expected_mm=[51.25989, 66.75073])
    ctx.goto(arm='left', base='tcp', offset={'param': 'delta_4'}, options={'path': 'auto', 'contact': False, 'gentle': False})
    ctx.sense(camera='left_wrist')

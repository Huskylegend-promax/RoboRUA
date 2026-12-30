def run(ctx):
    ctx.sense(camera='external')
    ctx.goto(arm='arm', base='tcp', offset={'param': 'delta_2'}, options={'path': 'line', 'contact': False, 'gentle': False})
    ctx.gripper(arm='arm', opening={'param': 'opening_3'}, expected_mm=[41.007911682128906, 53.40058517456055])
    ctx.goto(arm='arm', base='tcp', offset={'param': 'delta_4'}, options={'path': 'auto', 'contact': False, 'gentle': False})
    ctx.sense(camera='wrist')

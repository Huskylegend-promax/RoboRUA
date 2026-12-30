def run(ctx):
    ctx.sense(camera='external', save='landmark_2', feature={'top_z_m': [0.053, 0.057], 'short_m': [0.081161, 0.110032], 'long_m': [0.083871, 0.113721], 'center': 'boundary'})
    ctx.goto(arm='arm', base='landmark_2', offset=[-0.02, 0, 0.185], options={'path': 'auto', 'contact': False, 'gentle': False})
    ctx.sense(camera='wrist', save='landmark_2', feature={'top_z_m': [0.053, 0.057], 'short_m': [0.084056, 0.114079], 'long_m': [0.08449, 0.114413], 'center': 'boundary'}, prior='landmark_2')
    ctx.goto(arm='arm', base='landmark_2', offset=[0, 0, 0.105], options={'path': 'auto', 'contact': False, 'gentle': False})
    ctx.sense(camera='wrist')

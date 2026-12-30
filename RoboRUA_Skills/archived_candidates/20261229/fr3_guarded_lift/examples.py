# 仅示范参数格式。实操前依据当前 RGB-D 重测并预检。
result = robot.skills.run('fr3_guarded_lift', **{'pick': [0.429, 0.081, 0.163], 'yaw': 95, 'rise': [0, 0, 0.091]})

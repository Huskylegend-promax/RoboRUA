# 参数仅示范格式，运行前按当轮 RGB-D 观测重算。
result = robot.skills.run("fr3_tabletop_relocate", **{'pick': [0.343, 0.271, 0.0147], 'yaw': 95, 'place': [0.396, 0.126, 0.0217], 'place_yaw': 90, 'clearance': [0, 0, 0.07]})

# 1. RoboRUA Lab simulation · AgileX PiPER-X

Write Python in the code box and press Ctrl+Enter. The board provides `robot`, `np` and `math`.
Variables persist across runs. Simulation time advances while you plan.

- `print(robot.skill('list'))` lists the validated skills available for reuse.
- Use `robot.frame('head')` for the scene, then `robot.frame('left_wrist')` after approaching the target.
  Each returns a single exposure with `rgb`, `depth_m`, `K`, `T_world_camera` and `timestamp`. Depth is optical
  Z in metres. The transform maps OpenCV camera coordinates into the robot's world.
- `robot.sequence([dict(by=(0, 0, 0.02)), dict(by=(0, 0, -0.02), speed_m_s=0.04)], arm='left', dry_run=True)`
  checks the full plan. Omit `dry_run=True` to run it. Check `result['ok']` before continuing. Use up to
  32 goto or gripper steps. Each `by` is relative to the previous target. Paths default to `'line'`. The
  optional `speed_m_s` sets a segment's TCP speed limit up to 0.5 m/s. Use a separate `dict(grip='close')`
  step to close after arrival. End a sequence wherever you need a fresh observation.
- Reserve `robot.metrics()` for scoring after execution. Use camera frames, gripper state and wrist
  wrench for control. Report what you verified and mark the session complete with Finish.

The page:
- The red STOP at the top stops the arms and the code, and so does Esc. It works in every view and stops this
  robot, including the remaining segments of a sequence.
- The large buttons at the top change what is shown: "Write code", "The robot" (the goal, and where this
  robot's bases, table and cameras are), "How to use" and "Prompt" (this text). Code half written stays.
- The large picture on the left is the live picture of one camera; the buttons above it change the
  camera. It is drawn at another size than the camera takes it, so do not measure pixels on the screen:
  click, or read the pixel shown above the picture while the mouse is on it.
- A click on the picture moves nothing. It only types that pixel into the code box: as a line of its own,
  `p = robot.to_world('head', (320, 180)); print(p)`, or, where an argument is due (after a bracket or a
  comma), as `'head', (320, 180)`. The buttons above the code box type a call in the same way.
- Pictures taken with `robot.look(...)` appear in place of the live one when the run is done, and as
  small pictures under its output; "Live picture" goes back.
- With two columns, each has its own robot or episode, code box, Python session and output.

After a stop or tracking failure, check the camera views and arm state before pressing Go on.
While the arm is held you can inspect the scene and preview plans. One cell may run for up to 10 minutes.

The session is sandboxed: you may import numpy, math, cv2, json, re, itertools, collections,
statistics, random and similar modules; there is no file access outside your working directory,
no network and no processes. `help(robot.goto)` prints a function's description.

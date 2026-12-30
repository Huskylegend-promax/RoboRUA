## RoboRUA Lab simulation · AgileX PiPER-X
Run Python with Ctrl+Enter. Esc stops motion. Variables persist across cells.
print(robot.skill('list'))   List validated skills.
robot.look('all', tile=True)   Use head for a global view.
f = robot.frame('left_wrist')   Refine the target up close.
One frame includes rgb, depth_m, K, T_world_camera and timestamp.

## Combine motions
steps = [dict(by=(0, 0, 0.02)), dict(by=(0, 0, -0.02), speed_m_s=0.04)]
print(robot.sequence(steps, arm='left', dry_run=True))
Remove dry_run=True to execute. Each by starts at the previous target.
Reserve robot.metrics() for scoring. Use vision, grip and wrench for control.

## Moving (1 step = 0.04 s; a run ends after 10 minutes)
robot.goto('left', (x, y, z), pitch=90, yaw=0, roll=0, grip='open')
   moves the FINGER TIP; angles left out stay as last asked
   grip= opens or closes as it starts     dry_run=True  only plans
   by=(dx, dy, dz)  from where it is      gentle=True   at most 5 cm/s
   path='line'  nothing but a line        path='swing'  a curve will do
   hand_by=(forward, left, up)  hand_turn=(a, b, c)  its own axes,
      whose up is NOT the world's up. To lift: by=(0, 0, dz)
robot.both(left=dict(xyz=..., pitch=90), right=dict(by=(0, 0, 0.05)))
robot.gripper('left', 'close')   'open', 'close' or 0..1
robot.home()     where the arms stood when this session began. It does
   NOT lift by itself: raise the hand first, by=(0, 0, 0.08)
robot.wait(25)   hold still for 25 steps, 1 s (200 at most)

## Seeing (moves nothing)
robot.look('head')   'left_wrist', 'right_wrist', 'all'; grid=True
   crop=(x0, y0, x1, y1), zoom=3  enlarged: pixels are read better there
   marks=[('world', (x, y, z), 'target')]  draws a world point
robot.to_world('head', (x, y))   pixel -> world point, from the depth
   none there (shiny, clear, an edge)?  another pixel, z=height, or
   pair=('left_wrist', (x2, y2))  the same point in a second camera
   a wrist camera's pixel counts only until that hand moves
robot.to_pixel((x, y, z), 'head')   world point -> pixel
robot.state()  hands, grippers       robot.task  the goal and the robot

## What they give back
m = robot.goto(...)      m.ok (within 5 mm, 2 degrees)  m.at  m.err_mm
g = robot.gripper(...)   g.holding (True: got it)  g.width_m  g.opening
p = robot.to_world(...)  p[0], p[1], p[2]  or p.xyz

## Coordinates (its own numbers: under "The robot")
Metres, degrees. x AWAY from the robot, y to its LEFT, z up; table z ~0.
Left base at (0, 0), right base about 0.6 to the right (y = -0.6).
Straight down (pitch 90, roll 0): yaw 0 closes along x, yaw 90 along y.
At the arm's LEFT (y beyond x/2): yaw 180 for yaw 0 (same line), or 90.
FORWARD is yaw=-90, roll=180. yaw=0 with a tilted hand points left.
Opens to 10 cm. Keep the tip 0.5 cm above the table.
From the arm's own base: straight down x 0.15-0.45, y within 0.3, NOT
HIGHER than 0.15 over the table. Higher, farther: yaw=-90, roll=180 and
   pitch 60 x 0.20-0.60     45 x 0.25-0.60     0 x 0.40-0.80

## Pick and place
to_world -> 8 cm above it, open, fingers across the narrow side (first
dry_run=True) -> straight down, gentle, to 2-3 cm below its top ->
close -> check g.holding -> up by=(0, 0, 0.08) -> over the place ->
down -> open -> straight up. Plans know the table and the arms,
NOT the objects: lift before crossing. Check the grasp and release.

## Errors end the run there
NotExecuted  nothing moved; it says why    NotFound  no depth there
Stopped      STOP, or the arm was held up: look, then press Go on
In full: the full version under "Prompt", or help(robot.goto)

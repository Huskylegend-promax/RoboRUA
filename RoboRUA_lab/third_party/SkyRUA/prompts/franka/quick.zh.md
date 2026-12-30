## RoboRUA Lab 仿真 · Franka FR3
在代码框写 Python，按 Ctrl+Enter 运行，按 Esc 停止。变量可跨段使用。
print(robot.skill('list'))   查看已通过验证的技能
robot.look('all', tile=True)   先用 external 确认全局位置
f = robot.frame('wrist')   接近后用腕部相机精定位
同一帧内可读取 rgb、depth_m、K、T_world_camera 和 timestamp。

## 组合动作
steps = [dict(by=(0, 0, 0.02)), dict(by=(0, 0, -0.02), speed_m_s=0.04)]
print(robot.sequence(steps, dry_run=True))
确认路径后去掉 dry_run=True 执行。每段 by 从上一个目标算起。
robot.metrics() 只用于事后评分。动作反馈可从相机和 robot.state() 读取。

## 移动（0.04 秒算一步，步数没有上限；一段代码最多跑 10 分钟）
只有一只手臂，调用里不写名字。
robot.goto((x, y, z), pitch=90, yaw=0, roll=0, grip='open')
   移动的是两片指垫中间的点，指尖还要再往前 1 厘米
   角度不写就沿用上次的；grip 先张合，然后手臂才动
   by=(dx, dy, dz)  相对现在的位置      dry_run=True  只试算，不动
   gentle=True  每秒最多 3 厘米
   path='line'  必须走直线              path='swing'  允许走弧线
   hand_by=(前, 左, 上)  hand_turn=(a, b, c)  沿手自己的轴：这里的「上」
      是手的上，不是世界的上。要抬高就用 by=(0, 0, dz)
robot.gripper('close')   'open'、'close' 或 0~1
robot.home()     回到本次会话开始时的位置。它不会自己抬高：
   先用 by=(0, 0, 0.10) 把手抬起来
robot.wait(25)   原地等 25 步，1 秒（最多 200）

## 看（不会动）
robot.look('external')   固定相机；'wrist' 在手上；'all' 两个都看
   grid=True 画像素网格；crop=(x0, y0, x1, y1), zoom=3  放大一块
   marks=[('world', (x, y, z), '目标')]  把世界坐标画在图上
robot.to_world('external', (x, y))   像素 → 世界坐标，用测到的深度
   没有深度（反光、透明、边缘）时：换个像素、给 z=高度，或
   pair=('wrist', (x2, y2))  同一个点在手腕相机里的像素
   手腕相机的像素，手一动就作废
robot.to_pixel((x, y, z), 'external')   世界坐标 → 像素
robot.state()   手的位置、角度、夹爪      robot.task   目标和机器人

## 返回值可以在代码里用
m = robot.goto(...)     m.ok（差 5 毫米、2 度以内）  m.at  m.err_mm
g = robot.gripper(...)  g.holding（True 夹住了）  g.width_m  g.opening
p = robot.to_world(...) p[0], p[1], p[2]  或 p.xyz

## 坐标（这台机器人的具体数字在「机器人」里）
单位是米和度。x 指向机器人前方，y 指向它的左边，z 向上；底座在 (0, 0)。
垂直向下（pitch 90）：yaw 0 沿 x 合拢，yaw 90 沿 y 合拢。
朝前是 yaw=-90。手倾斜时 yaw=0 是朝左。
张开最宽 8 厘米。垂直向下时最低离桌面 1.5 厘米。
能够到：垂直向下 x 0.20~0.80，离桌面 0.40 以内；x 0.4 处 y 在 0.7 以内，
x 0.6 处在 0.5 以内。yaw=-90 时 pitch 45：x 0.35~0.90，0：x 0.40~0.90

## 抓和放的顺序
to_world 得到位置 → 上方 10 厘米，张开，手指沿窄边（先 dry_run=True）
→ 直线下降（gentle）到顶面以下 1.5~2 厘米 → close → 看 g.holding
→ by=(0, 0, 0.10) 抬高 → 目的地上方 → 下降（gentle）→ open
→ 直线抬起。规划只知道桌面和手臂，不知道物体：先抬高再横移。
抓取和放置后检查画面与夹爪状态。

## 出错时这一段代码停在那里
NotExecuted  没有动，消息里有原因      NotFound  那个像素没有深度
Stopped      按了停，或手臂受阻停下。检查画面后按「继续」。
更多说明：「提示词」里的完整提示词，或 help(robot.goto)

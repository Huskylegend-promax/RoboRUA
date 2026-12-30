# RoboRUA Lab 仿真

用启动时显示的链接进入当前实验。点「机器人」查看目标、底座及相机坐标。点「提示词」查看当前机型的速查表。

## 在看板运行
1. 在代码框输入 `print(robot.skill('list'))`，按 Ctrl+Enter 查看已验证的技能。输入 `help(robot.sequence)` 查看多段动作参数。
2. 用 `robot.look('all', tile=True)` 查看全局和腕部画面。用 `f = robot.frame()` 读取主相机的同帧 RGB-D 和标定。FR3 的腕部相机名是 `wrist`，PiPER-X 的是 `left_wrist`、`right_wrist`。
3. 在需要新观测的位置拆分动作。用 `dry_run=True` 预检整段路径，执行后检查返回值和新画面。`robot.metrics()` 仅用于事后评分。
4. 点击「结束」可记录任务结果。单次代码运行上限为 10 分钟，闲置 {idle} 分钟后会话自动结束。

## 停止与恢复
按「停」或 Esc 会中断当前动作并取消后续动作。受阻后先检查画面与手臂状态，再按「继续」。关闭网页时已发出的动作仍可能继续，结束前可先按「停」。

## 不用网页，直接发请求（给能发 HTTP 的 agent）
每个请求带上请求头 `X-Board-Key: 口令`。`<run>` 是会话的名字，开始时返回。
```
GET  /api/runs               robots 里有每台机器人的 name、kind、simulated、read_only，和正在用它的会话
POST /api/start              {"robot": "piper_x", "instruction": "夹起橙色方块"}
     正在被使用时 ok 是 false，url 是正在进行的会话；两台机器上有同名的机器人时，加上 "machine"
GET  /s/<run>/api/prompt     这台机器人的完整提示词（英文）；?quick=1 是速查
GET  /s/<run>/api/state      run.phase 变成 running 就可以操作；board 里有 facts、robot、arms、moving、held
GET  /s/<run>/api/frame/<相机>.jpg     相机的名字在 run.cams 里
     返回新画面；拿不到时是 503 和原因。加 ?any=1 就给最后一张，不管多旧（board.ages）
POST /s/<run>/api/code       {"code": "print(robot.state())"}
     跑完才返回：ok、output、error、pictures（地址）、phase，还有 held：要先发 go_on 才能再动
     加上 "wait": false 就马上返回，结果在 GET /s/<run>/api/cells 里
     没等到回答、或者你断开了连接，机器人都不会停：要停就发 halt
POST /s/<run>/api/halt       {"hold": true}   停下；ok 和 moving 说明手臂有没有停住
     不带 hold 的话，下一段代码还能让它动；moving 是 null 表示看板不知道，要看画面
POST /s/<run>/api/go_on      检查停止后的相机画面和手臂状态，再发这个
POST /s/<run>/api/finish     {"done": true, "note": "看到了什么"}，没完成就写 "done": false
```

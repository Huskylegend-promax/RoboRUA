# RoboRUA Lab simulation

Open the session link printed at startup. The robot tab shows the goal, bases and cameras. Prompt opens the quick reference for the selected model.

## Run code
1. Type `print(robot.skill('list'))` and press Ctrl+Enter to list validated skills. Run `help(robot.sequence)` for the motion interface.
2. Inspect all cameras with `robot.look('all', tile=True)`. Read synchronized RGB-D and calibration with `f = robot.frame()`. For close-up measurements use `wrist` on FR3 or `left_wrist` and `right_wrist` on PiPER-X.
3. Split sequences at observation points. Check the full path with `dry_run=True`, then inspect the result and a fresh frame after execution. Reserve `robot.metrics()` for scoring.
4. Press Finish to record the result. One cell can run for 10 minutes. A session expires after {idle} minutes without code.

## Stop and resume
Press Stop or Esc to interrupt motion and discard later segments. Inspect the scene and arm state before pressing Go on. A command may continue if you close the tab, so press Stop first.

## Without the page: requests (for agents that can send HTTP)
Send the header `X-Board-Key: <key>` with every request. `<run>` is the session's name, given when it is started.
```
GET  /api/runs               "robots": each one's name, kind, "simulated", "read_only", and the session that has it
POST /api/start              {"robot": "piper_x", "instruction": "Lift the orange cube."}
     in use: "ok": false, with the address of the running session in "url"; "machine": which one, if two machines have that robot
GET  /s/<run>/api/prompt     the full prompt for this robot; ?quick=1&lang=en: the quick reference
GET  /s/<run>/api/state      ready when run.phase is "running"; board has "facts", "robot", "arms", "moving", "held"
GET  /s/<run>/api/frame/<camera>.jpg     the cameras' names are in run.cams
     a new picture, or 503 and why there is none; ?any=1: the last one, however old (board.ages)
POST /s/<run>/api/code       {"code": "print(robot.state())"}
     answered when the code is done: ok, output, error, pictures (addresses), phase, and held: go_on is needed first
     with "wait": false at once; the result is then in GET /s/<run>/api/cells
     an answer that does not come, or a connection you close, does not stop the robot: send halt
POST /s/<run>/api/halt       {"hold": true}   stop; "ok" and "moving" say whether the arms stand still
     without "hold" the next code can move the robot again; "moving": null means that the board does not know: look
POST /s/<run>/api/go_on      resume after checking the images and arm state
POST /s/<run>/api/finish     {"done": true, "note": "what you saw"}   or "done": false
```

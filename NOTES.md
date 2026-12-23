# IK pass rules

- Success: tool point within 1 mm of the target.
- Max 200 iterations per solve.
- Reachable targets: 100 targets (fixed seed), each made with my FK from random joint angles within limits; each solve starts from a different random pose. At least 95% must succeed. If below 95%, investigate; never lower the bar.
- Unreachable target: returns success = False, no NaN, joints inside limits.
- Every returned q is inside joint limits.
- Targets and start poses come from two separate random generators with fixed seeds; print the seeds.
- Unreachable target = a point at 1.5 × the arm's maximum reach from the base. Maximum reach = sum of the lengths of all joint-origin translations plus the tool translation.
- success = True only if the tip error, measured with my FK, is under 1 mm. The test checks this itself.
- A target equal to the start pose's tip must be solved in 0 iterations.
- The solver must not change the caller's q0.
- On a failed case, the test prints its index, target and start pose.

## Calibration (Dec 15)

- A reference DLS solver got 73/100 with single random starts.
- 26 of 27 failures were stuck at joint limits.
- 2 restarts gave 97/100, 5 gave 99/100.
- Changed to: up to 5 restarts, 200 iterations per attempt. The 95% bar stays.

## MuJoCo control loop: pass rule (written Dec 17, before any run)

Setup
- SO-101 Menagerie scene, physics time step = model default.
- Control at 50 Hz (new command every N physics steps).
- Approach B: target point moves in a straight line from the current tip
  to the goal at 0.05 m/s; every control tick runs my IK
  (warm start from last q_cmd, restarts = 0); result -> data.ctrl.
- If IK misses its tol on a tick, send its best q anyway and log the miss
  (one attempt, no restarts: a restart would make the arm jump).
- Every trial starts from the home pose (fresh reset).

Targets
- 25 test targets: random joint angles within limits, seeded, tip = FK.
- Keep only targets with tip z >= 0.05 m and in front of the robot
  (same side as the home pose), so the straight path avoids floor and base.
- 3 calibration targets: same method, different seed. Never test targets.

Reached (all of these)
- Tip error |site_xpos(gripperframe) - target| < tol (MuJoCo's tip, not my FK)
- Every joint speed |qvel| < 0.05 rad/s
- Both held for 0.2 s in a row, within 3 s after the ramp ends.

Tol (fixed by calibration, by this formula)
- Run the 3 calibration targets; take the worst settled error.
- tol = 2 x that error, rounded up to a whole mm.
- If the worst calibration error > 10 mm: stop, don't run the test,
  decide a sag fix first.

Pass: >= 24 / 25 reached. Logged per trial: final error, settle time,
reached yes/no, IK misses. No re-runs, no extra targets after results.

## MuJoCo control loop: definitions (Dec 17)

- Home pose: the scene has no keyframe, so home = zero pose (all joints 0, MuJoCo's `qpos0`). At reset, ctrl = home.
- Waypoint: starts at the measured tip after reset, then moves 1 mm per tick from the previous waypoint. The ramp ends on the first tick whose waypoint equals the goal.
- In front: the tip's (x, y) has a positive dot product with the home tip's (x, y).
- Held 0.2 s: 10 good ticks in a row, counting from the ramp-end tick. Good = error < tol and every |qvel| < 0.05 (jaw included).
- Timeout: not reached by 150 ticks after the ramp-end tick = failed. Reached on tick 150 counts.
- Settle time: (reached tick - ramp-end tick) x 0.02 s.
- IK per tick: `solve_ik` defaults (tol 1 mm, 200 iterations, damping 0.01, step 0.2), restarts = 0.
- Settled error (calibration): run the trial with tol = 0; the tip error at ramp end + 3 s. If any |qvel| >= 0.05 rad/s then: not settled, stop.
- Seeds: test targets 1001, calibration targets 2002.

# Decisions

One entry per decision: what I chose, why, and what it cost. Oldest first.
Numbers come from `NOTES.md` and `results/`.

## 1. Python and pytest

- Decision: write everything in Python (numpy only for the kinematics), and test with pytest.
- Why: I think in Python. A later ROS 2 node imports this code, so the kinematics files import only numpy and the standard library, and work on numpy 1.26 and 2.x.
- Cost: slower than C++ (speed was not measured). ROS's pytest plugins leak in through `PYTHONPATH`, so `pytest.ini` turns plugin auto-loading off.

## 2. A generic, URDF-style chain

- Decision: an arm is a `Chain`: a list of revolute joints, each with a fixed offset from its parent and a rotation axis. No SO-101 numbers in the kinematics code.
- Why: the same code must later run on the 4-joint MOGI arm, built from its URDF.
- Cost: revolute joints only. Every arm source needs a builder (`mujoco_chain.py` today, a URDF reader later).

## 3. Damped least squares IK instead of an analytic solution

- Decision: solve IK by iterating on the position Jacobian (damped least squares), not by deriving a closed-form solution.
- Why: it works for any chain without a new derivation. Jacobian-based numerical IK is the usual choice in tools such as MoveIt (default solver KDL), placo and mink.
- Cost: it is local and iterative. It can stall (see entry 5), and it gives no guarantee of finding a solution.

## 4. Rodrigues' rotation formula

- Decision: rotate about any axis with Rodrigues' formula in `fk.py`.
- Why: a generic chain can have joint axes that are not x, y or z.
- Cost: more algebra than three fixed rotation matrices, so more room for sign errors. FK was checked against hand values and against MuJoCo's own gripper position (match to 1e-6 m).

## 5. IK restarts (Dec 15 calibration)

- Decision: if an attempt fails, retry from a new random pose, up to 5 restarts.
- Why: a reference solver with one random start solved 73/100. 26 of the 27 failures ended with a joint at its limit. Damping was not the cause (0.001 / 0.01 / 0.05 gave 70 / 73 / 74). In the diagnosis, 2 restarts gave 97/100 and 5 gave 99/100. My IK with up to 5 restarts solves 100/100. The 95% bar was not lowered.
- Cost: more solves per target, and results depend on a random seed. Restarts make failures rare, not impossible. They also cannot be used inside the control loop (entry 7).

## 6. Tip ramp over joint ramp (Week 4)

- Decision: the control loop moves a target point along a straight line at 1 mm per tick (0.05 m/s at 50 Hz) and runs my IK every tick. The alternative was to solve once and interpolate joint angles.
- Why: the gripper follows a straight line at a known speed, and the test exercises my IK on every tick.
- Cost: a straight line in space can pass through poses the arm cannot follow, and the loop has no fallback. A joint ramp cannot stall like that. Both failures may come from this (hypotheses in the README).

## 7. No restarts inside the loop (Week 4)

- Decision: each tick, IK starts from the last command and uses 0 restarts.
- Why: a restart begins from a random pose, so the command would jump and the arm would jump with it.
- Cost: when IK gets stuck, for example at a joint limit, it stays stuck. Both failed trials have `shoulder_pan` at its limit and over 150 IK misses.

## 8. Send the best q on an IK miss (Week 4)

- Decision: if IK misses its 1 mm tolerance on a tick, send the best joint angles it found anyway and count the miss.
- Why: the arm keeps tracking as well as the IK can, and every miss is in the log.
- Cost: a stuck IK keeps sending a bad command. Trial 6 ended 16.1 mm from its goal with 168 misses.

## 9. Arrival tolerance from calibration, by a fixed formula (Week 4)

- Decision: tol = 2 × the worst settled error over 3 calibration goals, rounded up to a whole mm. The formula was written in `NOTES.md` before any run. If the worst error had been over 10 mm, the test would not have run.
- Why: the tolerance comes from data, and the formula leaves no room to pick a tolerance after seeing test results.
- Cost: tol rests on only 3 goals. Settled errors were 0.070 / 0.772 / 0.401 mm, so tol = 2 mm. Trial 9 ended at 2.518 mm, 0.5 mm above tol. I did not change tol after seeing that.

## 10. Keep the design after the 23/25 dev check (Week 4)

- Decision: before the test run, Claude Code ran a throwaway loop on a separate dev seed. It reached 23/25. I kept the design as written in `NOTES.md`.
- Why: the design and pass rule were written before any run. Changing the design after a result, even a dev result, would weaken the pre-registered test.
- Cost: I went into the real test knowing a dev run had scored below the bar. The test scored 23/25 as well. The dev loop's code and output were not kept, so I cannot say which dev goals failed or why.

## 11. Do not drop near-axis goals after the test (Week 4)

- Decision: after the test, I did not remove the goals near the pan axis and did not re-run. The result stays FAIL, 23/25 against a bar of 24.
- Why: dropping the hard cases after seeing results would turn a FAIL into a PASS by changing the test. The pass rule says no re-runs and no extra goals after results.
- Cost: the "in front" filter flaw (see the README) stays in the test as run, and the README reports a failure.

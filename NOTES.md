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

# Writing your own scenarios

A scenario is a single `.json` file that defines the robot, the waypoints, the
sensor network and the noise levels. Copy `scenarios/my_scenario_template.json`,
rename it, edit it, and run it:

    python run_harness.py scenarios/my_test.json              # Python
    run_harness('scenarios/my_test.json')                     % MATLAB
    julia run_harness.jl scenarios/my_test.json               # Julia

Pass a folder instead of a file to run every `.json` file in it. JSON has no
comments, so every field is explained here. The `description` field (optional)
is printed when the scenario runs.

Add `--plot` (Python/Julia) or `'Plot', true` (MATLAB) to see the scenario: the
sensors (with dashed range circles), the waypoints, the true path, your estimate,
the steps with no measurement, and your position, velocity and turn-rate errors over
time. It is the quickest way to check that a new scenario is what you meant to build.

## The robot

The state is `[x, y, vx, vy, omega]` (m, m, m/s, m/s, rad/s; `omega > 0` turns
counterclockwise). The robot moves at roughly constant speed (the magnitude of its
initial velocity) along a circular arc with turn rate `omega`. The only thing the
controller can change is `omega`: at the start of each step the robot applies
`omega <- omega + u`, and you are told `u` as `control_applied`. The controller
steers by pure pursuit from **your** estimated position, velocity direction and
turn rate, so a poor estimate (of any of the five states) sends the robot the wrong way.
The robot limits its turn rate to `robot.max_turn_rate`. It cannot slow down or stop, so
the waypoint tolerance matters: see the note on reachability below.

## Fields

| Field | Meaning |
|---|---|
| `robot.initial_state` | TRUE starting state `[x, y, vx, vy, omega]`. Never shown to your estimator. The magnitude of `[vx, vy]` is the robot's speed and must be nonzero. |
| `robot.initial_estimate` | Prior mean `[x, y, vx, vy, omega]` given to your estimator on step 0. Make it differ from `initial_state` by roughly `initial_estimate_std`. |
| `robot.initial_estimate_std` | Prior 1-sigma of each of the five states, `[sx, sy, svx, svy, somega]`, given on step 0. |
| `robot.max_turn_rate` | Largest turn rate (rad/s) the controller commands, and the limit the robot enforces on the true turn rate. The minimum turning radius is speed / `max_turn_rate`. Must be at most 4 rad/s (the true motion is integrated numerically, which is only accurate up to about that turn rate), so larger values are rejected. |
| `robot.process_noise_std` | Std of the disturbance `[v_ax, v_ay, v_alpha]` (m/s², m/s², rad/s²) acting on the true robot: random accelerations in vx and vy and a random change in turn rate, drawn once per step and held constant over it. Your estimator is **not** told these values; choosing your process-noise covariance Q is part of your design. |
| `objective.waypoints` | List of `[x, y]` points (m) the robot must visit **in order**, e.g. `[[40, 8], [40, 40], [8, 30]]`. Waypoint *n+1* is not targeted until waypoint *n* has been reached. |
| `objective.position` | Single-goal shorthand: `"position": [x, y]` means the same as `"waypoints": [[x, y]]`. Give exactly one of `waypoints` or `position`. |
| `objective.tolerance` | A waypoint counts as reached once the TRUE path during a step comes within this radius of it. The trial succeeds when the last waypoint is reached. |
| `simulation.dt` | Seconds per step. |
| `simulation.initial_offset` | *Optional, default 0.* Seconds between the prior (time 0) and the first observation. With 0, the prior and the first measurement are at the same instant: step 0 has `dt = 0` and no `control_applied`. With a value > 0, the robot drifts with zero control (process noise only) for that long before step 0, which then has `t = initial_offset`, `dt = initial_offset` and `control_applied = 0`: predict from the prior before using the measurement. The offset does not count as a step. |
| `simulation.max_steps` | The trial is a failure (TIMEOUT) if the final waypoint has not been reached by this step. |
| `simulation.seed` | Random seed. Trial `k` of `--trials N` uses `seed + k`, so runs are repeatable. |
| `sensors` | List of `{"id": "S1", "position": [x, y]}`. Add, remove or move sensors freely (at least one). |
| `sensor_model.range_noise_std` | Std (m) of the noise added to every range reading. Passed to your estimator as `measurement.range_noise_std`. |
| `sensor_model.max_range` | A sensor farther than this from the robot cannot report. `null` = unlimited. When no sensor is in range, `measurement` is empty for that step. |
| `sensor_model.selection` | Which single sensor reports each step: `"nearest"` (closest to the true robot position) or `"round_robin"` (cycle through the in-range sensors in order). **The rule changes how hard the problem is and the graded scenarios may use either one, so do not assume one.** |

## What the sensor-selection rule means for you

The rule decides which sensor's reading you get each step, so it changes how much the
measurements tell you and how hard the problem is. The graded scenarios may use either
rule (and a limited sensing range that leaves gaps in coverage), so your estimator should
work with both, and with steps that have no measurement at all.

## Reachability note

The robot cannot slow down, so if `objective.tolerance` is smaller than the minimum turning
radius (speed / `max_turn_rate`) it can circle a waypoint without ever entering the
tolerance circle. A step also moves the robot speed x `dt` metres. The harness prints a
warning if the tolerance is below either value. The example scenarios use speed 2 m/s,
`max_turn_rate` 1 rad/s, `dt` 0.5 s and tolerance 2 m.

## Ideas for scenarios worth testing

* **Sensor geometry.** Put all sensors on one side of the map, or in a line
  (range-only measurements from collinear sensors are ambiguous across the
  line). Try a single sensor.
* **Selection rule.** Run the same layout with `"nearest"` and `"round_robin"` and compare
  (`scenarios/default.json` is the nearest-sensor case, `scenarios/waypoints.json` uses
  round robin).
* **Coverage gaps.** Set `max_range` small so the robot travels with no
  measurement for stretches (see `scenarios/sparse_coverage.json`).
* **Bad prior.** Make `initial_estimate` far from `initial_state` and raise
  `initial_estimate_std` to match, including a wrong initial velocity or turn rate.
* **Turning.** Put waypoints so the robot must turn hard, or lower `max_turn_rate`
  (raise `tolerance` to match) and see how the filter copes with a large turn rate.
* **Noise.** Raise `range_noise_std` or `process_noise_std`. Lower
  `process_noise_std` to zero to check your filter does not become overconfident
  and ignore measurements.
* **Goal placement.** Put a waypoint next to or far from the start, or right
  next to a sensor (a range measurement near a sensor has a badly behaved
  Jacobian).
* **Waypoint routes.** Chain several waypoints (see `scenarios/waypoints.json`)
  so the robot turns corners, doubles back, or passes through a coverage gap
  and then back into sensor range. Remember to raise `max_steps` to cover the
  whole route. A waypoint is only checked in order: passing near a later
  waypoint early does not count.
* **Time step.** Change `dt` -- your estimator must use `observation.dt`
  rather than assume a value.

Your estimator is graded on scenarios you have not seen, so make sure it does
not depend on any particular layout. It only ever sees what is in
`observation` and its own `context`.

## Notes

* Random numbers differ between the Python, MATLAB and Julia harnesses, so the
  same scenario and seed gives slightly different noise in each. Step counts
  and errors should be statistically similar, not identical.
* The scenario's `description` is for you; nothing reads it except the printout.

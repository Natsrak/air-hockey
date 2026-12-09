# Wall-bounce study

Measured puck bounces off the real table's rails. They are targets for the simulated table's wall response; the MuJoCo contact parameters have not been fitted to them yet ([physics README](../../src/decision_making/physics/README.md)). The camera recorded 1280×720 frames at 120 fps. Each bounce was marked by hand in a review tool, and incoming and outgoing velocities were fitted over short windows (about 9 positions) on each side of the impact.

Each trial has a CSV (one row per marked bounce: status, wall, incoming/outgoing normal and tangential velocity, restitution, energy loss and fit diagnostics) and a PNG of outgoing against incoming normal speed.

| Trial | Wall (camera frame) | Accepted bounces | Restitution (through-origin fit) |
|---|---|---:|---:|
| `trial1_top` | x_min | 10 | 0.4704 |
| `trial2_top` | x_min | 1 | 0.4752 |
| `trial3_top` | x_min | 5 | 0.4699 |
| `trial4_bottom` | x_max | 10 | 0.4035 |
| `trial5_bottom` | x_max | 8 | 0.4450 |
| `trial6_right` | — | 0 | — |
| `trial7_left` | y_min | 6 | 0.6157 |
| `trail8_cbl` | corner (bottom-left) | 0 | — (corner hits have no single restitution) |

Restitution is `e = |v_normal_out / v_normal_in|`. The fit is the slope through the origin of outgoing against incoming normal speed over accepted bounces. The values are finite-window velocity estimates: spin is not measured, and the fits don't correct for friction between the windows and the impact.

The recording and review code (`physicsStudy/`) was removed from this branch; see [docs/ARCHIVE.md](../../docs/ARCHIVE.md).

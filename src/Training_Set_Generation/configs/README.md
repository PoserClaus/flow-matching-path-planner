# Generating training data

**Easiest: the app.** Set the config, click *Generate*, see the dashboard:

```
cd src/Training_Set_Generation
..\..\.venv\Scripts\streamlit run App.py
```

(Install once from the repo root: `pip install -r requirements.txt`.)

The app has a second page, **Preprocessing**: it smooths the paths of a dataset with a B-spline,
computes a speed profile (v, ω, a over time) from the vehicle limits, shows both on top of the original
points and saves the result to `Test_Sets/Profile/`. This is not part of the training data, it shows how the
network output would be prepared for the controller. Code and file format: `Trajectory_Profile.py`.

Third page, **Training**: trains the flow matching network (`Flow_Matching/`) on one or more datasets,
every setting of the network and the training is shown in the sidebar. Runs are saved to
`Flow_Matching/Runs/<time>/` (config, history, model) and can be compared and inspected afterwards
(sampled paths on validation scenes). Command line: `python -m Flow_Matching.Train Test_Sets/<name>.npz`.

Package for a drivability check (scenes + expert paths + smoothed trajectories with speed profile +
a pre-check + a German LIESMICH.md), readable without this code:
`python Export_Feasibility.py --profile Test_Sets/Profile/<name>.npz` → `Test_Sets/Fahrbarkeit/<name>.zip`.

**Or from the command line**, from `src/Training_Set_Generation`:

```
cd src/Training_Set_Generation

python Generate_Testset.py --n-scenes 2                 # 1. quick test
python Generate_Testset.py                              # 2. generate with configs/default.json
python Dashboard_Testset.py                             # 3. overview of the newest dataset (click a picture: next pose)
python Plot_Testset.py                                  #    browse every pair (← → pair, ↑ ↓ scene)
python Plot_Testset.py --pdf all.pdf                    #    or: all scenes as a scrollable PDF
```

Every run creates a new file `Test_Sets/<date>_<time>.npz`, nothing gets overwritten.
The config used is stored inside the dataset (`meta["config"]`) and shown in the dashboard.
Dashboard and viewer open the newest dataset; pass a path to open an older one.

Own experiment: copy `configs/default.json`, change what you want, then
`python Generate_Testset.py --config configs/my_test.json`.

Options: `--config` (config file), `--out` (own file name instead of date/time), `--n-scenes`, `--seed`,
`--overwrite` (only needed with `--out` if that file already exists).

Load in training:

```python
from Dataset_Format import load_dataset
d = load_dataset("Test_Sets/2026-11-17_14-32-05.npz")
d["obs/lidar"], d["goal_rel"], d["traj"], d["mask"], d["weight"], d["scene_id"]
d["v0"], d["omega0"]          # speed and turn rate at the pose (network input)
d["episode_id"], d["step"], d["perturbed"], d["profiles"]   # where the sample comes from
d["meta"]["config"]          # config used to generate it
```

Fields are explained in `Dataset_Format.py`. Split train/val by `scene_id`, not by sample.

# Config

Units: metres, radians. `[a, b]` = random value between a and b.

| Key | Meaning |
|---|---|
| `seed` | Random seed. Same seed = same dataset. |
| `n_scenes` | Number of random scenes. |
| `car.radius` | Robot size (modelled as a circle). Ignored with `car.rechteck`. |
| `car.rechteck` | `true`: check paths with the robot rectangle, dimensions and buffer from `fahrzeug.py`. `{"puffer": 0.08}` overrides single values. A* plans with the inner circle (half the shorter side + buffer); if the stored part of a path hits an obstacle with the rectangle, A* plans again with more distance (up to the outer circle), then a smaller buffer is accepted (never contact), otherwise the path is dropped. A standing robot must also be able to turn on the spot into the path without contact; extra turned poses (`rollout.turn_prob`) only get headings where that works. Missing: circle only (all configs up to v3b). |
| `rollout.commit_update` | `true`: with `commit_ratio`, keep only the side of the old route (left/right of an obstacle). If a new path passes on the same side, the new path is used, so the distance costs also apply while driving. Missing: the old route is kept as it is. |
| `scene.type` | Scene generator. `"parcours"`: structures built from Euro boxes in a row (sometimes a thin board): bottleneck, corridor, U-shape (dead end), L-shape (corner), long row, plus single boxes. `"random_boxes_random_start"`: single boxes only. |
| `scene.params.n_structures` | `parcours`: number of structures per scene. More parameters (passage width, wall lengths, board share, …) in `Scenes/Parcours.py`. |
| `scene.params.trap_prob` | `parcours`: share of scenes that start inside a U-shape (dead end), looking into it, with the goal behind its back wall. Needs `pairs.from_scene`. |
| `scene.params.bounds` | Drivable area `[xmin, xmax, ymin, ymax]` in m, walls are placed directly outside. Lab: about 5.4 × 5.5 m (L-shaped room, measured from the SLAM map in `data/`). |
| `scene.params.n_boxes` | Number of (single) boxes per scene. |
| `scene.params.box_length`, `box_width` | Box size range in m. Lab boxes are 0.60 × 0.40 m (Euro boxes), measured from the SLAM map in `data/`. |
| `scene.params.allow_overlap` | `random_boxes_random_start`: boxes may overlap and merge into one obstacle. |
| `scene.params.reachable_radius` | `random_boxes_random_start`, `parcours`: > 0: only scenes where a circle of this radius (m) gets from start to goal. |
| `scene.params.require_blocking` | Keep `false` (has no effect on the dataset). |
| `pairs.per_scene` | Drives (random start + goal) per scene. |
| `pairs.min_dist` | Minimum distance between start and goal. |
| `pairs.min_clearance` | Minimum free space around start and goal. |
| `rollout.enabled` | `true`: the robot drives `step` m along the path of its driver profile (at most to the visibility limit), faces the driving direction, scans and plans again until it reaches the goal. Every pose is a sample. `false`: only the start of each drive. |
| `rollout.step` | Distance driven between two plans (m). |
| `rollout.max_steps` | Drives that have not arrived after this many poses are stopped. |
| `rollout.perturb_prob` | Share of poses that get an extra sample from a shifted pose (teaches the network to get back onto the path). The drive continues from the unshifted pose. |
| `rollout.perturb_lateral`, `perturb_yaw_deg` | Max. sideways shift (m) and rotation (°) of a shifted pose. |
| `rollout.use_speed` | `true`: the robot drives the smoothed path with a speed profile and has a speed at every pose (`v0`, `omega0` in the dataset, network input). Standing: every path is allowed. Moving: only paths it can follow from its current motion (no jump in direction, no turning back, curves and braking within the limits). If none exists it brakes as far as needed, if necessary to a stop, and plans again. |
| `rollout.stop_prob` | Share of poses where the robot stops (`v0 = 0`), so the network also sees standstill in the middle of a drive. |
| `rollout.max_dev` | m. A moving robot starts the smoothed curve in its driving direction; it may deviate this far from the path, otherwise the path counts as not drivable from the current motion. |
| `vehicle` | Vehicle limits for the speed profile and the drivability check: `v_max`, `a_max`, `d_max` (braking), `omega_max`, `a_lat_max`, `alpha_max`, plus smoothing (`smoothing`, `knot_spacing`). See `Trajectory_Profile.py`. |
| `profiles` | Driver profiles. Each profile plans one path with its own solver parameters, e.g. `{"name": "vorsichtig", "safety_margin": 0.2}` (boxes inflated more) or `{"name": "mittig", "clearance_weight": 2.0, "clearance_range": 0.6}` (keeps distance where it costs little detour). Optional `"weight"` = how often the profile occurs. Equal paths are merged, weight = share of profiles driving it. Without `profiles`, A* finds alternatives with penalty costs (`max_paths`, `length_tau`). |
| `solver.type` | Path solver. |
| `solver.params.resolution` | Grid cell size. Smaller = more precise, slower. |
| `solver.params.max_paths` | Without `profiles`: max. number of different paths per pose. |
| `solver.params.min_path_distance` | How far apart two paths must be to count as different. |
| `solver.params.max_length_ratio` | Drop paths longer than this × the shortest. |
| `solver.params.length_tau` | Without `profiles`: preference for short paths. Smaller = stronger preference. |
| `solver.params.safety_margin` | Extra distance to obstacles (a profile can override it). With `car.rechteck` the default is the buffer and smaller values are raised to it. |
| `solver.params.clearance_weight`, `clearance_range` | Extra cost near obstacles (0 = off), usually set per profile. |
| `sensors` | Sensors measured at each pose. Output: `obs/<type>`. |
| `sensors[lidar].n_beams` | Number of LiDAR beams (real robot: 1450). |
| `sensors[lidar].max_range` | LiDAR range (real robot: 12 m). |
| `sensors[lidar].dropouts` | Simulate the measurement dropouts of the real sensor (edges, surfaces, sectors hidden by the robot). Calibrated on `data/`, check with `python Compare_Lidar_Real.py`. |
| `sensors[lidar].no_return_value` | Value for "no echo". `null` = `inf` like the real sensor. |
| `trajectory.n_points` | Points per path (= network output size). |
| `trajectory.expert_sees` | `"scene"`: A* knows the whole scene. `"scan"`: A* only knows the obstacles in the start LiDAR scan, hidden space counts as free. Then a path only depends on what the network sees. |
| `trajectory.horizon` | `"full"`: whole path to the goal, `n_points` spread evenly. `"local"`: path cut at the visibility limit, the goal or `(n_points - 1) * spacing`, fixed point spacing, rest masked. |
| `trajectory.spacing` | Point spacing in m for `"local"`. |
| `trajectory.cut_at_visibility` | `"local"`: end the path where the robot circle leaves the free space seen at the start. |
| `trajectory.merge_distance` | `"local"`: cut paths closer than this (m) become one path, weights are added. |
| `trajectory.min_length` | `"local"`: drop paths whose valid part is shorter (m). |

Choosing the horizon: `python Analyze_Horizon.py --pairs 200` compares the full-knowledge expert with
the scan-only expert and shows up to which length paths still match the start scan.

More parameters (box sizes, sensor noise, …): see the `Config` class in the matching file
in `Scenes/`, `Solvers/` or `Sensors/`.

Runtime: about 12 s per scene with the default config (parcours, rollout with speed, 4 profiles) → 20 scenes ≈ 4 min. Test with `--n-scenes 2` first.

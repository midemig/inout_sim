# INOUT simulated test bench

Sequences of the Summit XL on `urjc_campus_scan.world` (Gazebo) that cover the indoor / outdoor cases, with an
absolute ground truth, indoor/outdoor labels and the GNSS of `gnss_sim` (ZED-F9P receiver model).

## 1. Plan

    PYTHONPATH=~/gnss_sim_ws/src/gnss_sim/gnss_sim_core ~/gnss_sim_ws/.venv/bin/python bench/plan_bench.py [--keep-valid]

Writes `bench/plan/`: one YAML per sequence (route for `route_follower`: start, waypoints, waits, speed, plus
metadata: category, expected timeline, date, UTC start, seed), `summary.md`, `map_all.png`, `timelines.png`,
`pilot.txt` (20 sequences).

The free space comes from the world itself:
- every collision mesh in the world's SDFs (obstacles between 0.15 and 1.6 m above the local ground);
- the ground the robot drives on (terrain, excavation, concrete, building 3's floors), with slopes over 8°
  blocked (the excavation pit north-east of building 3);
- 0.45 m clearance for planning; a route is valid if every waypoint keeps 0.36 m from any collision and every
  turn in place (reversals, waits) keeps 0.8 m.

`--keep-valid` keeps the routes that are still valid and composes only the others again, with a per-sequence
random generator. Use it whenever the world or the planner changes, so that sequences already generated keep
their routes.

## 2. Generation

    source /opt/ros/rolling/setup.bash && source ~/inout_ws/install/setup.bash
    python3 bench/run_bench.py [--list bench/plan/pilot.txt | --seqs seq_001 ...] [--jobs 2] [--out ~/inout_data/bench]

For each sequence:
1. Gazebo with the route (`campus_summit.launch.py gnss:=false`), in its own ROS domain and Gazebo partition,
   while `ros2 bag record` (MCAP, zstd) records the raw topics;
2. the follower ends the simulation when the route is done. If the robot makes less than 0.3 m of progress in
   60 s, it logs `ROUTE STUCK` and the sequence is marked as failed;
3. `postprocess.py` writes the final sequence and deletes the raw bag.

Sequences that are already done (`meta.yaml` present) are skipped. Two jobs run at a real-time factor of
about 1 on this machine.

## 3. Contents of a sequence (`~/inout_data/bench/seq_XXX/`)

| file | content |
|---|---|
| `bag/` | ROS 2 bag (MCAP, zstd, `metadata.yaml`): `/front_laser/points` (10 Hz), `/imu/data`, `/robotnik_base_control/odom`, `/tf`, `/tf_static`, `/joint_states`, `/clock` (100 Hz), `/ground_truth`, `/gps/fix` (NavSatFix with the filter's covariance), `/gnss_sim/satellites`, `/gnss_sim/truth` |
| `gt_world.tum` | base_footprint in the Gazebo world (ENU at 40.283644, −3.821479, h 730.25 m) |
| `gt_map.tum` | base_footprint in the URJC map frame (UTM 30N − (430170, 4459530)) |
| `labels.csv` | t, class (`in` roofed, `covered` walkway bridge, `out`) along the ground truth |
| `meta.yaml` | plan metadata, UTC start, timeline segments from the ground truth, GNSS summary |

Simulation time starts at 0. UTC = `utc_start` + (t − `sim_start`). The first 5 s after the spawn are dropped.

GNSS: `gnss_sim` with `config/urjc.yaml`, along the antenna's true position at 1 Hz:
- ephemerides, weather and real orbit/clock errors of the sequence's date;
- the session atmosphere seeded by the sequence's seed;
- the receiver's navigation filter.

The stamp is the measurement epoch, and the log time adds 45 ms of driver latency.

## 4. Summary

    ~/gnss_sim_ws/.venv/bin/python bench/summarize.py [--out ~/inout_data/bench]

Writes `<out>/summary.md`: per sequence and pooled, the GNSS horizontal error per class, the fix rate, and the
share of epochs inside the reported 1σ.

## 5. Known limitations

- **Indoor GNSS:** in the real recordings the receiver tracks ~14 weak satellites indoors; the simulator tracks
  about 4. As a result, a sequence that starts indoors has almost no fix until it goes out (see the gnss_sim
  reports).
- **Reported covariance:** the filter's covariance is optimistic, as it was in the validation against the real
  recordings.
- **Building model:** the cadastre/IGN building model used for the GNSS is not the same as the scanned
  building in Gazebo. The labels come from the GNSS scene.

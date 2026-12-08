# Warehouse Robot: Payload-Mass Estimation, EKF Localisation and Control

**ELL7102 · Scenario 3 · Group 6**

A ROS 2 package for a four-wheel skid-steer warehouse robot in Gazebo Fortress. The robot does three things on its own:

1. **Estimates its unknown payload mass** from a short torque-excitation manoeuvre.
2. **Localises itself** with an Extended Kalman Filter that fuses four UWB range beacons with the IMU and wheel encoders.
3. **Delivers the payload** to the **red** unloading zone if it is heavy (> 5 kg) or the **green** zone if it is light, steering only on its *estimated* state.

Ground truth (`/true_pos_and_vel`) is used only by the benchmark node for evaluation. No estimator or controller subscribes to it.

---

## Features

| Part | Node | What it does |
|---|---|---|
| Phase 1: calibration and mass identification | `parameter_estimator` | Beacon noise σ_d (MLE and robust MAD, compared with the CRLB), range and IMU biases, and payload mass from a linear-in-parameters regression with viscous and Coulomb friction. Five estimators: `ols_imu`, `rls_imu` (online), `gls_enc`, `map_imu`, `mmse_imu`. |
| Phase 2: localisation | `ekf_node` | EKF on `[x, y, θ, v, ω, δ]` with beacon ranges, gyro, encoders, IMU yaw and a "course over ground" heading update. δ is the unknown IMU yaw offset (the simulated IMU reports yaw relative to the spawn pose). |
| Phase 3: mission control | `controller` | State machine `WAIT → STATIC → DYNAMIC → DECIDE → NAVIGATE → DONE`, a go-to-goal law and a PI wheel-torque loop with mass feed-forward. |
| Bonus: kinematics identification | `kinematics_id` | Fits the empirical forward-kinematics matrix `[v, ω]ᵀ = J [ω_L, ω_R]ᵀ` from sensor data only. |
| Evaluation | `benchmark`, `plot_results` | Compares estimates with ground truth, writes CSV/JSON metrics and draws figures. |
| Visualisation | `payload_indicator.py`, `PayloadPanel`, `HeadlightIndicator` | A Gazebo GUI panel showing mass, zone and phase, plus robot headlights that change colour with the estimation progress. |

---

## Requirements

- **Ubuntu 22.04** on an **x86-64** machine. On Windows, use WSL2 with Ubuntu 22.04.
- **ROS 2 Humble**
- **Gazebo Fortress** (Ignition Gazebo 6)

`lib/libRangeBeaconPlugin.so` is a prebuilt x86-64 Linux binary, so the simulation will not run on ARM machines or other Ubuntu/Gazebo versions.

---

## Installation

### 1. Clone into a ROS 2 workspace

```bash
mkdir -p ~/ros2_ws/src
cd ~/ros2_ws/src
git clone https://github.com/<your-github-username>/<repo-name>.git estimation_group_6_project
```

The folder name inside `src/` does not matter. colcon finds the package by the name in `package.xml`, which is `estimation_group_6_project`.

### 2. Install dependencies

```bash
cd ~/ros2_ws
source /opt/ros/humble/setup.bash
sudo rosdep init        # only needed once per machine; ignore the error if already done
rosdep update
rosdep install --from-paths src --ignore-src -r -y
```

If rosdep cannot resolve something, install the packages directly:

```bash
sudo apt install \
  ros-humble-ros-gz ros-humble-ros-ign-gazebo ros-humble-ros-ign-bridge \
  ros-humble-ign-ros2-control ros-humble-ros2-controllers ros-humble-controller-manager \
  ros-humble-xacro ros-humble-robot-state-publisher \
  libignition-gazebo6-dev libignition-gui6-dev libignition-rendering6-dev \
  qtdeclarative5-dev qtquickcontrols2-5-dev nlohmann-json3-dev \
  python3-numpy python3-matplotlib
```

### 3. Build

```bash
cd ~/ros2_ws
colcon build --packages-select estimation_group_6_project
source install/setup.bash
```

Run `source ~/ros2_ws/install/setup.bash` in **every new terminal**, or add it to your `~/.bashrc`.

---

## Running

### Option A: everything in one command (recommended)

```bash
# Test run: known payload mass (the benchmark gets the true mass for error metrics)
ros2 launch estimation_group_6_project warehouse_estimation.launch.py mass:=6.2

# Evaluation run: random hidden payload drawn from Uniform(2, 8) kg
ros2 launch estimation_group_6_project warehouse_estimation.launch.py mode:=eval
```

| Argument | Default | Description |
|---|---|---|
| `mode` | `test` | `test` uses the given `mass`; `eval` draws a random hidden mass |
| `mass` | `3.0` | Payload mass in kg (`mode:=test` only) |
| `mass_estimator` | `rls_imu` | Estimate that drives the zone decision: `ols_imu`, `rls_imu`, `gls_enc`, `map_imu`, `mmse_imu` |
| `bonus` | `true` | Also start the `kinematics_id` node |
| `output_dir` | `~/estimation_results` | Where results are written |
| `pipeline_delay` | `7.0` | Seconds to wait for Gazebo and the controllers before starting the estimation nodes |
| `headlight_mode` | `progress` | Headlight colour while estimating: `progress` or `estimate` (live mass) |
| `x`, `y`, `yaw` | `0.0` | Robot spawn pose |

### Option B: simulation and pipeline in separate terminals

```bash
# Terminal 1: simulation (warehouse_test = known mass, warehouse = random mass)
ros2 launch estimation_group_6_project warehouse_test.launch.py mass:=6.2

# Terminal 2: estimation pipeline
ros2 launch estimation_group_6_project full_pipeline.launch.py true_mass:=6.2
```

In this mode the defaults are `output_dir:=/tmp/estimation_results` and `bonus:=false`. To run the simulation without the Gazebo window, add `headless:=true` to the Terminal 1 command.

---

## What happens during a run

| Phase | Robot | Headlights |
|---|---|---|
| Waiting for mission | Stationary | White |
| `static` | At rest; beacon noise and sensor biases are calibrated | Blue |
| `dynamic` | Open-loop torque excitation (ramp, hold, brake); RLS mass estimate runs online | Blinking, blue → yellow |
| `decide` | Batch estimators run and the final mass is published | Yellow, blinking |
| `navigate` | Drives to the red zone (7.5, 4.5) if m̂ > 5 kg, or the green zone (7.5, −4.5) otherwise | Solid red or green |
| `done` | Stops in the zone | Solid red or green |

---

## Results

The benchmark writes to `output_dir` every 12 s and again on Ctrl-C:

| File | Contents |
|---|---|
| `trajectory.csv` | Estimated vs. true pose and velocity, plus the EKF covariance when logged |
| `mass_rls.csv` | Online (RLS) mass estimate over time |
| `metrics.json` | Error statistics per phase, final vs. true mass, and the robot's final distance to each zone |
| `calibration_data.npz` | Raw calibration and excitation data from Phase 1 |
| `kinematics.json` | Identified kinematics matrix J, effective radius and track (bonus) |
| `trajectory.png`, `states.png`, `errors.png`, `mass_estimate.png` | Figures (errors drawn with the EKF's ±3σ bounds) |

To redraw the figures from a finished run:

```bash
ros2 run estimation_group_6_project plot_results ~/estimation_results
```

---

## ROS topics

| Topic | Type | Direction |
|---|---|---|
| `/beacon1/range` … `/beacon4/range` | `std_msgs/Float64` | Simulation → estimator, EKF |
| `/imu/data` | `sensor_msgs/Imu` | Simulation → estimator, EKF |
| `/joint_states` | `sensor_msgs/JointState` | Simulation → estimator, EKF |
| `/true_pos_and_vel` | `nav_msgs/Odometry` | Simulation → **benchmark only** |
| `/estimation/state` | `nav_msgs/Odometry` | EKF pose and velocity with covariance |
| `/estimation/state_vector` | `std_msgs/Float64MultiArray` | `[x y θ v ω]` + flattened 5×5 covariance |
| `/estimation/payload_mass` | `std_msgs/Float64` | Final mass estimate (published once) |
| `/estimation/payload_mass_rls` | `std_msgs/Float64` | Online mass estimate |
| `/estimation/calibration` | `std_msgs/String` | JSON with all estimates, variances and CRLBs |
| `/estimation/kinematics` | `std_msgs/Float64MultiArray` | `[J11 J12 J21 J22]` (bonus) |
| `/mission/phase` | `std_msgs/String` | Current mission phase |
| `/mission/goal` | `geometry_msgs/PointStamped` | Selected unloading-zone goal |
| `/wheel_effort_controller/commands` | `std_msgs/Float64MultiArray` | Wheel torques |
| `/payload/status` | `std_msgs/String` | JSON status for the Gazebo panel and headlights |

---

## Configuration

- `config/params.yaml`: all node parameters (noise levels, EKF tuning, excitation profile, controller gains, the 5 kg zone threshold).
- `config/estimation_overrides.yaml`: applied on top of `params.yaml` by `warehouse_estimation.launch.py`. It describes what this simulation publishes (beacon message type, wheel joint order, tare-mass convention).
- Zone and beacon positions are defined in `estimation_group_6_project/core/models.py`.

---

## Package layout

```
estimation_group_6_project/
├── CMakeLists.txt, package.xml
├── config/                     # parameters and Gazebo GUI layout
├── launch/
│   ├── warehouse_estimation.launch.py   # simulation + pipeline
│   ├── warehouse_test.launch.py         # simulation, known mass
│   ├── warehouse.launch.py              # simulation, random mass
│   └── full_pipeline.launch.py          # estimation nodes only
├── worlds/main_world.sdf       # warehouse, beacons, unloading zones
├── models/mobile_robot/        # robot URDF/xacro, meshes, controller config
├── lib/libRangeBeaconPlugin.so # prebuilt range-beacon Gazebo plugin
├── src/                        # C++ Gazebo plugins (PayloadPanel, HeadlightIndicator)
├── scripts/                    # node entry points for `ros2 run`
└── estimation_group_6_project/ # Python nodes
    └── core/                   # ROS-independent estimation and control (pure numpy)
```

---

## Troubleshooting

- **The robot barely moves, or the estimator ends in `rls_fallback`.** A previous run is still alive and fighting the new one over the wheel commands. Find and stop it, then relaunch:
  ```bash
  pgrep -af estimation_group_6_project
  pkill -f estimation_group_6_project
  ```
- **"Package 'estimation_group_6_project' not found", or the robot appears without meshes.** The terminal has not sourced the workspace. Run `source ~/ros2_ws/install/setup.bash`.
- **The mass estimate is off by about 10.5 kg.** Flip `tare_includes_wheels` in `config/params.yaml`.
- **The Gazebo window is black or very slow under WSL.** Try `export LIBGL_ALWAYS_SOFTWARE=1` before launching, or run the simulation with `headless:=true`.

---

## Acknowledgements

- The warehouse world and robot model are based on [AbhoySB-03/warehouse_robot_simulation](https://github.com/AbhoySB-03/warehouse_robot_simulation).
- `libRangeBeaconPlugin.so` is the prebuilt range-beacon plugin provided with the ELL7102 course.

## License

Group 6's code is released under the Apache-2.0 license, as declared in `package.xml`.

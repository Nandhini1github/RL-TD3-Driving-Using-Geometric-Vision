# TD3 Reinforcement Learning based Driving Controller using Geometric Vision

Can a car learn steering and acceleration from camera measurements, then use the same policy in a different simulator? A frozen TD3 ensemble completed **598 of 600 held-out Gymnasium routes** and drove a parked-car approach and two marked bends in **CARLA 1.0**. In CARLA, stereo vision measured the obstacle ahead, TD3 drove the approach, and a deterministic brake brought the vehicle to rest with **3.45 m of camera-to-box clearance**.

## Watch TD3 drive in CARLA

### Stereo guided braking

| Front camera and fitted lane | Stereo depth |
|:---:|:---:|
| <a href="results/carla_td3/media/front-camera.mp4"><img src="results/carla_td3/media/front-camera.gif" alt="TD3 approaching a parked car" width="384"></a> | <a href="results/carla_td3/media/stereo-depth.mp4"><img src="results/carla_td3/media/stereo-depth.gif" alt="Stereo depth estimated from the matching camera frames" width="384"></a> |

#### Visual speed and stereo range

<a href="results/carla_td3/media/telemetry.mp4"><img src="results/carla_td3/media/telemetry.gif" alt="Visual speed and stereo range plotted against simulation time" width="768"></a>

[Front camera (MP4)](results/carla_td3/media/front-camera.mp4) · [Stereo depth (MP4)](results/carla_td3/media/stereo-depth.mp4) · [Plots (MP4)](results/carla_td3/media/telemetry.mp4)

### TD3 on left and right bends

| Front camera and fitted lane | Stereo depth |
|:---:|:---:|
| <a href="results/bend_stereo/media/front-camera.mp4"><img src="results/bend_stereo/media/front-camera.gif" alt="TD3 following the left and right bends" width="384"></a> | <a href="results/bend_stereo/media/stereo-depth.mp4"><img src="results/bend_stereo/media/stereo-depth.gif" alt="Stereo depth estimated from the matching camera frames" width="384"></a> |

#### Visual speed and applied steering

<a href="results/bend_stereo/media/telemetry.mp4"><img src="results/bend_stereo/media/telemetry.gif" alt="Visual speed and applied steering plotted against simulation time" width="768"></a>

[Front camera (MP4)](results/bend_stereo/media/front-camera.mp4) · [Stereo depth (MP4)](results/bend_stereo/media/stereo-depth.mp4) · [Plots (MP4)](results/bend_stereo/media/telemetry.mp4)

**See how the stereo depth was calculated.** The four-panel replay shows the rectified left and right images, the disparity from OpenCV StereoSGBM, and depth in metres. Yellow crosses identify a sample match. Its horizontal shift in pixels gives depth through `Z = fB/d`. The bend footage and stereo breakdown use the same 400 synchronized frames, checked against the valid-depth fraction and obstacle range recorded during control. [Watch the stereo breakdown](results/bend_stereo/media/stereo-geometry.mp4) · [Left-pass telemetry](results/bend_stereo/left/frames.csv) · [Right-pass telemetry](results/bend_stereo/right/frames.csv)

#### Chase-camera runs and tracking results

[Watch the chase-camera runs used for the table below](results/carla_bends/media/td3-bends.mp4)

The same frozen TD3 weights drove in opposite directions on a curved section of Town10HD_Opt. Each pass starts from rest and runs for 20 simulated seconds. The cyan line on the front camera is a curved fit to visible lane paint. The chase camera shows the car’s position on the road. TD3 receives the fitted lane, visual speed, stereo obstacle measurements and previously applied commands. The map supplies the initial spawn and independent tracking reference.

| Pass | Distance driven | Vehicle heading change | Lateral tracking RMSE | Brake override frames | Recorded collisions |
|---|---:|---:|---:|---:|---:|
| Left | 60.7 m | 67.1° left | 9.3 cm | 23/200 | 0 |
| Right | 71.5 m | 90.0° right | 17.6 cm | 1/200 | 0 |

The map trace and tracking RMSE compare the vehicle’s center with the **assigned lane** throughout each pass. The steering graph shows the commands applied to the car. The indicator identifies frames where the safety supervisor took over braking. [Bend metrics](results/carla_bends/metrics.json) · [Left pass telemetry](results/carla_bends/left/frames.csv) · [Right pass telemetry](results/carla_bends/right/frames.csv)

## Why TD3?

Steering and acceleration are continuous. TD3 learns an actor that can issue both commands directly from lane position, camera-estimated speed, obstacle geometry and its previous commands. The actor first imitates driving demonstrations. During offline training, two critics estimate how much future camera-derived reward an action will earn. TD3 uses the lower estimate in its training target and updates the actor less often than the critics. These choices limit the effect of overoptimistic action values. Keeping an imitation term during training anchors the actor to demonstrated behavior.

During steering training, TD3 keeps the longitudinal policy fixed and learns from current camera measurements and a short history of visible lane markings. Three runs use the same recorded drives with different training seeds (37, 83, and 109). Each seed sets the starting network weights, the sequence of training batches, and the small random changes TD3 makes to actions when training its critics. In CARLA, all three trained policies see the same camera observations. The controller uses their median steering request and their median acceleration request at each step. [How the project uses random seeds](docs/td3-experiment.md#how-the-project-uses-random-seeds)

## Training and testing

<img src="docs/TD3-Training-Workflow.png" width="660" alt="Offline TD3 training in Gymnasium, from camera-based driving examples through imitation, reinforcement learning and validation.">

<img src="docs/TD3-Testing-Workflow.png" width="660" alt="Frozen TD3 policies tested on 600 Gymnasium routes and in CARLA braking and bend trials.">

## What the stereo cameras measured

The CARLA rig used two synchronized 960 × 540 RGB cameras spaced 0.32 m apart. Rectification aligned their image rows. OpenCV StereoSGBM matched features between the views, producing a horizontal disparity `d`. Optical depth was `Z = fB/d`, with focal length `f` in pixels and camera separation `B` in metres. The controller used the estimated range and bearing of a connected group of points above the road in the driving lane. Successive pavement images supplied speed. [Geometry, calibration and coordinate frames](docs/technical-report.md)

The same frozen steering and longitudinal weights used in Gymnasium ran unchanged on Town10HD_Opt. The simulator supplied the initial scene and rendered sensor images. During driving the actor and brake received camera estimates. Reference depth, vehicle pose and velocity, map centerline, parked box and collision events were used for scoring. [Run metadata and checkpoint hashes](results/carla_td3/run.json) · [Control loop](carla_integration/drive.py)

| Single CARLA approach | Measured result |
|---|---:|
| Control frames / frames with brake override | 96 / 25 |
| Recorded collisions | 0 |
| Final distance from left camera to parked box | 3.45 m |
| Stereo obstacle-range mean absolute error | 0.43 m |
| Lane-offset estimation RMSE | 0.051 m |
| Vehicle tracking RMSE against the lane center | 0.007 m |
| Camera speed RMSE against simulator velocity | 0.83 m/s |
| Median vision time / median TD3 ensemble inference time on CPU | 88.68 ms / 0.73 ms |

![TD3 approach with measured stereo range versus box range, visual speed during brake override, and depth error by distance](results/carla_td3/media/carla.png)

The 0.43 m range error describes one obstacle surface. Dense depth was less accurate at longer range. At 3–8 m, 36.1% of reference pixels had valid predictions, with 0.52 m mean absolute error. At 16–30 m, coverage was 64.8% and mean absolute error was 5.99 m. This single drive demonstrates closed-loop transfer on a straight road. The bend video tests curved-road tracking separately. Traffic and varied weather require further trials. [Depth results by range](results/carla_td3/metrics.json) · [Replayable stereo examples](results/carla_td3/sample_points.json)

## Gymnasium route completion

All controllers drove the same **600 held-out routes**, with 200 straights, 200 bends and 200 obstacle bypasses. They use the same camera-derived lane history. The pure pursuit baseline steers toward the estimated lane center 3.5 m ahead and uses a speed rule targeting 4.0 m/s. Both TD3 controllers learn steering and acceleration.

| Controller | Clean finishes | Lateral tracking RMSE | Contacts |
|---|---:|---:|---:|
| Offline TD3 | 598/600 (99.7%) | 14.61 cm | 0 |
| Pure pursuit | 594/600 (99.0%) | 14.78 cm | 0 |
| Online TD3 | 500/600 (83.3%) | 15.88 cm | 0 |

Offline TD3 finished four more routes than pure pursuit and reduced mean per-route lateral RMSE by **0.17 cm**. On the 594 routes both finished, RMSE was 14.64 cm for offline TD3 and 14.80 cm for pure pursuit. The adjusted paired interval for the completion gain spans 0 to 1.5 percentage points, so a tie in completion remains plausible. [Paired offline TD3 and pure pursuit scores](docs/td3-committee.md) · [Watch the obstacle bypass](results/tracking/controllers.mp4)

![Clean finishes and lateral tracking error on straight, bend and obstacle-bypass routes for offline TD3, pure pursuit and online TD3](results/online_td3/comparison.png)

### Why use pure pursuit as the teacher?

The camera already estimates the lane center several metres ahead. Pure pursuit turns the sideways offset of one lookahead point into a continuous steering command. A separate speed rule supplies the acceleration example. Together they can label a recorded frame, including one where the car has drifted off center. A Stanley controller could also use the measured lateral and heading errors. MPC would require choosing a prediction model, cost and horizon. Pure pursuit gave this experiment a teacher whose steering target can be checked directly on the camera image. The experiment did not compare alternative teachers. [Demonstration controller](td3_training/routes.py#L18-L26)

**What did TD3 learn without demonstrations?** Online TD3 started from random weights and learned by exploring in Gymnasium for 48,000 interactions per seed. It finished 500 routes with zero recorded contacts. Its largest shortfall was on obstacle bypasses, where it finished **132/200**, compared with **200/200** for offline TD3 with demonstrations. This gives a practical reason to use demonstrations when completing the route matters as much as avoiding contact. The two training recipes also differ in their data, rewards, update schedules and policy architecture, so the 98-finish gap cannot be attributed to the teacher alone. The CARLA videos show offline TD3. [Online training, checkpoints and reproduction](docs/td3-experiment.md#online-td3-from-scratch) · [Online per-route results](results/online_td3/online_td3.csv)

## Reproduce on Windows

Use Python 3.12 from the repository root. The saved weights, stereo sample pairs and evaluation results are included. These commands replay the geometry and rebuild the head-to-head plot without launching CARLA.

```powershell
uv venv --python 3.12
uv pip install --python .venv/Scripts/python.exe torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/Scripts/python.exe -r requirements-control.txt
$py = ".\.venv\Scripts\python.exe"
& $py -m evaluation.verify_camera_inputs
& $py -m evaluation.replay_stereo
& $py -m evaluation.tracking summary
```

To repeat the live run, set `$carlaDir` to the installed CARLA 1.0 Win64 shipping folder. Install its matching client wheel and start a dedicated offscreen server with Town10HD_Opt loaded.

```powershell
$wheel = Get-Item "$carlaDir/PythonAPI/carla/dist/carla-1.0-cp312-cp312-win_amd64.whl"
uv pip install --python .venv/Scripts/python.exe $wheel.FullName
Start-Process "$carlaDir/CarlaUnreal.exe" -ArgumentList '-RenderOffScreen','-nosound','-quality-level=Low','-carla-rpc-port=2540' -WindowStyle Hidden
```

Once the server is ready, run the capture and render the video. The capture restores the server’s settings when it exits. To keep the published recording intact, write a repeat to separate directories.

```powershell
& $py -m carla_integration.drive --port 2540 --output .runtime/repeat --capture .runtime/repeat-frames
& $py -m evaluation.carla_media --run-dir .runtime/repeat --capture-dir .runtime/repeat-frames
```

To reproduce the two bend recordings on the same dedicated server, run the passes sequentially and render them together.

```powershell
foreach ($turn in 'left','right') {
    & $py -m carla_integration.drive --port 2540 --scene $turn --save-stereo --output ".runtime/bend-repeat/$turn" --capture ".runtime/bend-images/$turn"
}
& $py -m evaluation.bend_video --run-dir .runtime/bend-repeat --capture-dir .runtime/bend-images
& $py -m evaluation.bend_stereo_video --run-dir .runtime/bend-repeat --capture-dir .runtime/bend-images
& $py -m evaluation.bend_stereo_video --run-dir .runtime/bend-repeat --capture-dir .runtime/bend-images --dashboard
```

[Train TD3 from the demonstration dataset](docs/td3-experiment.md) · [Reproduce the paired evaluation](docs/td3-committee.md) · [Technical report](docs/technical-report.md)

To render the separate camera videos and white-background plots from the published recordings and telemetry:

```powershell
& $py -m evaluation.separate_media stop
& $py -m evaluation.separate_media bends
```

# shoplift-ai: on-premises theft alerts from existing IP cameras

Watches RTSP camera feeds, tracks people with a pose model, applies theft-pattern
rules, saves an annotated clip of every alert and shows it on a local alert screen.
Every alert is logged so staff can label it, which lets you measure
precision before scaling to more stores.

Video stays inside the store. See "Legal" below.

```
IP cameras ──RTSP──▶ CameraReader ──▶ YOLO pose + ByteTrack ──▶ RuleEngine ──▶ Alert
                         (+ bag detector, staff colour check)                  │
                                     annotated frames ──▶ ClipRecorder ─▶ MP4 ─┤
                                                                               ├─▶ SQLite (events.db)
                                                    alert screen :8080  ◀──────┘
```

## Rules (v1, heuristic)

| Rule | Fires when | Severity |
|---|---|---|
| `bag_concealment` | In a `high_value` zone, a wrist goes from reaching to a shelf into a handbag/backpack the person is carrying within 1.5 s (1 time is enough) | high |
| `concealment` | In a `high_value` zone, a wrist goes from arm-extended (reaching to a shelf) to the hip/pocket or inside the torso within 1.5 s, at least 2 times within 60 s | high |
| `long_dwell` | Someone stays in a `high_value` zone longer than `dwell_seconds` | low |
| `exit_without_till` | On a camera that sees floor, till **and** exit, a person reaches the exit from the floor without passing a till zone | medium |

### Staff filter

Staff wear a **red shirt with a black collar**. For every person and frame, the
torso is checked for uniform red and the area under the neck for black. The result
is averaged over time per person, so one odd frame doesn't flip it, and staff are
labelled `STAFF` in clips.

What staff may and may not do:

| Staff action | Result |
|---|---|
| Putting items on shelves from a trolley, long stays in an aisle, walking out to the warehouse | No alert |
| Shelf, then hand into their own bag | `staff_bag_concealment`, high |
| Shelf, then hand right at the hip pocket, 3 times within 60 s | `staff_concealment`, medium |

Hands at trolley height sit in front of the belly, close to where a customer would
tuck something under a shirt. So for staff only a hand right at the pocket counts,
"under the shirt" is not checked, and 3 repeats are needed instead of 2. A store rule
of **no personal bags on the shop floor** makes the bag alert near-certain: any bag
near a staff member is already out of place.

Tuning (in `staff:` in config.yaml):
- Staff still causing alerts? Lower `min_red_fraction` (e.g. 0.25), or set
  `require_collar: false` if high cameras rarely see the collar.
- A customer in a red top with a dark scarf or jacket collar can be mistaken for
  staff and ignored. Keep `require_collar: true` and check `STAFF` labels in
  clips during the pilot.
- Check under each store's lighting: warm yellow bulbs shift red towards orange.
  If so, raise `red_hue_low` to 15.

### Bag detection

A second model (`yolo11n.pt`) finds handbags, backpacks and suitcases near each
person. It does **not** see store baskets or trolleys (no such class), so a hand
going into a store basket still counts as normal shopping, not a bag alert. This
roughly doubles GPU load per camera. With 8+ cameras per store, use an RTX 3060 or
better, or lower `process_fps` to 6.

**Known false alarms:** shoppers putting items in a basket held at the hip
(`concealment` rule), customers taking their phone or wallet out of their bag
right after touching a shelf (`bag_concealment`), parents handling children. Tune `concealment_min_events`, and treat v1
as a way to collect labelled clips for v2 (see Roadmap). **An alert is a reason
to look, never proof.** Staff should watch the clip before approaching anyone.

## Hardware (per store)

- A GPU box on the same LAN as the NVR: a PC with an RTX 3060 12 GB handles about 8–12
  sub-streams at 8 fps with `yolo11n-pose`. Or an NVIDIA Jetson Orin NX for 4–6 cameras.
- Use camera **sub-streams** (640×360 to 704×576). Full HD wastes GPU and gains little.
- Start with only the cameras covering high-value aisles plus the entrance.

## Running 15 cameras on one PC

Recommended store PC: RTX 5060 Ti **16GB**, Ryzen 5 5600, 16GB RAM, 1TB NVMe
(see the parts list). To fit 15 cameras:

1. **Export to TensorRT on the store PC** (2-3x faster; an engine only runs on the
   GPU model and driver it was built with):
   ```bash
   pip install tensorrt
   python -m shoplift.export_trt            # prints the .engine paths for config.yaml
   ```
2. **Check bags every 2nd frame** (`bags.every_n_frames: 2`). A single shared bag
   detector serves all cameras.
3. **Slow down low-risk cameras**, per camera: `process_fps: 6`, `bag_every_n_frames: 3`.
4. **Measure before go-live:**
   ```bash
   python -m shoplift.bench --config config.yaml --source "rtsp://...sub-stream..."
   ```
   It prints ms per frame and how many cameras fit at your settings with 20% GPU
   headroom, then says OK or TOO MANY for your config. If TOO MANY, try `imgsz: 480`
   (re-export the engines), fewer fps, or the RTX 5070.

Rough guide, to confirm with `bench`: plain PyTorch on a 5060 Ti handles about
6-8 cameras; with TensorRT FP16 and the settings above, 15.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# for NVIDIA GPUs install the CUDA build of torch first: https://pytorch.org/get-started/locally/

cp config.example.yaml config.yaml
export CAM_PASS='...'                 # camera password

# 1. draw zones (on your laptop, it needs a screen)
python -m shoplift.zone_tool --source "rtsp://admin:$CAM_PASS@192.168.1.21:554/Streaming/Channels/102"
#    paste the printed YAML under that camera in config.yaml

# 2. run
python -m shoplift.main --config config.yaml
```

The pose weights (`yolo11n-pose.pt`) download automatically on first run.

Run it as a service: create `/etc/systemd/system/shoplift.service` with
`ExecStart=/opt/shoplift-ai/.venv/bin/python -m shoplift.main --config /opt/shoplift-ai/config.yaml`,
`WorkingDirectory=/opt/shoplift-ai`, `Restart=always`, and an `EnvironmentFile=` for the secrets.

## On-screen alerts

The detection process also serves an alert screen on port 8080 (`dashboard:` in config).

- **Security monitor:** open `http://<store-box-ip>:8080` and tap once to enable sound
  and full screen. Each new medium/high alert flashes the screen red, beeps every 5 s
  until someone reacts, and plays the clip on loop.
- **Buttons / keys:** `Real theft` (R), `False alarm` (F), `Seen` (Space). Labels go
  straight into `events.db`, so `review stats` stays up to date without extra work.
- **Managers' phones:** the same URL works on the store Wi-Fi with a phone layout.
- **Low alerts** (long dwell) appear in the list silently.

### Live view: see what it recognises

Open `http://<store-box-ip>:8080/live` (or **📹 Live** on the alert screen) to watch every
camera as the detector sees it, a few frames behind real time. Tap a camera to make it full screen.

- **Skeleton and box** per tracked person, with a label inside the box: track id
  (`#12`), `STAFF` (or `staff?45%` while the uniform check is undecided), the zones the
  person is in with seconds spent, each hand's state (`reaching`, `hand at body`,
  `hand in bag`) and counted moves against the threshold (`conceal 1/2`, `bag 0/1`).
- **Box colour:** green = nothing going on, orange = a shelf reach is pending or moves are
  counted, red = an alert fired for that person in the last 5 s. A red banner at the
  bottom names the alert.
- **Bags** in light blue, **zones** in their colours, as in the clips.

This is the fastest way to tune rules on site: walk the aisle and watch the labels change.
The same labels are burned into alert clips. Frames are only JPEG-encoded while someone is
watching, and once per frame however many screens are open; turn it off with
`dashboard.live.enabled: false`. It shows live customers, so the token and firewall advice
below applies.

Kiosk mode on a mini-PC or the store box itself (Ubuntu):
```bash
google-chrome --kiosk --autoplay-policy=no-user-gesture-required http://localhost:8080
```
With that flag, sound works without the first tap. Add it to the desktop session's autostart.

**Lock it down:** clips show customers, so set `DASHBOARD_TOKEN` and open
`http://ip:8080/?token=…` once on each allowed device. Also firewall port 8080 to the
store LAN (`ufw allow from 192.168.1.0/24 to any port 8080`).

Clips are converted to H.264 so browsers can play them. `imageio-ffmpeg` (in
requirements.txt) brings its own ffmpeg, also on Windows; a system ffmpeg on PATH is used
first if there is one. Clips saved before ffmpeg was available show "No video with supported
format" in the browser; convert them once with `python -m shoplift.clipper data/clips`.

Screen text lives in the `T` object at the top of the script in
`shoplift/static/dashboard.html`. Translate it there, e.g. into Arabic.

## Measuring it (do this from day 1)

```bash
python -m shoplift.review list                 # unreviewed alerts + clip paths
python -m shoplift.review mark 42 true
python -m shoplift.review mark 43 false "basket at hip"
python -m shoplift.review stats --days 7       # precision per camera and rule
```

Pilot target before scaling: **≥30% precision on `concealment`** and no more than
about 10 alerts per store per day. Below that, staff will start ignoring alerts.

### Pose data for training (saved automatically)

Alongside each clip, the same window (pre + post seconds) of body keypoints is saved to
`data/pose/<name>.pose.json.gz` and its path is stored in the `pose_path` column of
`events.db`. That file has every tracked person's 17 keypoints, box, staff score and the
nearby bags in every analysed frame, plus the camera's zones. Together with the labels
you set with `review mark`, these files are the training set for the v2 model (see
Roadmap), so no video has to be re-processed later. Expect about 50–100 KB per alert.
The format is documented in `shoplift/posedata.py`. Set `pose_dir: ""` to turn it off.

## Tests

```bash
pytest -q        # rules, staff filter, bag rule, dashboard API, capacity maths; no GPU or camera needed
```

## Legal (Egypt PDPL, Law 151/2020 + Exec. Regs 816/2025)

Not legal advice. Have counsel confirm:
- A PDPC licence or permit for operating CCTV / monitoring, **before** go-live.
- Visible signage at entrances saying CCTV with automated analysis is in use.
- A written retention period. Add a cron job that deletes `data/clips` older than N days.
  Pose files in `data/pose` (keypoints only, no images) are kept separately so that job
  does not delete the training data; they need their own retention period too.
- No face recognition or biometric identification (sensitive data).

## Licensing note

Ultralytics YOLO is **AGPL-3.0**. Internal use on your own servers is usually fine,
but check with counsel, or buy an Ultralytics Enterprise licence. Alternatively, swap
in an Apache-2.0 pose model (e.g. RTMPose via MMPose). Only `CameraWorker._process`
touches the model.

## Roadmap

1. **v1 (now):** heuristic rules, collect and label clips in 2 pilot stores.
2. **Till exceptions:** join POS logs (voids, refunds, no-sale drawer opens, discounts)
   with till-camera timestamps. Often a bigger win than shoplifting.
3. **v2 model:** train a pose-sequence classifier (e.g. an ST-GCN or a small
   transformer on 2–3 s keypoint windows) on the saved pose files of your labelled
   alerts (`data/pose`), pre-trained on the public PoseLift and RetailS datasets
   (github.com/TeCSAR-UNCC). Replace the `concealment` heuristic with its score.
4. **Dashboard:** alerts per store and hour, precision, losses avoided.

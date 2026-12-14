# Traffic Counter

CPU-only Python CLI project for counting vehicles and estimating their speed
from fixed-camera traffic video.

## Project layout

```text
data/
  input/                  Input videos
  output/                 Generated results
traffic_counter/          Application package
tests/                    Automated tests
config.yaml               Detection and calibration settings
requirements.txt          Python dependencies
```

The project uses pretrained Ultralytics YOLO with ByteTrack, OpenCV, NumPy,
pandas, and matplotlib. No model training or GPU is required.

The source and test directories are scaffolded; processing functionality will
be added in subsequent steps.

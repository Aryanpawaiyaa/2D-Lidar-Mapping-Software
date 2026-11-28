# Persistent 2D Lidar Mapping System with YDLIDAR TG50

A real-time, cross-platform 2D SLAM system engineered specifically for the **YDLIDAR TG50** (360° Time-of-Flight 2D LiDAR). The system performs pure LiDAR odometry (no IMU, no wheel odometry, no GPS required) and enforces **multi-room persistence**: maps from previously visited rooms are preserved and automatically linked into a unified global map when spatial overlap is discovered.

---

## 1. Verified Hardware Specifications (YDLIDAR TG50)

All hardware specifications below are cited and verified directly from the official **YDLIDAR TG Series Development Manual** and **TG50 Datasheet**:

| Specification | Value | Citation & Notes |
| :--- | :--- | :--- |
| **Measurement Technology** | **Time-of-Flight (ToF)** | TG50 Datasheet §1 / SDK named constant `TYPE_TOF` (`LidarPropLidarType = 0`) |
| **Serial Communication** | **512,000 bps** (8N1) | TG Series Dev Manual §2.1. 8 data bits, 1 stop bit, no parity |
| **Scanning Range** | **0.05 m to 50.0 m** | TG50 Datasheet §1.1 (80% reflectivity target) |
| **Ranging Frequency** | **20,000 Hz (20 kHz)** | TG50 Datasheet §1.1. Configurable to 10 / 18 / 20 kHz |
| **Scan Frequency (Motor)** | **5 Hz to 12 Hz** (factory default: **7 Hz**) | TG50 Datasheet §1.1 / SDK `LidarPropScanFrequency` |
| **Angular Range & Resolution**| **360° continuous**, ~0.12° to 0.22° resolution | ~2,857 sample points per revolution at 7 Hz |
| **Intensity (Reflectivity)** | **Supported** (8-bit, 0–255) | TG Series Dev Manual §2.2 / SDK `LidarPropIntensities = true` |
| **Single Channel Mode** | **`false`** | SDK `LidarPropSingleChannel = false` (360° rotation) |
| **Supply Voltage & Current** | **5.0 V DC (±10%), $\ge 1.0\text{ A}$** | Peak spin-up current up to 1.5 A. **Weak USB ports cause brownouts.** |
| **Connector Interface** | **PH2.0-5P** | Pin 1: Tx, Pin 2: Rx, Pin 3: GND, Pin 4: VCC, Pin 5: M_CTR/M_EN |
| **Packet Protocol Header** | `0x55AA` | Byte stream: `0xAA` then `0x55` |
| **Distance Encoding** | Millimeters ($S_1 \mid (S_2 \ll 8)$) | Direct ToF millimeters, **no division by 4** |

---

## 2. System Architecture

```mermaid
graph TD
    subgraph Drivers["Hardware & Driver Layer"]
        HW["YDLIDAR TG50 Sensor<br/>512000 baud 8N1"] --> Bridge["PH2.0-5P to USB Adapter Board"]
        Bridge --> D1["Tier 1A: Official Python SDK<br/>('import ydlidar')"]
        Bridge --> D2["Tier 1B: Thin C++ SDK Bridge<br/>(CMake + g++, IPC pipe)"]
        Bridge --> D3["Tier 3: Pure-Python Protocol Driver<br/>(pyserial, 0x55AA parser)"]
        Replay["Recorded .npz / .jsonl"] --> D4["FakeLidar Driver"]
        Sim["Synthetic 2D Multi-Room"] --> D5["SimulationLidar Raycaster"]
        D1 --> LS["LidarSource Interface"]
        D2 --> LS
        D3 --> LS
        D4 --> LS
        D5 --> LS
    end

    subgraph SLAM["SLAM Engine"]
        LS --> Prep["Scan Preprocessor<br/>(Range filter, PCA degeneracy)"]
        Prep --> Matcher["Likelihood Field Matcher<br/>(Huber Gauss-Newton + Coarse Search)"]
        Matcher --> Submaps["Submap Manager<br/>(Local bounded grids)"]
        Submaps --> PGO["SE2 Pose Graph Optimizer<br/>(Gauss-Newton on Lie algebra)"]
        PGO --> GlobalGrid["Composite Global Map<br/>(Log-odds Bayesian raycasting)"]
    end

    subgraph PersistenceUI["Persistence & Interfaces"]
        GlobalGrid --> Merger["Multi-Room Session Manager<br/>(FFT Correlative search + 3-scan check)"]
        Merger --> AtomicIO["Atomic Map Manager<br/>(maps/session_state.json + .npz)"]
        AtomicIO --> ROS["ROS map_server Exporter<br/>(map.yaml + map.png)"]
        GlobalGrid --> WebUI["FastAPI + WebSocket Web UI<br/>(HTML5 Canvas on localhost:8080)"]
    end
```

---

## 3. Installation & Quickstart

### 3.1 Prerequisites
- **Operating System**: Linux (Ubuntu 22.04 / 24.04 / 26.04), macOS, or Windows 10/11
- **Python**: Python 3.10+ (tested through Python 3.15)
- **Power**: USB 3.0/3.1 port or powered hub capable of $\ge 1.0\text{ A}$ (5V DC)

### 3.2 Environment Setup & Dependencies
```bash
# 1. Clone repository and enter directory
cd "lidar 2D mapper "

# 2. Create virtual environment
python3 -m venv .venv

# 3. Activate virtual environment
source .venv/bin/activate

# 4. Upgrade pip and install latest dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

> [!TIP]
> **Automatic Virtual Environment Detection**: `cli.py` automatically detects `.venv` in the project root. If executed with system Python (e.g. `python3 cli.py`), it automatically re-executes inside `.venv/bin/python3` and isolates against any colliding system ROS library paths.

> [!NOTE]
> **ROS Environment Isolation**: If you have ROS 2 (Humble, Iron, Jazzy, Rolling, Lyrical) sourced in your environment, clear `PYTHONPATH` before activating `.venv` or running tests to prevent system ROS libraries from clashing with Python packages:
> ```bash
> unset PYTHONPATH
> source .venv/bin/activate
> ```

### 3.3 Core Dependencies
| Package | Version Requirement | Purpose |
| :--- | :--- | :--- |
| **`numpy`** | `>=2.5.5` | High-performance array operations and scan transforms |
| **`scipy`** | `>=1.18.1` | Distance transform (`scipy.ndimage`), optimization & FFT |
| **`fastapi`** | `>=0.165.0` | Asynchronous REST and WebSocket telemetry API |
| **`uvicorn[standard]`**| `>=0.54.0` | High-throughput ASGI server |
| **`pyyaml`** | `>=6.0.4` | Configuration loading and ROS YAML export |
| **`pillow`** | `>=13.0.0` | 8-bit grayscale ROS map image rasterization |
| **`pyserial`** | `>=3.5` | Cross-platform direct serial protocol communication |
| **`pytest`** | `>=9.2.0` | Test automation and regression suites |

### 3.4 Linux Serial Port Permissions & udev Rules
By default on Ubuntu/Debian systems, `/dev/ttyUSB*` ports require membership in the `dialout` group:
```bash
sudo usermod -aG dialout $USER
newgrp dialout
```

*(Optional) Configure persistent udev symlink `/dev/ydlidar`:*
```bash
echo 'KERNEL=="ttyUSB*", ATTRS{idVendor}=="10c4", ATTRS{idProduct}=="ea60", MODE:="0666", SYMLINK+="ydlidar"' | sudo tee /etc/udev/rules.d/99-ydlidar.rules
sudo udevadm control --reload-rules && sudo udevadm trigger
```

---

## 4. Hardware Bring-Up Guide & Checklist

Before launching full SLAM, verify hardware connectivity and power using the diagnostic check:

### 4.1 Physical Connection Checklist
1. **Cable**: Securely connect the 5-pin PH2.0 cable between the TG50 sensor and the USB adapter board.
2. **Power**: Plug the adapter board into a **USB 3.0 / 3.1 port** (blue port) or a powered USB hub (5V, 1.0A–1.5A). A clicking motor or intermittent disconnects indicate insufficient USB current.
3. **Switch**: If your adapter board features a hardware toggle switch, ensure it is set to `ON`.

### 4.2 Diagnostic Check
Run the hardware diagnostic command:
```bash
python cli.py check-lidar --port /dev/ttyUSB0
```

**Expected Diagnostic Output:**
```text
=======================================================
 YDLIDAR TG50 Hardware Bring-Up Diagnostic Check
=======================================================
Target Port: /dev/ttyUSB0
Baud Rate:   512000 (Verified TG50 specification)
Protocol:    8N1, Header 0x55AA, Direct ToF mm

[OK] Serial connection established and motor started.
Collecting 10 sample revolutions...

  [Scan 1/10] Points: 2842 | Frequency:  7.0 Hz
  [Scan 2/10] Points: 2855 | Frequency:  7.1 Hz
  [Scan 3/10] Points: 2839 | Frequency:  7.0 Hz
  ...
---------------- Diagnostic Summary -------------------
Average Scan Frequency: 7.02 Hz (Expected TG50 nominal: 7.0 Hz)
Average Points / Rev:   2848 points (Sampling rate: ~20.0 kHz)
Observed Range Extent:  0.18 m to 8.42 m
Average Intensity:      184.2 / 255
Hardware Status:        READY & OPERATIONAL
=======================================================
```

---

## 5. CLI Usage & Commands

| Command | Description | Example |
| :--- | :--- | :--- |
| `run` *(default)* | Run live SLAM with sensor and Web UI | `python cli.py run --port /dev/ttyUSB0`<br/>*(or shorthand: `python cli.py --port /dev/ttyUSB0`)* |
| `run --load-map` | Resume mapping with saved session & relocalize | `python cli.py run --load-map room_a` |
| `check-lidar` | Validate sensor baud, packet stream, and motor | `python cli.py check-lidar --port /dev/ttyUSB0` |
| `simulate` | Run autonomous multi-room exploration demo | `python cli.py simulate` |
| `record` | Record raw scans to `.npz` or `.jsonl` | `python cli.py record -o logs/session_01.npz` |
| `replay` | Replay recorded scan dataset through SLAM | `python cli.py replay logs/session_01.npz` |
| `export` | Export saved session to ROS PNG + YAML | `python cli.py export room_a` |

### 5.1 Run Live SLAM
Launch full SLAM with real-time web visualization:
```bash
# Explicit subcommand:
python cli.py run --port /dev/ttyUSB0

# Or using option shorthand (defaults to 'run'):
python cli.py --port /dev/ttyUSB0
```
Open **`http://127.0.0.1:8080`** in your browser to view the live occupancy grid, robot pose, raw beams, submaps, and telemetry indicators.

### 5.2 Multi-Room Simulation Demo (No Hardware Needed)
Simulates a robot mapping Room A, travelling through a narrow doorway into Room B, losing track, and automatically merging both rooms upon detecting overlap:
```bash
python cli.py simulate
```
Open **`http://127.0.0.1:8080`** to inspect the real-time simulation.

### 5.3 Record Raw Scans
Record raw sensor scans to disk for deterministic offline replay and tuning:
```bash
python cli.py record -o logs/session_01.npz
```

### 5.4 Replay Recorded Log
Process recorded datasets through the complete SLAM pipeline:
```bash
python cli.py replay logs/session_01.npz
```

### 5.5 Export Map to ROS `map_server`
Export any saved map to standard ROS `map.png` + `map.yaml`:
```bash
python cli.py export room_a
```

---

## 6. Multi-Room Persistence & Merging Workflow

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant System as SLAM System
    participant RoomA as Room A (Submaps)
    participant RoomB as Room B (Unlinked)
    participant Merger as Session Merger

    User->>System: Explore Room A
    System->>RoomA: Generate keyframes & submaps (session_0)
    User->>System: Walk into Room B (tracking lost)
    System->>RoomB: Freeze Room A; initialize independent submap (session_1)
    User->>System: Walk through doorway connecting A & B
    System->>Merger: FFT Correlative match candidate found
    Merger->>System: Verify 3 consecutive scans (tolerance: ±0.15m, ±5°)
    System->>RoomB: Pose graph optimize: snap Room B into Room A frame
    System->>System: Unified composite global grid saved
```

1. **Mapping Room A**: The sensor is moved through Room A. The system constructs submaps and periodically autosaves the session.
2. **Carry to Room B**: If tracking is lost during transit (e.g., carrying through a blank hallway), Room A's map is safely frozen. An unlinked session (`session_1`) is initialized to map Room B independently.
3. **Automatic Merging**: When returning near the doorway:
   - An FFT-accelerated correlative search identifies potential overlap.
   - The system requires **3 consecutive agreeing scans** (within $\pm 0.15\text{ m}$ and $\pm 5^\circ$) before approving loop closure.
   - The SE(2) pose graph optimizer snaps Room B into Room A's frame and merges the occupancy grids.
4. **Restart & Relocalization**: On system restart with `--load-map <session_name>`, the system takes initial scans, executes coarse global relocalization, finds the sensor pose, and seamlessly resumes mapping.

---

## 7. Tuning & Configuration (`config.yaml`)

Key parameters in `config.yaml`:

- **Cell Resolution (`occupancy_grid.resolution_m: 0.05`)**: 5 cm per cell default. Set to `0.10` for large spaces or memory conservation.
- **Corridor Degeneracy (`slam.min_hessian_eigenvalue: 15.0`)**: In long featureless hallways, the Hessian minimum eigenvalue falls below this threshold. The system flags `DEGENERATE_WARNING` and restricts updates along the unconstrained axis to prevent runaway drift.
- **Dynamic Obstacle Rejection (`slam.huber_delta_m: 0.10`)**: Huber loss downweights transient obstacles (moving pedestrians). Bayesian log-odds clamping (`[-4.0, +4.0]`) ensures trails clear quickly as free beams pass through.
- **Specular & Glass Filtering (`lidar.clip_range_max_m: 25.0`)**: Discards noisy returns and multipath reflections beyond reliable indoor range.

---

## 8. Project Structure

```text
.
├── cli.py                    # Unified CLI entry point (run, simulate, record, replay, export)
├── config.yaml               # System parameters (lidar, slam, occupancy_grid, persistence, ui)
├── requirements.txt          # Python dependencies
├── driver/                   # Sensor drivers & hardware abstraction
│   ├── interface.py          # LidarSource and Scan dataclass
│   ├── tg50_serial.py        # Direct pure-Python YDLIDAR TG50 0x55AA protocol driver
│   ├── ydlidar_driver.py     # Official ydlidar SDK driver wrapper
│   ├── fake_lidar.py         # Deterministic scan replay (.npz / .jsonl)
│   ├── simulator.py          # Synthetic multi-room 2D raycasting simulator
│   └── factory.py            # Automatic driver mode selection
├── slam/                     # SLAM engine
│   ├── preprocessor.py       # Range filtering, downsampling, degeneracy detection
│   ├── scan_matcher.py       # Coarse search + Huber Gauss-Newton on distance fields
│   ├── submap.py             # Local bounded grid submaps
│   ├── pose_graph.py         # SE(2) Pose graph optimizer on Lie algebra
│   ├── occupancy_grid.py     # Log-odds Bayesian occupancy grid & Euclidean distance transform
│   └── system.py             # LidarSlamSystem coordinator
├── relocalization/           # Relocalization & multi-room fusion
│   ├── correlative_matcher.py# FFT-accelerated coarse correlative matcher
│   └── session_merger.py     # Multi-room session manager & temporal consistency verification
├── persistence/              # Map storage & serialization
│   ├── atomic_io.py          # Crash-safe atomic file writer
│   ├── map_manager.py        # Session state saving, loading, and autosave
│   └── ros_exporter.py       # ROS map_server exporter (map.yaml + map.png)
├── recorder/                 # Scan recording
│   └── scan_recorder.py      # Scan capture to .npz and .jsonl formats
├── ui/                       # Web visualization & dashboard
│   ├── web_app.py            # FastAPI ASGI server & WebSocket broadcaster
│   └── static/               # HTML5 Canvas real-time frontend
└── tests/                    # Automated test suite
    ├── test_scan_conversion.py
    ├── test_occupancy_grid.py
    ├── test_scan_matcher.py
    ├── test_persistence.py
    └── test_multi_room_sim.py
```

---

## 9. Automated Test Suite

Run the automated test suite:
```bash
# Standard execution:
pytest -v

# If ROS 2 is present in the host environment:
PYTHONPATH="" pytest -v
```

All 13 automated tests verify:
- **Scan Conversion & REP-103**: Angular ordering, zero-angle front convention, and coordinate transformations.
- **Occupancy Grid**: Log-odds raycasting, cell clamping, probability maps, and Euclidean Distance Fields.
- **Scan Matching**: Huber Gauss-Newton convergence and accuracy against known ground-truth SE(2) offsets.
- **Persistence & Recovery**: Crash-safe atomic writes and complete session save/load roundtrips.
- **Multi-Room Integration**: Simulated Room A mapping $\rightarrow$ Save $\rightarrow$ Restart $\rightarrow$ Relocalization $\rightarrow$ Room B mapping $\rightarrow$ Doorway loop closure (mean wall error $< 3\text{ cm}$ against ground truth).

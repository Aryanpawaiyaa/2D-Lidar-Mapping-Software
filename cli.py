#!/usr/bin/env python3
"""CLI entry point for Persistent 2D Lidar Mapping System with YDLIDAR TG50."""

import glob
import os
import sys

# Auto-re-execute inside this project's .venv if run with system python or another venv
_proj_dir = os.path.dirname(os.path.abspath(__file__))
_venv_dir = os.path.join(_proj_dir, ".venv")
_venv_py = os.path.join(_venv_dir, "bin", "python3")

_is_this_venv = (
    os.path.exists(_venv_dir)
    and (
        os.path.abspath(sys.prefix) == os.path.abspath(_venv_dir)
        or os.path.abspath(sys.executable) == os.path.abspath(_venv_py)
    )
)

if __name__ == "__main__" and not _is_this_venv and os.path.exists(_venv_py):
    env = dict(os.environ)
    env["VIRTUAL_ENV"] = _venv_dir
    env["PATH"] = os.path.join(_venv_dir, "bin") + os.pathsep + env.get("PATH", "")
    # Remove incompatible ROS pythonpath versions that might collide with Python 3.15
    if "PYTHONPATH" in env:
        paths = [p for p in env["PYTHONPATH"].split(os.pathsep) if "python3.14" not in p and "opt/ros" not in p]
        env["PYTHONPATH"] = os.pathsep.join(paths)
    os.execve(_venv_py, [_venv_py] + sys.argv, env)

# Failsafe: Ensure .venv site-packages is in sys.path regardless of how python was invoked
for pat in [
    os.path.join(_venv_dir, "lib", "python*", "site-packages"),
    os.path.join(_venv_dir, "lib64", "python*", "site-packages"),
]:
    for sp in glob.glob(pat):
        if sp not in sys.path:
            sys.path.insert(0, sp)

# Purge any conflicting ROS/Python3.14 packages from sys.path
sys.path = [p for p in sys.path if "opt/ros" not in p and "python3.14" not in p]

import argparse
import asyncio
import inspect
import logging
import math
import signal
import threading
import time
from typing import Any, Dict
import numpy as np
import uvicorn
import yaml

from driver.factory import create_lidar_source
from driver.fake_lidar import FakeLidar
from driver.interface import LidarSource, Scan
from driver.simulator import SimulationLidar, SimulatedEnvironment
from driver.tg50_serial import TG50SerialDriver
from persistence.ros_exporter import RosMapExporter
from slam.system import LidarSlamSystem
from ui.web_app import create_web_app

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("cli")


def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found at: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def cmd_check_lidar(args):
    """Hardware diagnostic tool: tests connection, measures scan rate and point count."""
    port = args.port or "/dev/ttyUSB0"
    baud = args.baud or 512000
    detected_ports = TG50SerialDriver.find_serial_ports()

    print("\n=======================================================")
    print(" YDLIDAR TG50 Hardware Bring-Up Diagnostic Check")
    print("=======================================================")
    print(f"Target Port: {port}")
    print(f"Baud Rate:   {baud} (Verified TG50 specification)")
    print(f"Protocol:    8N1, Header 0x55AA, Direct ToF mm")
    print(f"Detected USB serial ports: {detected_ports if detected_ports else 'None'}\n")

    if not os.path.exists(port) and not detected_ports:
        print("[STATUS] No physical LiDAR sensor is currently connected.")
        print("Hardware is NOT required to develop, test, or view the system:")
        print("  • Run simulation demo:   python cli.py simulate")
        print("  • Run live Web SLAM:     python cli.py run --sim")
        print("  • Connect hardware:      Plug in YDLIDAR TG50 USB cable and re-run this command.")
        print("=======================================================\n")
        return

    driver = TG50SerialDriver(port=port, baudrate=baud, auto_detect=True)
    try:
        driver.start()
        if not driver.is_connected():
            print(f"[STATUS] Could not open port {port}.")
            print("Troubleshooting steps:")
            print("  1. Check cable connection to PH2.0-5P adapter board.")
            print("  2. Ensure USB adapter is plugged into high-current USB 3.0 port (5V 1.0A+).")
            print("  3. Set Linux permissions: sudo usermod -aG dialout $USER && newgrp dialout")
            print(f"  4. Detected serial ports: {TG50SerialDriver.find_serial_ports()}")
            return

        print("[OK] Serial connection established and motor started.")
        print("Collecting 10 sample revolutions...\n")

        scan_times = []
        point_counts = []
        ranges_all = []
        intensities_all = []

        last_time = time.time()
        collected = 0

        while collected < 10:
            scan = driver.get_scan(timeout=2.0)
            if scan is None:
                print(".", end="", flush=True)
                continue

            now = time.time()
            dt = now - last_time
            last_time = now
            collected += 1

            scan_times.append(dt)
            point_counts.append(len(scan.ranges_m))
            valid = scan.ranges_m > 0.05
            if np.any(valid):
                ranges_all.extend(scan.ranges_m[valid].tolist())
            if scan.intensities is not None:
                intensities_all.extend(scan.intensities.tolist())

            freq = 1.0 / dt if dt > 0 else 0.0
            print(f"  [Scan {collected}/10] Points: {len(scan.ranges_m):4d} | Frequency: {freq:4.1f} Hz")

        avg_freq = 1.0 / np.mean(scan_times)
        avg_pts = np.mean(point_counts)
        min_r = np.min(ranges_all) if ranges_all else 0.0
        max_r = np.max(ranges_all) if ranges_all else 0.0
        avg_int = np.mean(intensities_all) if intensities_all else 0.0

        print("\n---------------- Diagnostic Summary -------------------")
        print(f"Average Scan Frequency: {avg_freq:.2f} Hz (Expected TG50 nominal: 7.0 Hz)")
        print(f"Average Points / Rev:   {avg_pts:.0f} points (Sampling rate: ~{avg_pts * avg_freq / 1000:.1f} kHz)")
        print(f"Observed Range Extent:  {min_r:.2f} m to {max_r:.2f} m")
        print(f"Average Intensity:      {avg_int:.1f} / 255")
        print("Hardware Status:        READY & OPERATIONAL")
        print("=======================================================\n")

    finally:
        driver.stop()


def cmd_record(args):
    """Record raw scans to disk."""
    config = load_config(args.config)
    from recorder.scan_recorder import ScanRecorder

    output_path = args.output or f"recorded_scans_{int(time.time())}.npz"
    fmt = "jsonl" if output_path.endswith(".jsonl") else "npz"

    source = create_lidar_source(config)
    recorder = ScanRecorder(output_path, format=fmt)
    recorder.start()
    source.start()

    print(f"Recording raw scans from {source.describe()} to {output_path} (Ctrl+C to stop)...")
    count = 0
    try:
        while True:
            scan = source.get_scan(timeout=1.0)
            if scan is not None:
                recorder.record_scan(scan)
                count += 1
                if count % 10 == 0:
                    print(f"Recorded {count} scans...", end="\r", flush=True)
    except KeyboardInterrupt:
        print(f"\nStopped recording. Total scans saved: {count}")
    finally:
        source.stop()
        recorder.close()


def run_slam_loop(slam_system: LidarSlamSystem, source: LidarSource, app: Any, config: Dict[str, Any]):
    """Background SLAM processing loop."""
    source.start()
    ui_cfg = config.get("ui", {})
    fps = float(ui_cfg.get("stream_fps", 15))
    dt_target = 1.0 / fps

    def signal_handler(sig, frame):
        logger.info("Shutdown signal received. Saving session...")
        try:
            slam_system.save_map("autosave_shutdown")
        except Exception:
            pass
        source.stop()
        sys.exit(0)

    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)

    total_distance_m = 0.0
    last_pose_pos = slam_system.current_pose[:2].copy()

    while True:
        t0 = time.time()
        scan = source.get_scan(timeout=1.0)
        if scan is None:
            time.sleep(0.01)
            continue

        result = slam_system.process_scan(scan)

        # Track cumulative distance traveled
        curr_pos = slam_system.current_pose[:2]
        step_dist = float(np.hypot(curr_pos[0] - last_pose_pos[0], curr_pos[1] - last_pose_pos[1]))
        if step_dist > 0.01:
            total_distance_m += step_dist
            last_pose_pos = curr_pos.copy()

        # Periodic autosave
        if slam_system.map_manager.should_autosave():
            slam_system.save_map("autosave_periodic")

        # Prepare rich UI submap payload with fast PNG rendering of free-space & obstacles
        submaps_summary = []
        total_free_cells = 0

        for s in list(slam_system.submaps):
            kf_len = len(s.keyframe_ids)
            cached_kf = getattr(s, "_cached_kf_count", -1)
            cached_png = getattr(s, "_cached_png_b64", None)

            # Re-render PNG only if active submap or new keyframes added
            if cached_png is None or cached_kf != kf_len or s == slam_system.active_submap:
                try:
                    cached_png = s.grid.to_rgba_png_base64(is_unlinked=(s.session_id != "session_0"))
                    s._cached_png_b64 = cached_png
                    s._cached_kf_count = kf_len
                except Exception:
                    cached_png = None

            # Sample occupied cells for vector hit overlays
            prob = s.grid.get_probability_map()
            occ_mask = (s.grid.grid > 0.1) & (prob >= s.grid.occupied_thresh)
            if np.any(occ_mask):
                rows, cols = np.where(occ_mask)
                step = max(1, len(rows) // 1500)
                cells_w = [list(s.grid.grid_to_world(c, r)) for c, r in zip(cols[::step], rows[::step])]
            else:
                cells_w = []

            # Count free cells for area calculation
            free_mask = (s.grid.grid < -0.1) & (prob <= s.grid.free_thresh)
            total_free_cells += int(np.sum(free_mask))

            submaps_summary.append({
                "id": s.submap_id,
                "is_active": (s == slam_system.active_submap),
                "is_unlinked": (s.session_id != "session_0"),
                "origin_x": float(s.grid.origin_x),
                "origin_y": float(s.grid.origin_y),
                "width_m": float(s.grid.width_m),
                "height_m": float(s.grid.height_m),
                "resolution": float(s.grid.resolution),
                "cells": cells_w,
                "png": cached_png,
            })

        area_m2 = total_free_cells * (slam_system.resolution ** 2)

        pose_val = result.get("pose", slam_system.current_pose)
        pose_list = pose_val.tolist() if hasattr(pose_val, "tolist") else list(pose_val)
        pts_w = result.get("pts_world", np.zeros((0, 2), dtype=np.float32))
        pts_w_list = pts_w.tolist() if hasattr(pts_w, "tolist") else []

        payload = {
            "type": "telemetry",
            "pose": pose_list,
            "status": str(result.get("status", "TRACKING")),
            "confidence": float(result.get("confidence", 1.0)),
            "is_degenerate": bool(result.get("is_degenerate", False)),
            "mean_residual": float(result.get("mean_residual", 0.02)),
            "num_submaps": int(result.get("num_submaps", len(slam_system.submaps))),
            "num_keyframes": int(result.get("num_keyframes", slam_system.keyframe_count)),
            "mapped_area_m2": round(area_m2, 1),
            "distance_traveled_m": round(total_distance_m, 2),
            "pts_world": pts_w_list,
            "submaps": submaps_summary,
        }

        # Broadcast thread-safely to web UI
        if hasattr(app.state, "broadcast_telemetry"):
            try:
                b_func = app.state.broadcast_telemetry
                if inspect.iscoroutinefunction(b_func):
                    # Fallback if async
                    asyncio.run(b_func(payload))
                else:
                    b_func(payload)
            except Exception:
                pass

        elapsed = time.time() - t0
        sleep_dur = dt_target - elapsed
        if sleep_dur > 0:
            time.sleep(sleep_dur)


def cmd_run(args):
    """Run full live SLAM with Lidar and Web UI."""
    config = load_config(args.config)
    if getattr(args, "sim", False):
        config["lidar"]["driver_mode"] = "sim"
    elif args.port:
        config["lidar"]["port"] = args.port
    if args.baud:
        config["lidar"]["baudrate"] = int(args.baud)

    slam_system = LidarSlamSystem(config)
    if args.load_map:
        slam_system.load_map(args.load_map)

    source = create_lidar_source(config)
    app = create_web_app(slam_system, source=source)

    # Start background SLAM thread
    slam_thread = threading.Thread(
        target=run_slam_loop,
        args=(slam_system, source, app, config),
        daemon=True,
    )
    slam_thread.start()

    host = config.get("ui", {}).get("web_host", "127.0.0.1")
    port = int(config.get("ui", {}).get("web_port", 8080))
    print(f"\n=======================================================")
    print(f" Persistent 2D Lidar SLAM System Running")
    print(f" Web UI: http://{host}:{port}")
    print(f" Lidar:  {source.describe()}")
    print("=======================================================\n")

    uvicorn.run(app, host=host, port=port, log_level="warning")


def cmd_simulate(args):
    """Run multi-room simulation demo with Web UI."""
    config = load_config(args.config)
    config["lidar"]["driver_mode"] = "sim"
    slam_system = LidarSlamSystem(config)

    sim = SimulationLidar(num_beams=720, scan_rate_hz=10.0, noise_std_m=0.015)
    app = create_web_app(slam_system, source=sim)

    # Robot movement trajectory simulating exploring Room A then passing into Room B
    def mover_thread():
        time.sleep(1.0)
        # Waypoints: Room A -> Doorway -> Room B
        path = [
            (2.5, 2.5, 0.0), (3.0, 2.5, 0.0), (3.5, 2.8, 0.1), (4.0, 2.5, 0.0),
            (5.0, 2.5, 0.0), (6.0, 2.6, 0.0), (7.0, 2.6, 0.0), (8.5, 3.0, 0.0),
            (10.0, 3.5, 0.1), (11.5, 4.0, 0.0), (12.0, 2.5, -0.2), (10.0, 2.5, 0.0),
            (7.5, 2.6, 0.0), (6.0, 2.6, 0.0), (4.0, 2.5, 0.0), (2.5, 2.5, 0.0)
        ]
        while True:
            for i in range(len(path) - 1):
                p0, p1 = path[i], path[i + 1]
                steps = 15
                for s in range(steps):
                    alpha = s / float(steps)
                    cx = p0[0] + (p1[0] - p0[0]) * alpha
                    cy = p0[1] + (p1[1] - p0[1]) * alpha
                    cth = p0[2] + (p1[2] - p0[2]) * alpha
                    sim.set_pose(cx, cy, cth)
                    time.sleep(0.1)

    t_move = threading.Thread(target=mover_thread, daemon=True)
    t_move.start()

    t_slam = threading.Thread(
        target=run_slam_loop,
        args=(slam_system, sim, app, config),
        daemon=True,
    )
    t_slam.start()

    host = config.get("ui", {}).get("web_host", "127.0.0.1")
    port = int(config.get("ui", {}).get("web_port", 8080))
    print(f"\n=======================================================")
    print(f" Multi-Room Simulation Demo Running")
    print(f" Web UI: http://{host}:{port}")
    print("=======================================================\n")
    uvicorn.run(app, host=host, port=port, log_level="warning")


def cmd_replay(args):
    """Replay recorded scan log."""
    config = load_config(args.config)
    slam_system = LidarSlamSystem(config)
    fake = FakeLidar(log_path=args.file, realtime=True)
    app = create_web_app(slam_system)

    t_slam = threading.Thread(
        target=run_slam_loop,
        args=(slam_system, fake, app, config),
        daemon=True,
    )
    t_slam.start()

    host = config.get("ui", {}).get("web_host", "127.0.0.1")
    port = int(config.get("ui", {}).get("web_port", 8080))
    print(f"\n=======================================================")
    print(f" Replay Log Running: {args.file}")
    print(f" Web UI: http://{host}:{port}")
    print("=======================================================\n")
    uvicorn.run(app, host=host, port=port, log_level="warning")


def cmd_export(args):
    """Export saved session to ROS PNG + YAML."""
    config = load_config(args.config)
    slam_system = LidarSlamSystem(config)
    slam_system.load_map(args.name)
    out_dir = args.output_dir or os.path.join(config.get("persistence", {}).get("maps_dir", "maps"), args.name)
    y_path, p_path = RosMapExporter.export(slam_system.global_grid, out_dir, args.name)
    print(f"Exported ROS map successfully:\n  YAML: {y_path}\n  PNG:  {p_path}")


def main():
    known_commands = {"check-lidar", "run", "record", "replay", "simulate", "export", "-h", "--help"}
    # If options like --port or --load-map are passed directly without an explicit subcommand, default to 'run'
    if len(sys.argv) > 1 and sys.argv[1] not in known_commands and not sys.argv[1].startswith("-h"):
        sys.argv.insert(1, "run")

    parser = argparse.ArgumentParser(description="Persistent 2D Lidar Mapping System with YDLIDAR TG50")
    parser.add_argument("--config", default="config.yaml", help="Path to configuration file")
    subparsers = parser.add_subparsers(dest="command")

    # check-lidar
    p_check = subparsers.add_parser("check-lidar", help="Hardware diagnostic check")
    p_check.add_argument("--port", help="Serial port (/dev/ttyUSB0, COM3)")
    p_check.add_argument("--baud", type=int, default=512000, help="Baud rate (default: 512000)")

    # run
    p_run = subparsers.add_parser("run", help="Run live SLAM system")
    p_run.add_argument("--port", help="Serial port")
    p_run.add_argument("--baud", type=int, help="Baud rate")
    p_run.add_argument("--load-map", help="Load previously saved map for relocalization")
    p_run.add_argument("--sim", action="store_true", help="Run in simulation mode without physical hardware")

    # record
    p_rec = subparsers.add_parser("record", help="Record raw scans to disk")
    p_rec.add_argument("--output", "-o", help="Output path (.npz or .jsonl)")

    # replay
    p_rep = subparsers.add_parser("replay", help="Replay recorded scan log")
    p_rep.add_argument("file", help="Path to .npz or .jsonl file")

    # simulate
    subparsers.add_parser("simulate", help="Run multi-room simulation demo")

    # export
    p_exp = subparsers.add_parser("export", help="Export saved map to ROS map_server format")
    p_exp.add_argument("name", help="Name of saved map session")
    p_exp.add_argument("--output-dir", help="Destination folder")

    args = parser.parse_args()

    if args.command == "check-lidar":
        cmd_check_lidar(args)
    elif args.command == "record":
        cmd_record(args)
    elif args.command == "run":
        cmd_run(args)
    elif args.command == "simulate":
        cmd_simulate(args)
    elif args.command == "replay":
        cmd_replay(args)
    elif args.command == "export":
        cmd_export(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

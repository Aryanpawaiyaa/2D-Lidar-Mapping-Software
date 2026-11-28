"""Real-time Web UI for 2D Lidar SLAM visualization using FastAPI, WebSockets, and HTML5 Canvas."""

import asyncio
from contextlib import asynccontextmanager
import json
import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles

from slam.system import LidarSlamSystem

logger = logging.getLogger(__name__)

STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")


def create_web_app(slam_system: LidarSlamSystem, source: Optional[Any] = None) -> FastAPI:
    """Create and configure FastAPI application for SLAM streaming with thread-safe WebSocket broadcast."""
    connected_clients: List[WebSocket] = []

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.main_loop = asyncio.get_running_loop()
        logger.info("FastAPI SLAM visualizer initialized.")
        yield

    app = FastAPI(title="Persistent 2D Lidar SLAM - YDLIDAR TG50", lifespan=lifespan)
    os.makedirs(STATIC_DIR, exist_ok=True)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", response_class=HTMLResponse)
    async def get_index():
        index_file = os.path.join(STATIC_DIR, "index.html")
        return FileResponse(index_file)

    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket):
        await websocket.accept()
        connected_clients.append(websocket)
        logger.info("Web UI client connected.")

        # Send initial configuration to client on connect
        try:
            await websocket.send_json({
                "event": "config",
                "inverted": getattr(source, "inverted", True),
                "angle_offset_deg": getattr(source, "angle_offset_deg", 0.0),
            })
        except Exception:
            pass

        try:
            while True:
                msg_text = await websocket.receive_text()
                cmd = json.loads(msg_text)
                action = cmd.get("action")

                if action == "save":
                    map_name = cmd.get("name", "manual_save")
                    saved_path = slam_system.save_map(map_name)
                    await websocket.send_json({"event": "saved", "path": saved_path, "name": map_name})

                elif action == "load":
                    map_name = cmd.get("name", "current_session")
                    try:
                        slam_system.load_map(map_name)
                        await websocket.send_json({"event": "loaded", "name": map_name})
                    except Exception as e:
                        await websocket.send_json({"event": "error", "message": str(e)})

                elif action == "export":
                    map_name = cmd.get("name", "current_session")
                    saved_path = slam_system.save_map(map_name)
                    await websocket.send_json({"event": "exported", "name": map_name, "path": saved_path})

                elif action == "set_lidar_config":
                    if source is not None:
                        if "inverted" in cmd and hasattr(source, "inverted"):
                            source.inverted = bool(cmd["inverted"])
                        if "angle_offset_deg" in cmd and hasattr(source, "angle_offset_deg"):
                            source.angle_offset_deg = float(cmd["angle_offset_deg"])
                    await websocket.send_json({
                        "event": "config_updated",
                        "inverted": getattr(source, "inverted", True),
                        "angle_offset_deg": getattr(source, "angle_offset_deg", 0.0),
                    })

                elif action == "reset_slam":
                    from slam.pose_graph import PoseGraph
                    slam_system.submaps.clear()
                    slam_system.keyframe_count = 0
                    slam_system.node_count = 0
                    slam_system.keyframes_data.clear()
                    slam_system.current_pose = np.zeros(3, dtype=np.float64)
                    slam_system.last_keyframe_pose = np.zeros(3, dtype=np.float64)
                    slam_system.velocity = np.zeros(3, dtype=np.float64)
                    slam_system.current_session_id = "session_0"
                    slam_system.pose_graph = PoseGraph()
                    slam_system._init_first_submap()
                    await websocket.send_json({"event": "reset_complete"})

        except WebSocketDisconnect:
            if websocket in connected_clients:
                connected_clients.remove(websocket)
            logger.info("Web UI client disconnected.")
        except Exception:
            if websocket in connected_clients:
                connected_clients.remove(websocket)

    async def _async_broadcast_payload(payload: Dict[str, Any]):
        for client in list(connected_clients):
            try:
                await client.send_json(payload)
            except Exception:
                if client in connected_clients:
                    connected_clients.remove(client)

    def broadcast_telemetry(payload: Dict[str, Any]):
        """Thread-safe telemetry broadcast for calls from background threads or main thread."""
        main_loop = getattr(app.state, "main_loop", None)
        if main_loop is not None and main_loop.is_running():
            try:
                # Check if current thread is the main loop thread
                current_loop = None
                try:
                    current_loop = asyncio.get_running_loop()
                except RuntimeError:
                    pass

                if current_loop is main_loop:
                    asyncio.create_task(_async_broadcast_payload(payload))
                else:
                    asyncio.run_coroutine_threadsafe(_async_broadcast_payload(payload), main_loop)
            except Exception as e:
                logger.debug(f"Broadcast dispatch error: {e}")

    app.state.broadcast_telemetry = broadcast_telemetry
    return app

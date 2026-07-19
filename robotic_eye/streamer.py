"""
Asynchronous Web MJPEG Streaming Server.
Streams robotic eye feed directly to any web browser or client interface.
"""

import time
import cv2
import threading
import logging
import numpy as np
from typing import Optional

logger = logging.getLogger(__name__)


class MJPEGStreamer:
    """
    Lightweight web streamer using FastAPI/Starlette or Python http.server fallback.
    """

    def __init__(self, host: str = "0.0.0.0", port: int = 8080):
        self.host = host
        self.port = port
        self.latest_jpeg: Optional[bytes] = None
        self.lock = threading.Lock()
        self.running = False
        self.server_thread: Optional[threading.Thread] = None

    def update_frame(self, frame: np.ndarray, quality: int = 80):
        """Encodes and updates the latest JPEG frame buffer."""
        if frame is None:
            return

        ret, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if ret:
            with self.lock:
                self.latest_jpeg = buffer.tobytes()

    def _generate_mjpeg_stream(self):
        """Generator delivering multipart JPEG frames."""
        while self.running:
            with self.lock:
                jpeg_bytes = self.latest_jpeg

            if jpeg_bytes is not None:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + jpeg_bytes + b"\r\n"
                )
            time.sleep(0.03)  # Limit stream loop (~30 FPS network stream)

    def start(self):
        """Starts asynchronous web server thread."""
        self.running = True
        self.server_thread = threading.Thread(target=self._run_server, daemon=True)
        self.server_thread.start()
        logger.info(f"MJPEG Web Streamer active at http://{self.host}:{self.port}/")

    def _run_server(self):
        """Initializes FastAPI server instance."""
        try:
            import uvicorn
            from fastapi import FastAPI
            from fastapi.responses import StreamingResponse, HTMLResponse

            app = FastAPI(title="Robotic Eye Stream")

            @app.get("/")
            def index():
                html_content = f"""
                <!DOCTYPE html>
                <html>
                <head>
                    <title>Robotic Eye Live Vision Feed</title>
                    <style>
                        body {{
                            background-color: #0b0e14;
                            color: #00ff7f;
                            font-family: 'Courier New', monospace;
                            text-align: center;
                            margin: 0;
                            padding: 20px;
                        }}
                        h1 {{ margin-bottom: 5px; }}
                        .feed-container {{
                            margin-top: 15px;
                            display: inline-block;
                            border: 2px solid #00ff7f;
                            box-shadow: 0 0 15px rgba(0, 255, 127, 0.3);
                        }}
                        img {{ display: block; max-width: 100%; height: auto; }}
                    </style>
                </head>
                <body>
                    <h1>ROBOTIC EYE LIVE VISION FEED</h1>
                    <p>Low Latency Object Detection & Spatial Tracking</p>
                    <div class="feed-container">
                        <img src="/video_feed" alt="Robotic Eye Feed" />
                    </div>
                </body>
                </html>
                """
                return HTMLResponse(content=html_content)

            @app.get("/video_feed")
            def video_feed():
                return StreamingResponse(
                    self._generate_mjpeg_stream(),
                    media_type="multipart/x-mixed-replace; boundary=frame"
                )

            uvicorn.run(app, host=self.host, port=self.port, log_level="warning")

        except ImportError:
            logger.warning("FastAPI/Uvicorn not installed. Web stream feature disabled.")

    def stop(self):
        self.running = False

document.addEventListener("DOMContentLoaded", () => {
    const videoImg = document.getElementById("live-video");
    const connectionStatus = document.getElementById("connection-status");
    const connectionDot = document.getElementById("connection-dot");

    // Metrics
    const valIn = document.getElementById("val-in");
    const valOut = document.getElementById("val-out");
    const valActive = document.getElementById("val-active");

    const perfInputFps = document.getElementById("perf-input-fps");
    const perfProcFps = document.getElementById("perf-proc-fps");
    const perfLatency = document.getElementById("perf-latency");

    let ws;
    let framesReceived = 0;
    let lastFpsTime = Date.now();
    let lastFrameTimestamp = 0;

    function connect() {
        const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
        const host = window.location.host;
        // Connect to the WebSocket endpoint
        ws = new WebSocket(`${protocol}//${host}/ws/video`);

        ws.onopen = () => {
            connectionStatus.textContent = "Connected";
            connectionDot.classList.add("connected");
            console.log("WebSocket connected.");
        };

        ws.onmessage = (event) => {
            const data = JSON.parse(event.data);

            // 1. Update Video Frame
            if (data.image) {
                videoImg.src = `data:image/jpeg;base64,${data.image}`;
                framesReceived++;
            }

            // 2. Update Analytics
            if (data.metrics) {
                valIn.textContent = data.metrics.in_count;
                valOut.textContent = data.metrics.out_count;
                valActive.textContent = data.metrics.active_objects;
            }

            // 3. Update Performance Metrics
            if (data.fps) {
                perfInputFps.textContent = data.fps.toFixed(1);
            }

            // Calculate pseudo E2E latency (time since last frame received)
            const now = Date.now();
            if (lastFrameTimestamp > 0) {
                const diff = now - lastFrameTimestamp;
                // This is a naive latency calculation just for visualization
                perfLatency.textContent = diff.toString();
            }
            lastFrameTimestamp = now;
        };

        ws.onclose = () => {
            connectionStatus.textContent = "Disconnected - Reconnecting...";
            connectionDot.classList.remove("connected");
            videoImg.src = ""; // clear video
            console.log("WebSocket disconnected. Retrying in 2 seconds...");
            setTimeout(connect, 2000);
        };

        ws.onerror = (error) => {
            console.error("WebSocket Error:", error);
            ws.close();
        };
    }

    // Calculate Processing FPS locally
    setInterval(() => {
        const now = Date.now();
        const diff = (now - lastFpsTime) / 1000;
        const fps = framesReceived / diff;

        perfProcFps.textContent = isNaN(fps) ? "--" : fps.toFixed(1);

        framesReceived = 0;
        lastFpsTime = now;
    }, 1000);

    // Initial connection
    connect();

    // Setup CSV Download Button
    document.getElementById("download-csv-btn").addEventListener("click", () => {
        const protocol = window.location.protocol === 'https:' ? 'https:' : 'http:';
        const host = window.location.host;

        // If we are connecting via ngrok, the API is on that exact same ngrok host
        // We extract the host from the websocket URL
        try {
            const wsUrl = new URL(ws.url);
            const apiHost = wsUrl.host;
            const apiProtocol = wsUrl.protocol === 'wss:' ? 'https:' : 'http:';
            window.location.href = `${apiProtocol}//${apiHost}/api/analytics/csv`;
        } catch (e) {
            // Fallback to current host if WS URL parsing fails
            window.location.href = `${protocol}//${host}/api/analytics/csv`;
        }
    });
});

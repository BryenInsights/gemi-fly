/**
 * Tello Gemini Inspector Dashboard
 * WebSocket client for real-time drone control and monitoring
 */

class TelloDashboard {
    constructor() {
        this.ws = null;
        this.canvas = document.getElementById('videoCanvas');
        this.ctx = this.canvas.getContext('2d');
        this.isConnected = false;
        this.perception = null;
        this.status = { state: 'IDLE', phase: '', step: 0, max_steps: 0 };

        this.initElements();
        this.initEventListeners();
        this.connect();
    }

    initElements() {
        // Connection status
        this.connectionStatus = document.getElementById('connectionStatus');
        this.statusDot = this.connectionStatus.querySelector('.status-dot');
        this.statusText = this.connectionStatus.querySelector('span:last-child');

        // Video
        this.videoOverlay = document.getElementById('videoOverlay');

        // Controls
        this.btnStart = document.getElementById('btnStart');
        this.btnPause = document.getElementById('btnPause');
        this.btnLand = document.getElementById('btnLand');
        this.btnEmergency = document.getElementById('btnEmergency');
        this.targetInput = document.getElementById('targetInput');
        this.modeSelect = document.getElementById('modeSelect');

        // Perception
        this.percTarget = document.getElementById('percTarget');
        this.percVisible = document.getElementById('percVisible');
        this.percConfidence = document.getElementById('percConfidence');
        this.percConfidenceText = document.getElementById('percConfidenceText');
        this.percSize = document.getElementById('percSize');
        this.percSizeText = document.getElementById('percSizeText');
        this.percObstacle = document.getElementById('percObstacle');
        this.positionDot = document.getElementById('positionDot');

        // Telemetry
        this.telBattery = document.getElementById('telBattery');
        this.telBatteryText = document.getElementById('telBatteryText');
        this.telAltitude = document.getElementById('telAltitude');
        this.telTemp = document.getElementById('telTemp');
        this.telStatus = document.getElementById('telStatus');
        this.telPhase = document.getElementById('telPhase');

        // Log
        this.missionLog = document.getElementById('missionLog');
    }

    initEventListeners() {
        this.btnStart.addEventListener('click', () => this.sendCommand('start'));
        this.btnPause.addEventListener('click', () => this.sendCommand('pause'));
        this.btnLand.addEventListener('click', () => this.sendCommand('land'));
        this.btnEmergency.addEventListener('click', () => this.sendCommand('emergency_land'));
    }

    connect() {
        const wsUrl = `ws://${window.location.host}/ws`;
        this.log('Connecting to ' + wsUrl + '...', 'INFO');

        try {
            this.ws = new WebSocket(wsUrl);

            this.ws.onopen = () => this.onConnect();
            this.ws.onclose = () => this.onDisconnect();
            this.ws.onerror = (e) => this.onError(e);
            this.ws.onmessage = (e) => this.onMessage(e);
        } catch (error) {
            this.log('WebSocket error: ' + error.message, 'ERROR');
            setTimeout(() => this.connect(), 3000);
        }
    }

    onConnect() {
        this.isConnected = true;
        this.updateConnectionStatus(true);
        this.enableControls(true);
        this.log('Connected to dashboard server', 'INFO');
    }

    onDisconnect() {
        this.isConnected = false;
        this.updateConnectionStatus(false);
        this.enableControls(false);
        this.log('Disconnected from server', 'WARNING');

        // Attempt reconnect after 3 seconds
        setTimeout(() => this.connect(), 3000);
    }

    onError(error) {
        this.log('WebSocket error', 'ERROR');
    }

    onMessage(event) {
        try {
            const message = JSON.parse(event.data);

            switch (message.type) {
                case 'frame':
                    this.updateFrame(message.data);
                    break;
                case 'perception':
                    this.updatePerception(message.data);
                    break;
                case 'telemetry':
                    this.updateTelemetry(message.data);
                    break;
                case 'status':
                    this.updateStatus(message.data);
                    break;
                case 'log':
                    this.log(message.data.message, message.data.level);
                    break;
            }
        } catch (error) {
            console.error('Error parsing message:', error);
        }
    }

    updateConnectionStatus(connected) {
        if (connected) {
            this.statusDot.className = 'status-dot connected';
            this.statusText.textContent = 'Connected';
        } else {
            this.statusDot.className = 'status-dot disconnected';
            this.statusText.textContent = 'Disconnected';
        }
    }

    enableControls(enabled) {
        this.btnStart.disabled = !enabled;
        this.btnPause.disabled = !enabled;
        this.btnLand.disabled = !enabled;
        // Emergency button always enabled
    }

    updateFrame(base64Data) {
        const img = new Image();
        img.onload = () => {
            // Draw the frame
            this.ctx.drawImage(img, 0, 0, this.canvas.width, this.canvas.height);

            // Draw perception overlay if available
            if (this.perception) {
                this.drawPerceptionOverlay();
            }

            // Hide the overlay
            this.videoOverlay.classList.add('hidden');
        };
        img.src = 'data:image/jpeg;base64,' + base64Data;
    }

    drawPerceptionOverlay() {
        const p = this.perception;
        const centerX = this.canvas.width / 2;
        const centerY = this.canvas.height / 2;

        // Calculate target position from offsets
        const targetX = centerX + (p.horizontal_offset * centerX * 0.9);
        const targetY = centerY - (p.vertical_offset * centerY * 0.9);

        // Set color based on visibility
        const color = p.target_visible ? '#00ff00' : '#ff0000';

        this.ctx.strokeStyle = color;
        this.ctx.lineWidth = 2;
        this.ctx.setLineDash([]);

        // Draw center crosshair (reference)
        this.ctx.globalAlpha = 0.3;
        this.ctx.beginPath();
        this.ctx.moveTo(centerX - 30, centerY);
        this.ctx.lineTo(centerX + 30, centerY);
        this.ctx.moveTo(centerX, centerY - 30);
        this.ctx.lineTo(centerX, centerY + 30);
        this.ctx.stroke();
        this.ctx.globalAlpha = 1.0;

        if (p.target_visible) {
            // Draw target crosshair
            this.ctx.beginPath();
            this.ctx.moveTo(targetX - 25, targetY);
            this.ctx.lineTo(targetX + 25, targetY);
            this.ctx.moveTo(targetX, targetY - 25);
            this.ctx.lineTo(targetX, targetY + 25);
            this.ctx.stroke();

            // Draw size indicator circle
            const radius = Math.max(20, p.relative_size * 150);
            this.ctx.beginPath();
            this.ctx.arc(targetX, targetY, radius, 0, 2 * Math.PI);
            this.ctx.stroke();

            // Draw target box corners
            const boxSize = radius * 1.5;
            const cornerLen = 15;

            // Top-left
            this.ctx.beginPath();
            this.ctx.moveTo(targetX - boxSize, targetY - boxSize + cornerLen);
            this.ctx.lineTo(targetX - boxSize, targetY - boxSize);
            this.ctx.lineTo(targetX - boxSize + cornerLen, targetY - boxSize);
            this.ctx.stroke();

            // Top-right
            this.ctx.beginPath();
            this.ctx.moveTo(targetX + boxSize - cornerLen, targetY - boxSize);
            this.ctx.lineTo(targetX + boxSize, targetY - boxSize);
            this.ctx.lineTo(targetX + boxSize, targetY - boxSize + cornerLen);
            this.ctx.stroke();

            // Bottom-left
            this.ctx.beginPath();
            this.ctx.moveTo(targetX - boxSize, targetY + boxSize - cornerLen);
            this.ctx.lineTo(targetX - boxSize, targetY + boxSize);
            this.ctx.lineTo(targetX - boxSize + cornerLen, targetY + boxSize);
            this.ctx.stroke();

            // Bottom-right
            this.ctx.beginPath();
            this.ctx.moveTo(targetX + boxSize - cornerLen, targetY + boxSize);
            this.ctx.lineTo(targetX + boxSize, targetY + boxSize);
            this.ctx.lineTo(targetX + boxSize, targetY + boxSize - cornerLen);
            this.ctx.stroke();

            // Draw confidence text
            this.ctx.fillStyle = color;
            this.ctx.font = 'bold 14px sans-serif';
            this.ctx.fillText(
                `${Math.round(p.confidence * 100)}%`,
                targetX + boxSize + 5,
                targetY - boxSize
            );
        }

        // Draw obstacle warning if detected
        if (p.obstacle_ahead) {
            this.ctx.fillStyle = '#ff0000';
            this.ctx.font = 'bold 18px sans-serif';
            this.ctx.textAlign = 'center';
            this.ctx.fillText('OBSTACLE DETECTED', centerX, 30);
            this.ctx.textAlign = 'left';
        }
    }

    updatePerception(data) {
        this.perception = data;

        // Update target name from input
        this.percTarget.textContent = this.targetInput.value || '-';

        // Visibility indicator
        const visibleIndicator = this.percVisible.querySelector('.indicator');
        if (data.target_visible) {
            visibleIndicator.className = 'indicator indicator-on';
        } else {
            visibleIndicator.className = 'indicator indicator-off';
        }

        // Confidence bar
        const confidencePct = Math.round(data.confidence * 100);
        this.percConfidence.style.width = confidencePct + '%';
        this.percConfidenceText.textContent = confidencePct + '%';

        // Size/distance bar
        const sizePct = Math.round(data.relative_size * 100);
        this.percSize.style.width = sizePct + '%';
        if (data.relative_size < 0.15) {
            this.percSizeText.textContent = 'Far';
        } else if (data.relative_size < 0.4) {
            this.percSizeText.textContent = 'Medium';
        } else if (data.relative_size < 0.7) {
            this.percSizeText.textContent = 'Close';
        } else {
            this.percSizeText.textContent = 'Very Close';
        }

        // Obstacle indicator
        const obstacleIndicator = this.percObstacle.querySelector('.indicator');
        if (data.obstacle_ahead) {
            obstacleIndicator.className = 'indicator indicator-warning';
        } else {
            obstacleIndicator.className = 'indicator indicator-off';
        }

        // Position dot
        const gridWidth = this.positionDot.parentElement.offsetWidth;
        const gridHeight = this.positionDot.parentElement.offsetHeight;

        if (data.target_visible) {
            this.positionDot.classList.remove('not-visible');
            // Map offset [-1, 1] to position [0%, 100%]
            const dotX = 50 + (data.horizontal_offset * 45);
            const dotY = 50 - (data.vertical_offset * 45);
            this.positionDot.style.left = dotX + '%';
            this.positionDot.style.top = dotY + '%';
        } else {
            this.positionDot.classList.add('not-visible');
            this.positionDot.style.left = '50%';
            this.positionDot.style.top = '50%';
        }
    }

    updateTelemetry(data) {
        // Battery
        const battery = data.battery || 0;
        this.telBattery.style.width = battery + '%';
        this.telBatteryText.textContent = battery + '%';

        // Add low battery warning
        const batteryBar = this.telBattery.parentElement;
        if (battery < 20) {
            batteryBar.classList.add('low');
        } else {
            batteryBar.classList.remove('low');
        }

        // Altitude
        this.telAltitude.textContent = (data.altitude || 0) + ' cm';

        // Temperature
        this.telTemp.textContent = (data.temperature || 0) + '\u00B0C';
    }

    updateStatus(data) {
        this.status = data;

        // State badge
        this.telStatus.textContent = data.state;
        this.telStatus.className = 'value status-badge';
        if (data.state === 'EXECUTING') {
            this.telStatus.classList.add('executing');
        } else if (data.state === 'EMERGENCY' || data.state === 'ERROR') {
            this.telStatus.classList.add('emergency');
        } else if (data.state === 'COMPLETE') {
            this.telStatus.classList.add('complete');
        }

        // Phase info
        if (data.phase) {
            this.telPhase.textContent = `${data.phase} (${data.step}/${data.max_steps})`;
        } else {
            this.telPhase.textContent = '-';
        }

        // Update target display
        if (data.target) {
            this.percTarget.textContent = data.target;
        }
    }

    log(message, level = 'INFO') {
        const time = new Date().toLocaleTimeString('en-US', { hour12: false });

        const entry = document.createElement('div');
        entry.className = 'log-entry log-' + level.toLowerCase().replace('_', '');

        const timeSpan = document.createElement('span');
        timeSpan.className = 'log-time';
        timeSpan.textContent = time;

        const messageSpan = document.createElement('span');
        messageSpan.className = 'log-message';
        messageSpan.textContent = message;

        entry.appendChild(timeSpan);
        entry.appendChild(messageSpan);

        this.missionLog.appendChild(entry);

        // Auto-scroll to bottom
        this.missionLog.scrollTop = this.missionLog.scrollHeight;

        // Limit log entries
        while (this.missionLog.children.length > 100) {
            this.missionLog.removeChild(this.missionLog.firstChild);
        }
    }

    sendCommand(action) {
        if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
            this.log('Cannot send command: not connected', 'ERROR');
            return;
        }

        const message = {
            type: 'command',
            action: action,
            target: this.targetInput.value,
            mode: this.modeSelect.value
        };

        this.ws.send(JSON.stringify(message));
        this.log(`Command sent: ${action}`, 'COMMAND');
    }
}

// Initialize dashboard when DOM is ready
document.addEventListener('DOMContentLoaded', () => {
    window.dashboard = new TelloDashboard();
});

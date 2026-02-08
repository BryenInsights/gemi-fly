/**
 * Tello Gemini Inspector Dashboard
 * WebSocket client for real-time drone control and monitoring
 */

/* ── Boot Animation Sequence ─────────────────────────────── */

function runBootAnimation() {
    const splash = document.getElementById('splashOverlay');
    const splashLogo = document.getElementById('splashLogo');
    const dashboard = document.querySelector('.dashboard');
    const header = document.querySelector('.header');
    const brandText = document.querySelector('.brand-text');
    const timeline = document.querySelector('.phase-timeline-wrapper');
    const mainContent = document.querySelector('.main-content');

    if (!splash || !dashboard) return;

    // Mark dashboard as pending boot (hides elements via CSS)
    dashboard.classList.add('boot-pending');
    brandText.classList.add('boot-hidden');

    // Compute translation from center to header logo position
    const headerLogo = document.querySelector('.brand-logo');
    if (headerLogo && splashLogo) {
        const headerRect = headerLogo.getBoundingClientRect();
        const splashRect = splashLogo.getBoundingClientRect();
        // Translate in px, relative to splash logo center
        const tx = headerRect.left + headerRect.width / 2 - (splashRect.left + splashRect.width / 2);
        const ty = headerRect.top + headerRect.height / 2 - (splashRect.top + splashRect.height / 2);
        splashLogo.style.setProperty('--logo-tx', tx + 'px');
        splashLogo.style.setProperty('--logo-ty', ty + 'px');
    }

    // Phase 1 (0–1s): Logo appears centered (CSS handles the initial animation)

    // Phase 2 (~1s): Logo animates to header position
    setTimeout(() => {
        splashLogo.classList.add('animate-to-header');
    }, 1000);

    // Phase 3 (~1.7s): Splash fades out, header reveals
    setTimeout(() => {
        splash.classList.add('fade-out');

        // Reveal header with fadeUp
        header.classList.add('boot-reveal');
    }, 1700);

    // Phase 4 (~2.2s): Brand text slides in
    setTimeout(() => {
        brandText.classList.remove('boot-hidden');
        brandText.classList.add('reveal');
    }, 2200);

    // Phase 5 (~2.5s): Timeline and main content stagger in
    setTimeout(() => {
        timeline.classList.add('boot-reveal');
    }, 2500);

    setTimeout(() => {
        mainContent.classList.add('boot-reveal');
    }, 2600);

    // Phase 6 (~3.5s): Remove splash overlay from DOM
    setTimeout(() => {
        splash.classList.add('hidden');
        dashboard.classList.remove('boot-pending');
    }, 3500);
}

class TelloDashboard {
    constructor() {
        this.ws = null;
        this.canvas = document.getElementById('videoCanvas');
        this.ctx = this.canvas.getContext('2d');
        this.isConnected = false;
        this.perception = null;
        this.status = { state: 'IDLE', phase: '', step: 0, max_steps: 0 };

        this.lastPerceptionTime = null;
        this.reportData = null;
        this.missionStopped = false;

        // AI Activity tracking
        this.aiActivity = {
            totalCalls: 0,
            latencies: [],
            totalAiTimeMs: 0,
            currentOp: null,
            timerInterval: null,
            timerStart: null,
        };

        this.phases = [
            { name: 'Recon', key: 'recon', status: 'pending', startTime: null, endTime: null },
            { name: 'Analysis', key: 'analysis', status: 'pending', startTime: null, endTime: null },
            { name: 'Acquire', key: 'acquire', status: 'pending', startTime: null, endTime: null },
            { name: 'Approach', key: 'approach', status: 'pending', startTime: null, endTime: null },
            { name: 'Inspection', key: 'inspection', status: 'pending', startTime: null, endTime: null },
        ];
        this.currentPhaseIndex = -1;

        this.initElements();
        this.initEventListeners();
        this.checkDemoMode();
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
        this.btnSkipPhase = document.getElementById('btnSkipPhase');
        this.skipPhaseLabel = document.getElementById('skipPhaseLabel');
        this.targetInput = document.getElementById('targetInput');
        this.demoSelect = document.getElementById('demoSelect');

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

        // AI Activity
        this.aiActivityPanel = document.getElementById('aiActivityPanel');
        this.aiCallCount = document.getElementById('aiCallCount');
        this.aiBadgeFlash = document.getElementById('aiBadgeFlash');
        this.aiBadgePro = document.getElementById('aiBadgePro');
        this.aiOpIcon = document.getElementById('aiOpIcon');
        this.aiOpName = document.getElementById('aiOpName');
        this.aiOpDesc = document.getElementById('aiOpDesc');
        this.aiElapsed = document.getElementById('aiElapsed');
        this.aiLatency = document.getElementById('aiLatency');
        this.aiStatCalls = document.getElementById('aiStatCalls');
        this.aiStatAvg = document.getElementById('aiStatAvg');
        this.aiStatTotal = document.getElementById('aiStatTotal');
    }

    initEventListeners() {
        this.btnStart.addEventListener('click', () => this.sendCommand('start'));
        this.btnPause.addEventListener('click', () => this.sendCommand('pause'));
        this.btnLand.addEventListener('click', () => this.sendCommand('land'));
        this.btnEmergency.addEventListener('click', () => this.sendCommand('emergency_land'));
        this.btnSkipPhase.addEventListener('click', () => this.sendCommand('skip_phase'));

        if (this.demoSelect) {
            this.demoSelect.addEventListener('change', () => {
                const selected = this.demoSelect.selectedOptions[0];
                if (selected && selected.dataset.target) {
                    this.targetInput.value = selected.dataset.target;
                }
            });
        }
    }

    connect() {
        const wsUrl = `ws://${window.location.host}/ws`;
        if (!this.missionStopped) {
            this.log('Connecting to ' + wsUrl + '...', 'INFO');
        }

        try {
            this.ws = new WebSocket(wsUrl);

            this.ws.onopen = () => this.onConnect();
            this.ws.onclose = () => this.onDisconnect();
            this.ws.onerror = (e) => this.onError(e);
            this.ws.onmessage = (e) => this.onMessage(e);
        } catch (error) {
            if (!this.missionStopped) {
                this.log('WebSocket error: ' + error.message, 'ERROR');
            }
            setTimeout(() => this.connect(), 3000);
        }
    }

    onConnect() {
        this.isConnected = true;
        this.updateConnectionStatus(true);
        this.enableControls(true);
        if (!this.missionStopped) {
            this.log('Connected to dashboard server', 'INFO');
        }
    }

    onDisconnect() {
        this.isConnected = false;
        this.updateConnectionStatus(false);
        this.enableControls(false);
        if (!this.missionStopped) {
            this.log('Disconnected from server', 'WARNING');
        }

        // Attempt reconnect after 3 seconds
        setTimeout(() => this.connect(), 3000);
    }

    onError(error) {
        if (!this.missionStopped) {
            this.log('WebSocket error', 'ERROR');
        }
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
                    if (!this.missionStopped) {
                        this.log(message.data.message, message.data.level);
                    }
                    break;
                case 'ai_result':
                    if (!this.missionStopped) {
                        this.addAiResult(message.data);
                    }
                    break;
                case 'ai_activity':
                    this.updateAiActivity(message.data);
                    break;
                case 'report_data':
                    this.reportData = message.data;
                    this.showReportButton();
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

        // Compute fade opacity based on time since last perception
        let overlayOpacity = 1.0;
        let elapsed = 0;
        if (this.lastPerceptionTime) {
            elapsed = (Date.now() - this.lastPerceptionTime) / 1000;
            overlayOpacity = Math.max(0.1, 1.0 - (elapsed / 1.5) * 0.9);
        }
        this.ctx.globalAlpha = overlayOpacity;

        // Set color based on visibility
        const color = p.target_visible ? '#00ff00' : '#ff0000';

        this.ctx.strokeStyle = color;
        this.ctx.lineWidth = 2;
        this.ctx.setLineDash([]);

        // Draw center crosshair (reference)
        const savedAlpha = this.ctx.globalAlpha;
        this.ctx.globalAlpha = overlayOpacity * 0.3;
        this.ctx.beginPath();
        this.ctx.moveTo(centerX - 30, centerY);
        this.ctx.lineTo(centerX + 30, centerY);
        this.ctx.moveTo(centerX, centerY - 30);
        this.ctx.lineTo(centerX, centerY + 30);
        this.ctx.stroke();
        this.ctx.globalAlpha = savedAlpha;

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

        // Draw age label
        if (this.lastPerceptionTime && elapsed > 0.1) {
            this.ctx.fillStyle = 'rgba(255,255,255,0.7)';
            this.ctx.font = '12px sans-serif';
            this.ctx.textAlign = 'right';
            this.ctx.fillText(elapsed.toFixed(1) + 's ago', this.canvas.width - 10, this.canvas.height - 10);
            this.ctx.textAlign = 'left';
        }

        // Restore full opacity
        this.ctx.globalAlpha = 1.0;
    }

    updatePerception(data) {
        this.perception = data;
        this.lastPerceptionTime = Date.now();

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

        // Position dot (element may not exist if target position grid is removed)
        if (this.positionDot && this.positionDot.parentElement) {
            if (data.target_visible) {
                this.positionDot.classList.remove('not-visible');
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
        this.telAltitude.textContent = (data.altitude || 0);

        // Temperature
        this.telTemp.textContent = (data.temperature || 0);
    }

    updateStatus(data) {
        const prevPhase = this.status.phase;
        this.status = data;

        // Track phase transitions for timeline
        if (data.phase && data.phase !== prevPhase) {
            const newIndex = this.phases.findIndex(p => p.key === data.phase);
            if (newIndex !== -1) {
                // Close previous phase
                if (this.currentPhaseIndex >= 0 && this.currentPhaseIndex < this.phases.length) {
                    this.phases[this.currentPhaseIndex].endTime = Date.now();
                    this.phases[this.currentPhaseIndex].status = 'complete';
                }
                // Open new phase
                this.phases[newIndex].startTime = Date.now();
                this.phases[newIndex].status = 'active';
                this.currentPhaseIndex = newIndex;
                this.updateTimeline();
            }
        }

        // Mark final phase complete when mission completes
        if (data.state === 'COMPLETE' && this.currentPhaseIndex >= 0) {
            this.phases[this.currentPhaseIndex].endTime = Date.now();
            this.phases[this.currentPhaseIndex].status = 'complete';
            this.currentPhaseIndex = -1;
            this.updateTimeline();
        }

        // Stop logging when mission ends
        if (data.state === 'COMPLETE' || data.state === 'EMERGENCY' || data.state === 'ERROR') {
            this.missionStopped = true;
        }

        // Re-enable controls when READY
        if (data.state === 'READY') {
            this.missionStopped = false;
            this.btnStart.disabled = false;
            this.targetInput.disabled = false;
        } else if (data.state === 'EXECUTING' || data.state === 'TAKEOFF' || data.state === 'LANDING') {
            this.btnStart.disabled = true;
            this.targetInput.disabled = true;
        }

        // State badge
        this.telStatus.textContent = data.state;
        this.telStatus.className = 'value status-badge';
        if (data.state === 'EXECUTING') {
            this.telStatus.classList.add('executing');
        } else if (data.state === 'EMERGENCY' || data.state === 'ERROR') {
            this.telStatus.classList.add('emergency');
        } else if (data.state === 'COMPLETE') {
            this.telStatus.classList.add('complete');
        } else if (data.state === 'READY') {
            this.telStatus.classList.add('ready');
        }

        // Phase info
        if (data.phase) {
            this.telPhase.textContent = `${data.phase} (${data.step}/${data.max_steps})`;
        } else {
            this.telPhase.textContent = '-';
        }

        // Update target display and pre-fill input when READY
        if (data.target) {
            this.percTarget.textContent = data.target;
            if (data.state === 'READY' && !this.targetInput.disabled) {
                this.targetInput.value = data.target;
            }
        }

        // Demo mode controls state
        if (this.isDemo && this.demoSelect) {
            const isPlaying = data.state === 'EXECUTING' || data.state === 'TAKEOFF';
            this.demoSelect.disabled = isPlaying;
        }

        // Skip button state (demo mode only)
        if (this.isDemo && this.btnSkipPhase) {
            const isPlaying = data.state === 'EXECUTING' || data.state === 'TAKEOFF';
            this.btnSkipPhase.disabled = !isPlaying;
            // Update label based on current phase
            if (this.skipPhaseLabel) {
                if (data.phase === 'approach') {
                    this.skipPhaseLabel.textContent = 'Next Step';
                } else if (data.phase === 'inspection') {
                    this.skipPhaseLabel.textContent = 'Skip Wait';
                } else {
                    this.skipPhaseLabel.textContent = 'Skip Phase';
                }
            }
        }
    }

    log(message, level = 'INFO') {
        const time = new Date().toLocaleTimeString('en-US', { hour12: false });

        const entry = document.createElement('div');
        entry.className = 'log-entry log-' + level.toLowerCase().replace('_', '');

        const timeSpan = document.createElement('span');
        timeSpan.className = 'log-time';
        timeSpan.textContent = time;

        const levelTag = document.createElement('span');
        levelTag.className = 'log-level-tag';
        levelTag.textContent = level.replace('_', ' ');

        const messageSpan = document.createElement('span');
        messageSpan.className = 'log-message';
        messageSpan.textContent = message;

        entry.appendChild(timeSpan);
        entry.appendChild(levelTag);
        entry.appendChild(messageSpan);

        this.missionLog.appendChild(entry);

        // Auto-scroll to bottom
        entry.scrollIntoView({ behavior: 'smooth', block: 'end' });

        // Update log count
        const logCount = document.getElementById('logCount');
        if (logCount) {
            const count = this.missionLog.children.length;
            logCount.textContent = count + (count === 1 ? ' entry' : ' entries');
        }

        // Limit log entries
        while (this.missionLog.children.length > 100) {
            this.missionLog.removeChild(this.missionLog.firstChild);
        }
    }

    updateTimeline() {
        const nodes = document.querySelectorAll('.phase-node');
        nodes.forEach(node => {
            const key = node.dataset.phase;
            const phase = this.phases.find(p => p.key === key);
            if (!phase) return;

            node.classList.remove('active', 'complete');
            if (phase.status === 'active') {
                node.classList.add('active');
            } else if (phase.status === 'complete') {
                node.classList.add('complete');
            }

            const durationEl = node.querySelector('.phase-duration');
            if (phase.status === 'complete' && phase.startTime && phase.endTime) {
                const secs = ((phase.endTime - phase.startTime) / 1000).toFixed(1);
                durationEl.textContent = secs + 's';
            } else if (phase.status === 'active' && phase.startTime) {
                durationEl.textContent = '...';
            } else {
                durationEl.textContent = '';
            }
        });

        // Update connectors
        const connectors = document.querySelectorAll('.phase-connector');
        connectors.forEach((conn, i) => {
            conn.classList.remove('active');
            if (i < this.phases.length - 1 && this.phases[i].status === 'complete') {
                conn.classList.add('active');
            }
        });
    }

    highlightJson(json) {
        return json
            .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
            .replace(/"([^"]+)":/g, '<span class="json-key">"$1"</span>:')
            .replace(/: "([^"]*)"/g, ': <span class="json-string">"$1"</span>')
            .replace(/: (\d+\.?\d*)/g, ': <span class="json-number">$1</span>')
            .replace(/: (true|false)/g, ': <span class="json-bool">$1</span>')
            .replace(/: (null)/g, ': <span class="json-null">$1</span>');
    }

    addAiResult(data) {
        const time = new Date().toLocaleTimeString('en-US', { hour12: false });
        const icons = {
            perception: '\u{1F441}',
            frame_analysis: '\u{1F50D}',
            spatial_instruction: '\u{1F9ED}',
            refined_label: '\u{1F3F7}',
            inspection: '\u{1F4CB}'
        };
        const icon = icons[data.result_type] || '\u{1F916}';

        const card = document.createElement('div');
        card.className = 'ai-result-card';

        const header = document.createElement('div');
        header.className = 'card-header';
        header.innerHTML = `<span class="card-icon">${icon}</span><span class="card-summary">${data.summary}</span><span class="card-time">${time}</span><svg class="card-chevron" width="14" height="14" viewBox="0 0 14 14" fill="none"><path d="M4 5.5L7 8.5L10 5.5" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>`;

        const body = document.createElement('div');
        body.className = 'card-body';
        const pre = document.createElement('pre');
        pre.innerHTML = this.highlightJson(JSON.stringify(data.data, null, 2));
        body.appendChild(pre);

        card.appendChild(header);
        card.appendChild(body);
        card.addEventListener('click', () => {
            card.classList.toggle('expanded');
            if (card.classList.contains('expanded')) {
                setTimeout(() => card.scrollIntoView({ behavior: 'smooth', block: 'nearest' }), 50);
            }
        });

        this.missionLog.appendChild(card);
        card.scrollIntoView({ behavior: 'smooth', block: 'end' });

        while (this.missionLog.children.length > 100) {
            this.missionLog.removeChild(this.missionLog.firstChild);
        }
    }

    showReportButton() {
        const btn = document.getElementById('btnReport');
        if (btn && this.reportData) {
            btn.style.display = '';
            btn.addEventListener('click', () => this.generateReport());
        }
    }

    async generateReport() {
        if (!this.reportData) return;
        const d = this.reportData;
        const meta = d.metadata || {};
        const insp = d.inspection_result || {};
        const duration = meta.duration_seconds ? meta.duration_seconds.toFixed(1) + 's' : 'N/A';
        const phases = (meta.phases_completed || []).join(' \u2192 ');
        const findings = (insp.findings || []).map(f => `<li>${f}</li>`).join('');

        // Open window SYNCHRONOUSLY in click handler context — before any await.
        // Browsers block window.open after an await (popup blocker).
        const win = window.open('', '_blank');
        if (!win) return;

        // Now safe to await — window is already open
        let logoDataUrl = '';
        try {
            const resp = await fetch('/static/logo.png');
            const blob = await resp.blob();
            logoDataUrl = await new Promise(resolve => {
                const reader = new FileReader();
                reader.onloadend = () => resolve(reader.result);
                reader.readAsDataURL(blob);
            });
        } catch { /* logo is optional */ }

        const logoImg = logoDataUrl
            ? `<img src="${logoDataUrl}" style="height: 40px; width: auto; margin-right: 0.75rem;">`
            : '';

        const reportHtml = `
        <div id="reportContent" style="font-family: 'DM Sans', -apple-system, BlinkMacSystemFont, sans-serif; color: #1a1816; padding: 1.5rem 2rem 1rem; max-width: 800px; margin: 0 auto;">
            <div style="text-align: center; margin-bottom: 0.5rem; padding-bottom: 0.5rem; border-bottom: 1px solid #e2ddd7;">
                <div style="display: flex; align-items: center; justify-content: center; gap: 0.75rem; margin-bottom: 0.25rem;">
                    ${logoImg}
                    <h1 style="font-family: 'Instrument Serif', Georgia, serif; font-size: 2rem; margin: 0; color: #1a1816; font-weight: 400;">Gemini-fly</h1>
                </div>
                <h2 style="font-size: 0.75rem; font-weight: 600; color: #9e9690; text-transform: uppercase; letter-spacing: 0.08em; margin: 0;">Autonomous Drone Inspection System</h2>
            </div>

            <div style="display: flex; gap: 1.25rem; margin-bottom: 0.75rem; flex-wrap: wrap; page-break-inside: avoid; break-inside: avoid;">
                <div style="flex: 1; min-width: 250px; text-align: center;">
                    <p style="font-size: 0.6875rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; color: #9e9690; margin-bottom: 0.5rem;">Acquisition Frame</p>
                    <img src="data:image/jpeg;base64,${d.acquisition_frame}" style="max-width: 100%; max-height: 360px; object-fit: contain; border-radius: 10px; border: 1px solid #e2ddd7;">
                </div>
                <div style="flex: 1; min-width: 250px; text-align: center;">
                    <p style="font-size: 0.6875rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; color: #9e9690; margin-bottom: 0.5rem;">Inspection Frame</p>
                    <img src="data:image/jpeg;base64,${d.inspection_frame}" style="max-width: 100%; max-height: 360px; object-fit: contain; border-radius: 10px; border: 1px solid #e2ddd7;">
                </div>
            </div>

            <div style="background: #f6f4f1; border: 1px solid #e2ddd7; border-radius: 10px; padding: 0.75rem; margin-bottom: 0.75rem; page-break-inside: avoid; break-inside: avoid;">
                <h3 style="font-family: 'Instrument Serif', Georgia, serif; font-weight: 400; margin: 0 0 0.75rem 0; color: #2563eb; font-size: 1.125rem;">Inspection Findings</h3>
                <p style="margin-bottom: 0.5rem; line-height: 1.6;">${insp.description || 'No description available'}</p>
                <ul style="padding-left: 1.25rem; margin-bottom: 0.5rem; line-height: 1.8;">${findings || '<li>No findings</li>'}</ul>
                <p style="color: #9e9690; font-size: 0.8125rem; font-family: 'JetBrains Mono', monospace; margin: 0;">Confidence: ${insp.confidence ? (insp.confidence * 100).toFixed(0) + '%' : 'N/A'}</p>
            </div>

            <div style="background: #f6f4f1; border: 1px solid #e2ddd7; border-radius: 10px; padding: 0.75rem; margin-bottom: 0.75rem; page-break-inside: avoid; break-inside: avoid;">
                <h3 style="font-family: 'Instrument Serif', Georgia, serif; font-weight: 400; margin: 0 0 0.75rem 0; color: #7c3aed; font-size: 1.125rem;">Mission Metadata</h3>
                <table style="width: 100%; font-size: 0.875rem; border-collapse: collapse; table-layout: auto;">
                    <tr><td style="padding: 0.5rem 0; color: #6b6560; white-space: nowrap; padding-right: 0.75rem; vertical-align: top;">Target</td><td style="padding: 0.5rem 0; font-weight: 600; word-break: break-word;">${meta.target || 'N/A'}</td></tr>
                    <tr><td style="padding: 0.5rem 0; color: #6b6560; white-space: nowrap; padding-right: 0.75rem; vertical-align: top;">Duration</td><td style="padding: 0.5rem 0; font-weight: 600; font-family: 'JetBrains Mono', monospace; word-break: break-word;">${duration}</td></tr>
                    <tr><td style="padding: 0.5rem 0; color: #6b6560; white-space: nowrap; padding-right: 0.75rem; vertical-align: top;">Phases</td><td style="padding: 0.5rem 0; font-weight: 600; word-break: break-word;">${phases || 'N/A'}</td></tr>
                    <tr><td style="padding: 0.5rem 0; color: #6b6560; white-space: nowrap; padding-right: 0.75rem; vertical-align: top;">Battery</td><td style="padding: 0.5rem 0; font-weight: 600; font-family: 'JetBrains Mono', monospace; word-break: break-word;">${meta.battery_start ?? '?'}% \u2192 ${meta.battery_end ?? '?'}%</td></tr>
                </table>
            </div>

            <p style="text-align: center; color: #9e9690; font-size: 0.6875rem; margin-top: 0.75rem; letter-spacing: 0.03em;">Generated by Gemini-fly \u2014 Powered by Gemini 3</p>
        </div>`;

        win.document.write(`<!DOCTYPE html><html><head><title>Inspection Report</title>
            <link href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Instrument+Serif&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
            </head><body style="margin:0; background: white;">
            ${reportHtml}
            </body></html>`);
        win.document.close();
    }

    checkDemoMode() {
        fetch('/api/demo-info')
            .then(res => res.json())
            .then(info => {
                if (!info.demo_mode) return;
                this.showDemoBadge();
                this.isDemo = true;

                // Populate demo selector
                if (info.demos && info.demos.length > 0 && this.demoSelect) {
                    info.demos.forEach(demo => {
                        const opt = document.createElement('option');
                        opt.value = demo.id;
                        opt.textContent = demo.label;
                        opt.dataset.target = demo.target;
                        this.demoSelect.appendChild(opt);
                    });
                    // Show select, hide text input
                    this.demoSelect.style.display = '';
                    this.targetInput.style.display = 'none';
                    // Update label
                    const label = document.querySelector('.target-input label');
                    if (label) label.textContent = 'Select Demo';
                    // Set target from first option
                    this.targetInput.value = info.demos[0].target;
                } else if (info.target) {
                    this.targetInput.value = info.target;
                    this.targetInput.disabled = true;
                }

                if (this.btnSkipPhase) {
                    this.btnSkipPhase.style.display = '';
                }
            })
            .catch(() => {});
    }

    showDemoBadge() {
        const badge = document.createElement('div');
        badge.className = 'demo-badge';
        badge.innerHTML = '<span class="demo-dot"></span>DEMO';
        const headerBrand = document.querySelector('.header-brand');
        if (headerBrand) {
            headerBrand.appendChild(badge);
        }
    }

    sendCommand(action) {
        if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
            this.log('Cannot send command: not connected', 'ERROR');
            return;
        }

        if (action === 'start') {
            this.missionStopped = false;
            this._resetAiActivity();

            // Reset phase timeline
            this.phases.forEach(p => {
                p.status = 'pending';
                p.startTime = null;
                p.endTime = null;
            });
            this.currentPhaseIndex = -1;
            this.updateTimeline();

            // Clear perception overlay
            this.perception = null;

            // Clear mission log
            while (this.missionLog.firstChild) {
                this.missionLog.removeChild(this.missionLog.firstChild);
            }
            const logCount = document.getElementById('logCount');
            if (logCount) logCount.textContent = '0 entries';

            // Hide report button
            const btnReport = document.getElementById('btnReport');
            if (btnReport) btnReport.style.display = 'none';
            this.reportData = null;
        }

        if (action === 'skip_phase' && this.btnSkipPhase) {
            this.btnSkipPhase.disabled = true;
        }

        const message = {
            type: 'command',
            action: action,
            target: this.targetInput.value,
            mode: 'exploration'
        };
        // Include selected demo ID if in demo mode
        if (this.isDemo && this.demoSelect && this.demoSelect.value) {
            message.demo_id = this.demoSelect.value;
        }

        this.ws.send(JSON.stringify(message));
        this.log(`Command sent: ${action}`, 'COMMAND');
    }

    // ── AI Activity Panel ───────────────────────────────────

    _operationLabels = {
        perception: 'Perception',
        frame_analysis: 'Frame Analysis',
        spatial_instruction: 'Spatial Planning',
        refine_label: 'Label Refinement',
        inspection: 'Inspection',
    };

    updateAiActivity(data) {
        const { status, operation, model, description, latency_ms, call_index } = data;

        if (status === 'started') {
            this.aiActivity.currentOp = operation;

            // Panel state
            this.aiActivityPanel.classList.remove('just-completed', 'error');
            this.aiActivityPanel.classList.add('thinking');

            // Model badges
            this.aiBadgeFlash.classList.toggle('active', model === 'Flash');
            this.aiBadgePro.classList.toggle('active', model === 'Pro');

            // Operation display
            this.aiOpName.textContent = this._operationLabels[operation] || operation;
            this.aiOpDesc.textContent = description;

            // Start live elapsed timer
            this._startActivityTimer();

        } else if (status === 'completed' || status === 'error') {
            this._stopActivityTimer();
            this.aiActivity.currentOp = null;

            // Panel state flash
            this.aiActivityPanel.classList.remove('thinking');
            const flashClass = status === 'completed' ? 'just-completed' : 'error';
            this.aiActivityPanel.classList.add(flashClass);
            setTimeout(() => this.aiActivityPanel.classList.remove(flashClass), 1200);

            // Deactivate model badges
            this.aiBadgeFlash.classList.remove('active');
            this.aiBadgePro.classList.remove('active');

            // Operation display
            this.aiOpName.textContent = this._operationLabels[operation] || operation;
            this.aiOpDesc.textContent = description;

            // Latency display
            if (latency_ms > 0) {
                this.aiLatency.textContent = latency_ms < 1000
                    ? Math.round(latency_ms) + ' ms'
                    : (latency_ms / 1000).toFixed(1) + ' s';
            }

            // Update cumulative stats
            if (status === 'completed' && latency_ms > 0) {
                this.aiActivity.totalCalls++;
                this.aiActivity.latencies.push(latency_ms);
                this.aiActivity.totalAiTimeMs += latency_ms;

                this.aiStatCalls.textContent = this.aiActivity.totalCalls;

                const avg = this.aiActivity.totalAiTimeMs / this.aiActivity.latencies.length;
                this.aiStatAvg.textContent = (avg / 1000).toFixed(1);

                const totalSec = this.aiActivity.totalAiTimeMs / 1000;
                this.aiStatTotal.textContent = totalSec < 60
                    ? totalSec.toFixed(1) + 's'
                    : (totalSec / 60).toFixed(1) + 'm';
            }

            // Call count in header
            this.aiCallCount.textContent = this.aiActivity.totalCalls +
                (this.aiActivity.totalCalls === 1 ? ' call' : ' calls');
        }
    }

    _startActivityTimer() {
        this._stopActivityTimer();
        this.aiActivity.timerStart = Date.now();
        this.aiElapsed.textContent = '0.0s';
        this.aiActivity.timerInterval = setInterval(() => {
            const elapsed = (Date.now() - this.aiActivity.timerStart) / 1000;
            this.aiElapsed.textContent = elapsed.toFixed(1) + 's';
        }, 100);
    }

    _stopActivityTimer() {
        if (this.aiActivity.timerInterval) {
            clearInterval(this.aiActivity.timerInterval);
            this.aiActivity.timerInterval = null;
        }
        this.aiElapsed.textContent = '';
    }

    _resetAiActivity() {
        this._stopActivityTimer();
        this.aiActivity.totalCalls = 0;
        this.aiActivity.latencies = [];
        this.aiActivity.totalAiTimeMs = 0;
        this.aiActivity.currentOp = null;

        this.aiActivityPanel.classList.remove('thinking', 'just-completed', 'error');
        this.aiBadgeFlash.classList.remove('active');
        this.aiBadgePro.classList.remove('active');
        this.aiOpName.textContent = 'Idle';
        this.aiOpDesc.textContent = 'Waiting for mission';
        this.aiElapsed.textContent = '';
        this.aiLatency.textContent = '--';
        this.aiCallCount.textContent = '0 calls';
        this.aiStatCalls.textContent = '0';
        this.aiStatAvg.textContent = '--';
        this.aiStatTotal.textContent = '0s';
    }
}

// Initialize dashboard when DOM is ready
document.addEventListener('DOMContentLoaded', () => {
    runBootAnimation();
    window.dashboard = new TelloDashboard();
});

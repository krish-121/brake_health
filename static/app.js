const socket = io();

// DOM Elements
const gaugeFill = document.getElementById('gauge-fill');
const healthValue = document.getElementById('health-value');
const statusBox = document.getElementById('status-box');
const statusText = document.getElementById('status-text');
const statusSubtext = document.getElementById('status-subtext');
const currentFile = document.getElementById('current-file');
const driftValue = document.getElementById('drift-value');
const liveDot = document.getElementById('live-dot');

// Chart Setup
const ctx = document.getElementById('driftChart').getContext('2d');
const driftChart = new Chart(ctx, {
    type: 'line',
    data: {
        labels: [],
        datasets: [{
            label: 'Acoustic Drift',
            data: [],
            borderColor: '#10b981',
            backgroundColor: 'rgba(16, 185, 129, 0.1)',
            borderWidth: 2,
            fill: true,
            tension: 0.4,
            pointRadius: 4,
            pointBackgroundColor: '#0f172a',
            pointBorderColor: '#10b981'
        }]
    },
    options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
            legend: { display: false }
        },
        scales: {
            y: {
                beginAtZero: true,
                suggestedMax: 1.0,
                grid: { color: 'rgba(255, 255, 255, 0.05)' },
                ticks: { color: '#94a3b8' }
            },
            x: {
                grid: { display: false },
                ticks: { display: false }
            }
        },
        animation: {
            duration: 500
        }
    }
});

const maxDataPoints = 15;

socket.on('audio_update', (data) => {
    // 1. Update Details
    currentFile.innerText = data.filename;
    document.getElementById('true-status').innerText = data.true_status;
    driftValue.innerText = data.drift.toFixed(4);

    // 2. Update Gauge
    // Circumference is approx 125.6. Offset 0 = full (100%), 125.6 = empty (0%)
    healthValue.innerText = `${data.health}%`;
    const offset = 125.6 - (data.health / 100) * 125.6;
    gaugeFill.style.strokeDashoffset = offset;

    // 3. Update Status Box & Colors
    const isAbnormal = data.status.includes('WEAR');
    
    if (isAbnormal) {
        statusBox.className = 'status-box abnormal';
        statusText.innerText = 'WEAR DETECTED';
        statusSubtext.innerText = 'Abnormal acoustic signature found. Maintenance required.';
        gaugeFill.className.baseVal = 'gauge-fill abnormal';
        liveDot.className = 'pulse-dot abnormal';
        
        driftChart.data.datasets[0].borderColor = '#ef4444';
        driftChart.data.datasets[0].backgroundColor = 'rgba(239, 68, 68, 0.1)';
        driftChart.data.datasets[0].pointBorderColor = '#ef4444';
    } else {
        statusBox.className = 'status-box normal';
        statusText.innerText = 'NORMAL';
        statusSubtext.innerText = 'Brakes operating within normal acoustic parameters.';
        gaugeFill.className.baseVal = 'gauge-fill normal';
        liveDot.className = 'pulse-dot normal';

        driftChart.data.datasets[0].borderColor = '#10b981';
        driftChart.data.datasets[0].backgroundColor = 'rgba(16, 185, 129, 0.1)';
        driftChart.data.datasets[0].pointBorderColor = '#10b981';
    }

    // 4. Update Chart
    driftChart.data.labels.push('');
    driftChart.data.datasets[0].data.push(data.drift);
    
    if (driftChart.data.labels.length > maxDataPoints) {
        driftChart.data.labels.shift();
        driftChart.data.datasets[0].data.shift();
    }
    
    driftChart.update();
});

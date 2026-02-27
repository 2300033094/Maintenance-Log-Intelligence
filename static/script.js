async function analyzeLog() {
    const logText = document.getElementById('logInput').value;
    const response = await fetch('/analyze', {
        method: 'POST',
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({log_text: logText})
    });
    const results = await response.json();
    document.getElementById('faultPrediction').textContent = results.predicted_fault;
    document.getElementById('results').style.display = 'block';
}

fetch('/stats').then(r => r.json()).then(stats => {
    document.getElementById('stats').innerHTML = `
        <div>Total Logs: ${stats.total_logs}</div>
        <div>Vehicles: ${stats.vehicles}</div>
    `;
});

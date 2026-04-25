import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from openenv.core.env_server.http_server import create_app
except Exception as e:
    raise ImportError("openenv-core is required. Install with: pip install openenv-core") from e

from fastapi.responses import HTMLResponse
from fastapi import Request
from models import AdvanceAgentAction, AdvanceAgentObservation
from server.Advance_agent_environment import AdvanceAgentEnvironment


def env_factory() -> AdvanceAgentEnvironment:
    return AdvanceAgentEnvironment()

app = create_app(
    env=env_factory,
    action_cls=AdvanceAgentAction,
    observation_cls=AdvanceAgentObservation,
    env_name="Advance_agent_environment",
    max_concurrent_envs=1,
)


DASHBOARD_HTML = """<!DOCTYPE html>
<html>
<head>
    <title>🤖 EDA OpenEnv Dashboard</title>
    <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body { font-family: 'Segoe UI', Arial, sans-serif; background: #0f0f0f; color: #fff; padding: 20px; }
        h1 { color: #4fc3f7; margin-bottom: 4px; font-size: 24px; }
        .subtitle { color: #888; margin-bottom: 20px; font-size: 13px; }
        .row { display: flex; gap: 16px; flex-wrap: wrap; margin-bottom: 16px; }
        .box { background: #1a1a2e; padding: 16px; border-radius: 10px; border: 1px solid #2a2a4a; flex: 1; min-width: 200px; }
        .box h3 { color: #4fc3f7; margin-bottom: 12px; font-size: 14px; text-transform: uppercase; letter-spacing: 1px; }
        button { background: #4fc3f7; color: #000; border: none; padding: 9px 18px; border-radius: 6px; cursor: pointer; margin: 4px; font-size: 13px; font-weight: bold; transition: opacity 0.2s; }
        button:hover { opacity: 0.8; }
        .btn-green { background: #66bb6a; }
        .btn-orange { background: #ffa726; }
        .btn-red { background: #ef5350; color: white; }
        .btn-gray { background: #444; color: white; }
        select { background: #2a2a4a; color: white; border: 1px solid #444; padding: 8px 12px; border-radius: 6px; margin: 4px; font-size: 13px; }
        .pipeline { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; margin: 10px 0; }
        .step-box { padding: 8px 14px; border-radius: 20px; font-size: 12px; font-weight: bold; border: 2px solid #444; color: #888; transition: all 0.3s; }
        .step-done { background: #1b5e20; border-color: #66bb6a; color: #66bb6a; }
        .step-next { background: #1a237e; border-color: #4fc3f7; color: #4fc3f7; animation: pulse 1.5s infinite; }
        .step-pending { background: #1a1a1a; border-color: #333; color: #555; }
        .arrow { color: #444; font-size: 18px; }
        @keyframes pulse { 0%,100% { opacity:1; } 50% { opacity:0.5; } }
        .metric { text-align: center; padding: 10px; }
        .metric-val { font-size: 32px; font-weight: bold; color: #4fc3f7; }
        .metric-val.good { color: #66bb6a; }
        .metric-val.bad { color: #ef5350; }
        .metric-label { font-size: 11px; color: #888; margin-top: 4px; text-transform: uppercase; }
        .task-badge { display: inline-block; padding: 6px 14px; border-radius: 20px; font-size: 13px; font-weight: bold; margin: 6px 0; }
        .easy { background: #1b5e20; color: #66bb6a; }
        .medium { background: #e65100; color: #ffa726; }
        .hard { background: #b71c1c; color: #ef9a9a; }
        .log { background: #0a0a1a; padding: 12px; border-radius: 8px; height: 180px; overflow-y: auto; font-family: monospace; font-size: 12px; color: #00ff00; border: 1px solid #1a1a3a; }
        .log .warn { color: #ffa726; }
        .log .error { color: #ef5350; }
        .log .success { color: #66bb6a; }
        .log .info { color: #4fc3f7; }
        .dataset-table { width: 100%; border-collapse: collapse; font-size: 12px; margin-top: 8px; }
        .dataset-table th { background: #1a237e; padding: 6px 10px; text-align: left; color: #4fc3f7; }
        .dataset-table td { padding: 5px 10px; border-bottom: 1px solid #1a1a3a; color: #ccc; }
        .dataset-table tr:hover td { background: #1a1a3a; }
        .reward-bar { height: 8px; background: #1a1a3a; border-radius: 4px; margin-top: 6px; overflow: hidden; }
        .reward-fill { height: 100%; background: linear-gradient(90deg, #4fc3f7, #66bb6a); border-radius: 4px; transition: width 0.5s; }
        .history-item { padding: 6px 10px; margin: 3px 0; border-radius: 6px; font-size: 12px; display: flex; justify-content: space-between; }
        .history-ok { background: #0d2818; border-left: 3px solid #66bb6a; }
        .history-pen { background: #2d0d0d; border-left: 3px solid #ef5350; }
        .cols-list { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }
        .col-tag { background: #1a237e; color: #4fc3f7; padding: 3px 10px; border-radius: 12px; font-size: 11px; }
        #spinner { display: none; color: #ffa726; font-size: 13px; margin-left: 8px; }
    </style>
</head>
<body>
<h1>🤖 EDA OpenEnv Agent Dashboard</h1>
<p class="subtitle">Meta PyTorch OpenEnv Hackathon — Real-world RL environment for Exploratory Data Analysis</p>

<!-- Controls -->
<div class="row">
    <div class="box" style="flex: 2">
        <h3>⚙️ Controls</h3>
        <div style="display:flex; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:10px">
            <select id="taskSelect">
                <option value="">🎲 Random Task</option>
                <option value="detect_missing">🟢 detect_missing (easy)</option>
                <option value="find_correlation">🟡 find_correlation (medium)</option>
                <option value="generate_insight">🔴 generate_insight (hard)</option>
            </select>
            <button onclick="resetEnv()" class="btn-green">🔄 Reset</button>
            <button onclick="autoPlay()" class="btn-orange">⚡ Auto Play</button>
            <button onclick="stopAuto()" class="btn-gray">⏹ Stop</button>
            <span id="spinner">⏳ Running...</span>
        </div>
        <div style="margin-bottom:8px">
            <select id="actionSelect">
                <option value="clean_data">clean_data</option>
                <option value="eda">eda</option>
                <option value="feature_engineering">feature_engineering</option>
                <option value="train_model">train_model</option>
                <option value="missing">missing</option>
                <option value="correlation">correlation</option>
                <option value="insight">insight</option>
            </select>
            <button onclick="takeStep()" class="btn-blue" style="background:#4fc3f7">▶️ Step</button>
        </div>
    </div>

    <!-- Task Info -->
    <div class="box">
        <h3>🎯 Current Task</h3>
        <div id="taskBadge" class="task-badge easy">—</div>
        <p style="font-size:12px; color:#aaa; margin-top:8px" id="taskObjective">Reset to start a new episode</p>
    </div>

    <!-- Score -->
    <div class="box">
        <h3>🏆 Score</h3>
        <div class="row" style="gap:0; margin:0">
            <div class="metric">
                <div class="metric-val" id="totalReward">—</div>
                <div class="metric-label">Cumulative Reward</div>
            </div>
            <div class="metric">
                <div class="metric-val" id="stepCount">0</div>
                <div class="metric-label">Steps Taken</div>
            </div>
        </div>
        <div class="reward-bar"><div class="reward-fill" id="rewardBar" style="width:0%"></div></div>
    </div>
</div>

<!-- Pipeline Progress -->
<div class="box" style="margin-bottom:16px">
    <h3>🗺️ Pipeline Progress</h3>
    <div class="pipeline" id="pipeline">
        <div class="step-box step-next" id="pipe_clean_data">clean_data</div>
        <div class="arrow">→</div>
        <div class="step-box step-pending" id="pipe_eda">eda</div>
        <div class="arrow">→</div>
        <div class="step-box step-pending" id="pipe_feature_engineering">feature_engineering</div>
        <div class="arrow">→</div>
        <div class="step-box step-pending" id="pipe_train_model">train_model</div>
        <div class="arrow">→</div>
        <div class="step-box step-pending" id="pipe_task_action">task action</div>
    </div>
</div>

<!-- Main content -->
<div class="row">
    <!-- Dataset -->
    <div class="box" style="flex:2">
        <h3>📊 Dataset Preview</h3>
        <div id="colsList" class="cols-list"></div>
        <div style="overflow-x:auto; margin-top:10px">
            <table class="dataset-table" id="dataTable">
                <tr><td colspan="5" style="color:#555; text-align:center; padding:20px">Reset to load dataset</td></tr>
            </table>
        </div>
    </div>

    <!-- Step History -->
    <div class="box">
        <h3>📜 Step History</h3>
        <div id="historyList" style="max-height:220px; overflow-y:auto">
            <p style="color:#555; font-size:12px; text-align:center; padding:20px">No steps yet</p>
        </div>
    </div>
</div>

<!-- Log -->
<div class="box">
    <h3>📋 Log</h3>
    <div class="log" id="log">Waiting for reset...\n</div>
</div>

<script>
const PIPELINE = ['clean_data','eda','feature_engineering','train_model'];
const TASK_ACTIONS = {detect_missing:'missing', find_correlation:'correlation', generate_insight:'insight'};
let history = [];
let autoTimer = null;
let stepNum = 0;
let currentTask = '';
let totalReward = 0;

function log(msg, cls='') {
    const el = document.getElementById('log');
    const line = cls ? `<span class="${cls}">${msg}</span>` : msg;
    el.innerHTML += line + '\\n';
    el.scrollTop = el.scrollHeight;
}

function getCompleted() {
    return history.filter(h => !h.is_penalty).map(h => h.action);
}

function updatePipeline() {
    const completed = getCompleted();
    const nextIdx = PIPELINE.findIndex(s => !completed.includes(s));
    const pipelineDone = nextIdx === -1;

    PIPELINE.forEach((s, i) => {
        const el = document.getElementById('pipe_' + s);
        if (!el) return;
        el.className = 'step-box';
        if (completed.includes(s)) el.classList.add('step-done');
        else if (i === nextIdx) el.classList.add('step-next');
        else el.classList.add('step-pending');
    });

    const taskEl = document.getElementById('pipe_task_action');
    const taskAction = TASK_ACTIONS[currentTask] || 'task action';
    taskEl.textContent = taskAction;
    if (pipelineDone && completed.includes(taskAction)) {
        taskEl.className = 'step-box step-done';
    } else if (pipelineDone) {
        taskEl.className = 'step-box step-next';
    } else {
        taskEl.className = 'step-box step-pending';
    }

    // Auto-select next action
    if (!pipelineDone) {
        document.getElementById('actionSelect').value = PIPELINE[nextIdx];
    } else {
        document.getElementById('actionSelect').value = taskAction;
    }
}

function renderDataset(obs) {
    if (!obs || !obs.columns) return;

    // Columns
    const colsEl = document.getElementById('colsList');
    colsEl.innerHTML = obs.columns.map(c => `<span class="col-tag">${c}</span>`).join('');

    // Table
    const table = document.getElementById('dataTable');
    const headers = obs.columns.map(c => `<th>${c}</th>`).join('');
    const rows = (obs.dataset_head || []).map(row => {
        const cells = obs.columns.map(c => {
            const v = row[c];
            const display = v === null || v === undefined ? '<span style="color:#ef5350">NaN</span>' : v;
            return `<td>${display}</td>`;
        }).join('');
        return `<tr>${cells}</tr>`;
    }).join('');
    table.innerHTML = `<tr>${headers}</tr>${rows}`;
}

function updateStats(reward, done) {
    stepNum++;
    totalReward += reward;
    const display = totalReward.toFixed(4);
    const el = document.getElementById('totalReward');
    el.textContent = display;
    el.className = 'metric-val ' + (totalReward > 0 ? 'good' : 'bad');
    document.getElementById('stepCount').textContent = stepNum;
    // Bar: normalise to 0-100% assuming max ~5
    const pct = Math.min(100, Math.max(0, (totalReward / 3) * 100));
    document.getElementById('rewardBar').style.width = pct + '%';
}

function addHistoryItem(action, reward, is_penalty, feedback) {
    const list = document.getElementById('historyList');
    if (list.querySelector('p')) list.innerHTML = '';
    const cls = is_penalty ? 'history-pen' : 'history-ok';
    const icon = is_penalty ? '⚠️' : '✅';
    const item = document.createElement('div');
    item.className = 'history-item ' + cls;
    item.innerHTML = `<span>${icon} <b>${action}</b></span><span style="color:${is_penalty?'#ef5350':'#66bb6a'}">${reward.toFixed(4)}</span>`;
    list.appendChild(item);
    list.scrollTop = list.scrollHeight;
}

async function resetEnv() {
    stopAuto();
    history = []; stepNum = 0; totalReward = 0;
    document.getElementById('historyList').innerHTML = '<p style="color:#555; font-size:12px; text-align:center; padding:20px">No steps yet</p>';
    document.getElementById('totalReward').textContent = '—';
    document.getElementById('stepCount').textContent = '0';
    document.getElementById('rewardBar').style.width = '0%';
    document.getElementById('log').innerHTML = '';

    const taskName = document.getElementById('taskSelect').value;
    const body = taskName ? JSON.stringify({task_name: taskName}) : JSON.stringify({});

    log('🔄 Resetting environment...', 'info');
    try {
        const res = await fetch('/reset', {
            method: 'POST',
            headers: {'Content-Type':'application/json'},
            body: body
        });
        const data = await res.json();
        const obs = data.observation || data;
        currentTask = obs.task || '';

        // Task badge
        const diff = obs.difficulty || 'easy';
        const badge = document.getElementById('taskBadge');
        badge.textContent = (diff === 'easy' ? '🟢' : diff === 'medium' ? '🟡' : '🔴') + ' ' + (obs.task || '—');
        badge.className = 'task-badge ' + diff;
        document.getElementById('taskObjective').textContent = obs.objective || '';

        renderDataset(obs);
        updatePipeline();
        log(`✅ Reset done! Task: ${obs.task} | Difficulty: ${obs.difficulty}`, 'success');
    } catch(e) {
        log('❌ Reset failed: ' + e, 'error');
    }
}

async function takeStep(autoAction) {
    const action = autoAction || document.getElementById('actionSelect').value;
    document.getElementById('spinner').style.display = 'inline';
    try {
        const res = await fetch('/step', {
            method: 'POST',
            headers: {'Content-Type':'application/json'},
            body: JSON.stringify({action: {action_type: action}})
        });
        const data = await res.json();
        const obs = data.observation || data;
        const reward = data.reward ?? obs.reward ?? 0;
        const done = data.done ?? obs.done ?? false;

        // Detect penalty (negative or small reward with wrong order)
        const is_penalty = reward < 0.1 && action !== TASK_ACTIONS[currentTask] && !PIPELINE.includes(action);

        history.push({action, reward, is_penalty});
        addHistoryItem(action, reward, is_penalty, '');
        updateStats(reward, done);
        renderDataset(obs);
        updatePipeline();

        const icon = done ? '🏁' : (reward >= 0.5 ? '✅' : '⚠️');
        log(`${icon} Step ${stepNum}: ${action} → reward=${reward.toFixed(4)} done=${done}`, reward < 0.1 ? 'warn' : 'success');

        if (done) {
            log(`🏆 Episode complete! Total reward: ${totalReward.toFixed(4)}`, 'success');
            stopAuto();
        }
    } catch(e) {
        log('❌ Step failed: ' + e, 'error');
    }
    document.getElementById('spinner').style.display = 'none';
}

function getNextAction() {
    const completed = getCompleted();
    const nextPipe = PIPELINE.find(s => !completed.includes(s));
    if (nextPipe) return nextPipe;
    return TASK_ACTIONS[currentTask] || 'missing';
}

function autoPlay() {
    if (autoTimer) return;
    log('⚡ Auto-play started...', 'info');
    autoTimer = setInterval(() => takeStep(getNextAction()), 1200);
}

function stopAuto() {
    if (autoTimer) { clearInterval(autoTimer); autoTimer = null; log('⏹ Stopped.', 'warn'); }
}

window.onload = () => resetEnv();
</script>
</body>
</html>"""


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard():
    return HTMLResponse(content=DASHBOARD_HTML)


def main(host: str = "0.0.0.0", port: int = 8000):
    import uvicorn
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
    # import argparse
    # parser = argparse.ArgumentParser()
    # parser.add_argument("--port", type=int, default=8000)
    # args = parser.parse_args()
    # main(port=args.port)
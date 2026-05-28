let pollTimer = null;

function setStatus(text, pct) {
  const progressText = document.getElementById('progressText');
  const progressPct = document.getElementById('progressPct');
  const barFill = document.getElementById('barFill');

  progressText.textContent = text;
  if (typeof pct === 'number') {
    progressPct.textContent = `${pct}%`;
    barFill.style.width = `${Math.max(0, Math.min(100, pct))}%`;
  } else {
    progressPct.textContent = '';
    barFill.style.width = '0%';
  }
}

async function postGenerate(prompt, style) {
  const res = await fetch('/generate', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ prompt, style })
  });

  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`Generate failed: ${res.status} ${txt}`);
  }

  return res.json();
}

async function getProgress(jobId) {
  const res = await fetch(`/progress/${jobId}`);
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`Progress failed: ${res.status} ${txt}`);
  }
  return res.json();
}

function stopPolling() {
  if (pollTimer) {
    clearInterval(pollTimer);
    pollTimer = null;
  }
}

function startPolling(jobId) {
  stopPolling();

  pollTimer = setInterval(async () => {
    try {
      const p = await getProgress(jobId);
      if (p.status === 'error') {
        stopPolling();
        setStatus(`Error: ${p.error || 'unknown error'}`, 100);
        document.getElementById('generateBtn').disabled = false;
        return;
      }

      setStatus(p.step || p.status, p.percent);

      if (p.status === 'done') {
        stopPolling();
        const link = document.getElementById('downloadLink');
        link.href = p.download_url;
        link.classList.remove('hidden');
        document.getElementById('generateBtn').disabled = false;
      }
    } catch (e) {
      stopPolling();
      setStatus(`Error: ${e.message}`, 100);
      document.getElementById('generateBtn').disabled = false;
    }
  }, 2000);
}

document.getElementById('generateBtn').addEventListener('click', async () => {
  const prompt = document.getElementById('prompt').value.trim();
  const style = document.getElementById('style').value;
  const link = document.getElementById('downloadLink');

  link.classList.add('hidden');
  link.href = '#';

  if (!prompt) {
    setStatus('Please enter a prompt.', 0);
    return;
  }

  setStatus('Submitting job...', 1);
  document.getElementById('generateBtn').disabled = true;

  try {
    const data = await postGenerate(prompt, style);
    setStatus('Job started. Preparing...', 2);
    startPolling(data.job_id);
  } catch (e) {
    setStatus(`Error: ${e.message}`, 100);
    document.getElementById('generateBtn').disabled = false;
  }
});

setStatus('Idle.', 0);

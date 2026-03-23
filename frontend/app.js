const form = document.getElementById('loanForm');
const resultEl = document.getElementById('result');
const resultContent = document.getElementById('resultContent');
const errorEl = document.getElementById('error');
const submitBtn = document.getElementById('submitBtn');

// Use same origin (works in Docker and local - API is always on same host as page)
const API_BASE = window.location.origin || 'http://localhost:8000';

form.addEventListener('submit', async (e) => {
  e.preventDefault();

  resultEl.classList.add('hidden');
  errorEl.classList.add('hidden');

  const payload = {
    age: parseInt(form.age.value, 10),
    gender: form.gender.value,
    occupation: form.occupation.value,
    education_level: form.education_level.value,
    marital_status: form.marital_status.value,
    income: parseFloat(form.income.value, 10),
    credit_score: parseInt(form.credit_score.value, 10),
  };

  submitBtn.disabled = true;
  submitBtn.textContent = 'Predicting...';

  try {
    const res = await fetch(`${API_BASE}/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });

    const contentType = res.headers.get('content-type') || '';
    const data = contentType.includes('application/json')
      ? await res.json()
      : { detail: await res.text() };

    if (!res.ok) {
      throw new Error(data.detail || JSON.stringify(data));
    }

    const isApproved = data.loan_status === 'Approved';
    resultContent.innerHTML = `
      <div class="${isApproved ? 'result-approved' : 'result-denied'}">
        ${data.loan_status}
      </div>
      <div class="result-probability">
        Confidence: ${(data.probability * 100).toFixed(1)}%
      </div>
    `;
    resultEl.classList.remove('hidden');
  } catch (err) {
    const msg = err.message || 'Failed to connect. Start backend: uvicorn backend.app:app --port 8000';
    errorEl.textContent = msg.replace(/^Unexpected token.*$/,
      'Backend returned HTML instead of JSON. Use http://localhost:8000 to access the app.');
    errorEl.classList.remove('hidden');
  } finally {
    submitBtn.disabled = false;
    submitBtn.textContent = 'Check Eligibility';
  }
});

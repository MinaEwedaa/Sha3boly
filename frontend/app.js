const fileInput = document.getElementById("fileInput");
const dropzone = document.getElementById("dropzone");
const fileLabel = document.getElementById("fileLabel");
const jobForm = document.getElementById("jobForm");
const submitBtn = document.getElementById("submitBtn");
const targetScoreInput = document.getElementById("targetScore");
const fakespotOnlyInput = document.getElementById("fakespotOnly");

const statusCard = document.getElementById("statusCard");
const statusText = document.getElementById("statusText");
const logBox = document.getElementById("logBox");

const resultCard = document.getElementById("resultCard");
const downloadBtn = document.getElementById("downloadBtn");

const API_BASE = "https://cricket-witnesses-seven-uri.trycloudflare.com";

let selectedFile = null;

function setFile(file) {
  if (!file || !file.name.toLowerCase().endsWith(".docx")) {
    alert("Please select a .docx file.");
    return;
  }
  selectedFile = file;
  fileLabel.textContent = `${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
  submitBtn.disabled = false;
}

fileInput.addEventListener("change", () => setFile(fileInput.files[0]));
dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("dragover");
});
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  if (e.dataTransfer.files.length) setFile(e.dataTransfer.files[0]);
});

async function pollJob(jobId) {
  while (true) {
    const res = await fetch(`${API_BASE}/api/jobs/${jobId}`);
    if (!res.ok) throw new Error(`Status check failed (${res.status})`);
    const data = await res.json();

    statusText.textContent = data.status;
    logBox.textContent = (data.logs || []).join("\n") || "Processing...";
    logBox.scrollTop = logBox.scrollHeight;

    if (data.status === "completed") {
      renderResult(data);
      return;
    }
    if (data.status === "failed") {
      throw new Error(data.error || "Job failed");
    }
    await new Promise((r) => setTimeout(r, 2000));
  }
}

function renderResult(data) {
  const r = data.result;
  document.getElementById("beforeFakespot").textContent = `${r.before.body_fakespot.toFixed(2)}%`;
  document.getElementById("afterFakespot").textContent = `${r.after.body_fakespot.toFixed(2)}%`;
  document.getElementById("beforeChatgpt").textContent = `${r.before.body_chatgpt.toFixed(2)}%`;
  document.getElementById("afterChatgpt").textContent = `${r.after.body_chatgpt.toFixed(2)}%`;

  document.getElementById("cacheMeta").textContent = `${r.cache_hits} hits / ${r.cache_misses} misses`;
  document.getElementById("rewrittenMeta").textContent = `${r.rewritten_count} paragraphs`;
  const u = r.api_usage;
  document.getElementById("usageMeta").textContent = `${u.api_calls} calls (${u.input_tokens} in / ${u.output_tokens} out)`;

  if (data.download_ready) {
    downloadBtn.href = `${API_BASE}/api/jobs/${data.job_id}/download`;
    downloadBtn.classList.remove("hidden");
  } else {
    downloadBtn.classList.add("hidden");
  }
  resultCard.classList.remove("hidden");
}

jobForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!selectedFile) return;

  const mode = document.querySelector('input[name="mode"]:checked').value;
  const form = new FormData();
  form.append("file", selectedFile);
  form.append("mode", mode);
  form.append("target_score", targetScoreInput.value || "18");
  form.append("fakespot_only", fakespotOnlyInput.checked ? "true" : "false");

  submitBtn.disabled = true;
  resultCard.classList.add("hidden");
  statusCard.classList.remove("hidden");
  statusText.textContent = "uploading...";
  logBox.textContent = "";

  try {
    const res = await fetch(`${API_BASE}/api/jobs`, { method: "POST", body: form });
    const payload = await res.json();
    if (!res.ok) throw new Error(payload.detail || `Upload failed (${res.status})`);
    await pollJob(payload.job_id);
  } catch (err) {
    statusText.textContent = "error";
    logBox.textContent = err.message;
  } finally {
    submitBtn.disabled = false;
  }
});

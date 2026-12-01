const form = document.getElementById("upload-form");
const audioInput = document.getElementById("audio-input");
const playerContainer = document.getElementById("player-container");
const audioPlayer = document.getElementById("audio-player");
const submitBtn = document.getElementById("submit-btn");
const statusEl = document.getElementById("status");
const resultEl = document.getElementById("result");
const verdictEl = document.getElementById("verdict");
const detailsEl = document.getElementById("details");
const spectrogramEl = document.getElementById("spectrogram");

let currentObjectUrl = null;

audioInput.addEventListener("change", () => {
  const file = audioInput.files[0];
  if (currentObjectUrl) {
    URL.revokeObjectURL(currentObjectUrl);
    currentObjectUrl = null;
  }

  if (!file) {
    playerContainer.style.display = "none";
    audioPlayer.removeAttribute("src");
    return;
  }

  currentObjectUrl = URL.createObjectURL(file);
  audioPlayer.src = currentObjectUrl;
  playerContainer.style.display = "block";
  resultEl.style.display = "none";
  statusEl.textContent = "";
  statusEl.className = "";
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = audioInput.files[0];
  if (!file) {
    statusEl.textContent = "Selecione um arquivo de áudio primeiro.";
    statusEl.className = "error";
    return;
  }

  submitBtn.disabled = true;
  statusEl.textContent = "Analisando áudio e gerando espectrograma...";
  statusEl.className = "";
  resultEl.style.display = "none";

  const formData = new FormData();
  formData.append("audio", file);

  try {
    const response = await fetch("/api/analyze", {
      method: "POST",
      body: formData,
    });
    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.error || "Erro ao processar áudio.");
    }

    verdictEl.textContent = data.is_real
      ? "Resultado: Áudio REAL (Bona-fide)"
      : "Resultado: Áudio DEEPFAKE (Spoof)";
    verdictEl.className = `verdict ${data.is_real ? "real" : "deepfake"}`;

    const realPct = (data.prob_real * 100).toFixed(2);
    const fakePct = (data.prob_fake * 100).toFixed(2);
    detailsEl.textContent =
      `Modelo: ${data.model} | ` +
      `Prob. Real: ${realPct}% | Prob. Deepfake: ${fakePct}% | ` +
      `Duração: ${data.duration_sec}s (taxa original: ${data.original_sample_rate} Hz)`;

    spectrogramEl.src = data.spectrogram;
    resultEl.style.display = "block";
    statusEl.textContent = "";
  } catch (err) {
    statusEl.textContent = `Erro: ${err.message}`;
    statusEl.className = "error";
  } finally {
    submitBtn.disabled = false;
  }
});

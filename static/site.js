const byId = (id) => document.getElementById(id);
const form = byId("upload-form");
const photo = byId("photo");
const drop = byId("drop-zone");
const run = byId("run");
const empty = byId("result-empty");
const results = byId("results");
const heatmapToggle = byId("heatmap-toggle");

let candidate = null;
let previewUrl = null;
let currentResult = null;
let operation = 0;
let request = null;

function showError(message) {
  const element = byId("error");
  element.textContent = message;
  element.hidden = !message;
}

function showEmpty(message, hint = "") {
  results.hidden = true;
  empty.hidden = false;
  byId("result-message").textContent = message;
  byId("result-hint").textContent = hint;
}

function choose(file, name = file.name) {
  ++operation;
  request?.abort();
  candidate = null;
  run.disabled = true;
  showError("");
  showEmpty("Your results will appear here", "Select Analyze leaf to run the model.");
  if (previewUrl) {
    URL.revokeObjectURL(previewUrl);
    previewUrl = null;
  }
  byId("preview").hidden = true;
  byId("preview").removeAttribute("src");
  byId("upload-prompt").hidden = false;
  byId("chosen-name").hidden = true;
  byId("choose-label").textContent = "Choose photo";
  if (file.size > 8 * 1024 * 1024) {
    showError("Choose an image under 8 MB.");
    return false;
  }
  if (file.type && !["image/jpeg", "image/png", "image/webp"].includes(file.type)) {
    showError("Choose a JPG, PNG, or WebP photo.");
    return false;
  }
  candidate = file;
  previewUrl = URL.createObjectURL(file);
  byId("preview").src = previewUrl;
  byId("preview").hidden = false;
  byId("upload-prompt").hidden = true;
  byId("chosen-name").hidden = false;
  byId("chosen-name").textContent = name;
  byId("choose-label").textContent = "Change photo";
  run.disabled = false;
  return true;
}

function showImage() {
  const showHeatmap = heatmapToggle.checked && currentResult.heatmap;
  byId("result-image").src = showHeatmap ? currentResult.heatmap : currentResult.original;
  byId("result-image").alt = showHeatmap ? "Leaf photo with Grad-CAM heatmap" : "Original leaf photo";
}

const percentFormat = new Intl.NumberFormat(undefined, {
  style: "percent", maximumFractionDigits: 1,
});
const percent = (score) => score >= 0.9995
  ? ">" + percentFormat.format(0.999)
  : percentFormat.format(score);

function showResult(result) {
  currentResult = result;
  const pill = byId("status");
  pill.className = "status-pill " + result.status;
  pill.textContent = {healthy: "Healthy match", flagged: "Possible condition", uncertain: "Low confidence"}[result.status];
  byId("condition").textContent = result.condition;
  byId("crop").textContent = result.crop;
  byId("confidence").textContent = percent(result.confidence);
  byId("confidence-bar").value = result.confidence;
  heatmapToggle.checked = Boolean(result.heatmap);
  heatmapToggle.disabled = !result.heatmap;
  byId("heatmap-caption").textContent = result.heatmap
    ? "Warmer areas contributed more to this prediction."
    : "The selected class produced no positive activation.";
  showImage();
  byId("recommendation").textContent = result.recommendation;
  const alternatives = byId("alternatives");
  alternatives.replaceChildren(...result.alternatives.map(({crop, condition, confidence}) => {
    const item = document.createElement("li");
    item.textContent = `${crop} · ${condition} (${percent(confidence)})`;
    return item;
  }));
  byId("latency").textContent = `Analysis time · ${result.latency_ms} ms`;
  empty.hidden = true;
  results.hidden = false;
  const panel = byId("result-panel");
  if (window.matchMedia("(max-width: 730px)").matches && panel.getBoundingClientRect().top > window.innerHeight / 2) {
    panel.scrollIntoView({behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "instant" : "smooth"});
  }
}

async function analyze() {
  if (!candidate) return;
  const id = ++operation;
  request?.abort();
  request = new AbortController();
  run.disabled = true;
  showError("");
  showEmpty("Analyzing your leaf…");
  const body = new FormData();
  body.append("image", candidate);
  try {
    const response = await fetch(form.dataset.endpoint, {method: "POST", body, signal: request.signal});
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Analysis failed. Try again.");
    if (id === operation) showResult(result);
  } catch (error) {
    if (id === operation) {
      showError(error instanceof SyntaxError ? "The server could not analyze this photo. Try again." : error.message);
      showEmpty("Analysis could not finish", "Choose another photo or try again.");
    }
  } finally {
    if (id === operation) run.disabled = false;
  }
}

photo.addEventListener("change", () => {
  if (photo.files[0]) choose(photo.files[0]);
  photo.value = "";
});
for (const eventName of ["dragenter", "dragover"]) {
  drop.addEventListener(eventName, (event) => {
    event.preventDefault();
    drop.classList.add("is-over");
  });
}
drop.addEventListener("dragleave", (event) => {
  if (!drop.contains(event.relatedTarget)) drop.classList.remove("is-over");
});
drop.addEventListener("drop", (event) => {
  event.preventDefault();
  drop.classList.remove("is-over");
  if (event.dataTransfer.files[0]) choose(event.dataTransfer.files[0]);
});
form.addEventListener("submit", (event) => {
  event.preventDefault();
  analyze();
});
heatmapToggle.addEventListener("change", showImage);
document.querySelectorAll(".sample").forEach((button) => {
  button.addEventListener("click", async () => {
    const id = ++operation;
    request?.abort();
    run.disabled = true;
    showError("");
    showEmpty("Loading sample…");
    try {
      const response = await fetch(button.dataset.url);
      if (!response.ok) throw new Error("This sample could not be loaded.");
      const image = await response.blob();
      if (id !== operation) return;
      if (choose(new File([image], button.dataset.name + ".jpg", {type: image.type}), button.dataset.name + " sample")) {
        analyze();
      }
    } catch (error) {
      if (id === operation) {
        showError(error.message);
        showEmpty("Your results will appear here");
        run.disabled = !candidate;
      }
    }
  });
});
document.querySelector('a[href="#guide"]').addEventListener("click", () => { byId("guide").open = true; });

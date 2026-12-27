const el = id => document.getElementById(id);
let selected = null, photoUrl = null, resultUrl = null, scannedBlob = null;
let originalBlob = null, filterVersion = 0, filterCache = {};
const filterButtons = [...document.querySelectorAll("[data-filter]")];

function selectFilter(mode) {
  for (const button of filterButtons) button.setAttribute("aria-pressed", String(button.dataset.filter === mode));
}

function displayResult(blob) {
  if (resultUrl) URL.revokeObjectURL(resultUrl);
  scannedBlob = blob;
  resultUrl = URL.createObjectURL(blob);
  el("output").src = resultUrl;
  el("download").href = resultUrl;
}

function resetFilters() {
  filterVersion++;
  originalBlob = null;
  filterCache = {};
  selectFilter("color");
  for (const button of filterButtons) button.disabled = false;
  el("filterStatus").textContent = "";
}

for (const button of filterButtons) {
  button.onclick = async () => {
    const mode = button.dataset.filter;
    if (!originalBlob) return;
    const version = ++filterVersion;
    for (const item of filterButtons) item.disabled = true;
    el("filterStatus").textContent = "Filtre hazırlanıyor…";
    try {
      let blob = mode === "color" ? originalBlob : filterCache[mode];
      if (!blob) {
        const response = await fetch("/filter", {
          method: "POST",
          headers: {"X-Scanner-Request": "1", "X-Document-Filter": mode, "Content-Type": "application/octet-stream"},
          body: originalBlob
        });
        if (!response.ok) throw new Error("Filtre uygulanamadı.");
        blob = await response.blob();
      }
      if (version !== filterVersion) return;
      filterCache[mode] = blob;
      displayResult(blob);
      selectFilter(mode);
      el("filterStatus").textContent = "";
      el("pdfStatus").textContent = "";
    } catch (error) {
      if (version === filterVersion) el("filterStatus").textContent = error.message;
    } finally {
      if (version === filterVersion) for (const item of filterButtons) item.disabled = false;
    }
  };
}

el("camera").onclick = () => el("cameraFile").click();
el("gallery").onclick = () => el("galleryFile").click();
function setPhoto(file) {
  if (!file) return;
  if (file.size > 24 * 1024 * 1024) {
    el("status").textContent = "Fotoğraf en fazla 24 MB olabilir.";
    return;
  }
  selected = file;
  scannedBlob = null;
  resetFilters();
  if (photoUrl) URL.revokeObjectURL(photoUrl);
  photoUrl = URL.createObjectURL(file);
  el("photo").src = photoUrl;
  el("photo").hidden = false;
  el("placeholder").hidden = true;
  document.querySelector(".frame").hidden = true;
  el("result").hidden = true;
  el("scan").disabled = false;
  el("status").textContent = "Fotoğraf hazır. Taramayı başlatabilirsin.";
}
for (const id of ["cameraFile", "galleryFile"]) {
  el(id).onchange = event => {
    const file = event.target.files[0];
    setPhoto(file);
    event.target.value = "";
  };
}
el("scan").onclick = async () => {
  if (!selected) return;
  for (const id of ["scan", "camera", "gallery"]) el(id).disabled = true;
  el("result").hidden = true;
  scannedBlob = null;
  resetFilters();
  el("status").textContent = "Belge köşeleri bulunuyor ve görüntü düzeltiliyor…";
  try {
    const response = await fetch("/scan", {
      method: "POST", headers: {"X-Scanner-Request": "1", "Content-Type": "application/octet-stream"},
      body: selected
    });
    if (!response.ok) {
      const error = await response.json();
      throw new Error(error.error || "Tarama başarısız.");
    }
    originalBlob = await response.blob();
    displayResult(originalBlob);
    el("result").hidden = false;
    el("pdfStatus").textContent = "";
    const rotation = Number(response.headers.get("X-Document-Rotation") || 0);
    el("status").textContent = rotation ? "Tarama tamamlandı, yazı yönüne göre otomatik döndürüldü." : "Tarama tamamlandı.";
    el("result").scrollIntoView({behavior: "smooth", block: "start"});
  } catch (error) {
    el("status").textContent = error.message || "Bağlantı kesildi. USB bağlantısını kontrol et.";
  } finally {
    for (const id of ["scan", "camera", "gallery"]) el(id).disabled = false;
  }
};

el("pdf").onclick = async () => {
  if (!scannedBlob) return;
  el("pdf").disabled = true;
  el("pdfStatus").textContent = "PDF hazırlanıyor…";
  try {
    const response = await fetch("/pdf", {
      method: "POST", headers: {"X-Scanner-Request": "1", "Content-Type": "application/octet-stream"},
      body: scannedBlob
    });
    if (!response.ok) {
      const error = await response.json();
      throw new Error(error.error || "PDF oluşturulamadı.");
    }
    const url = URL.createObjectURL(await response.blob());
    const link = document.createElement("a");
    link.href = url;
    link.download = "taranan-belge.pdf";
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 60000);
    el("pdfStatus").textContent = "PDF indirme işlemi başlatıldı.";
  } catch (error) {
    el("pdfStatus").textContent = error.message || "PDF oluşturulamadı.";
  } finally {
    el("pdf").disabled = false;
  }
};

const el = id => document.getElementById(id);
let selected = null, photoUrl = null, resultUrl = null, scannedBlob = null;

el("camera").onclick = () => el("cameraFile").click();
el("gallery").onclick = () => el("galleryFile").click();
for (const id of ["cameraFile", "galleryFile"]) {
  el(id).onchange = event => {
    const file = event.target.files[0];
    if (!file) return;
    if (file.size > 24 * 1024 * 1024) {
      el("status").textContent = "Fotoğraf en fazla 24 MB olabilir.";
      event.target.value = "";
      return;
    }
    selected = file;
    scannedBlob = null;
    if (photoUrl) URL.revokeObjectURL(photoUrl);
    photoUrl = URL.createObjectURL(file);
    el("photo").src = photoUrl;
    el("photo").hidden = false;
    el("placeholder").hidden = true;
    document.querySelector(".frame").hidden = true;
    el("result").hidden = true;
    el("scan").disabled = false;
    el("status").textContent = "Fotoğraf hazır. Taramayı başlatabilirsin.";
    event.target.value = "";
  };
}
el("scan").onclick = async () => {
  if (!selected) return;
  for (const id of ["scan", "camera", "gallery"]) el(id).disabled = true;
  el("result").hidden = true;
  scannedBlob = null;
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
    if (resultUrl) URL.revokeObjectURL(resultUrl);
    scannedBlob = await response.blob();
    resultUrl = URL.createObjectURL(scannedBlob);
    el("output").src = resultUrl;
    el("download").href = resultUrl;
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

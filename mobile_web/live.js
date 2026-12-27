let liveStream = null, liveSession = 0;
const video = el("video"), overlay = el("overlay");
const frameCanvas = document.createElement("canvas");

function canvasBlob(canvas, quality = 0.9) {
  return new Promise((resolve, reject) => canvas.toBlob(
    blob => blob ? resolve(blob) : reject(new Error("Görüntü alınamadı.")),
    "image/jpeg", quality));
}

function closeLive() {
  liveSession++;
  if (liveStream) liveStream.getTracks().forEach(track => track.stop());
  liveStream = null;
  video.srcObject = null;
  el("live").hidden = true;
  overlay.getContext("2d").clearRect(0, 0, overlay.width, overlay.height);
}

function drawOutline(points, sharp) {
  const ctx = overlay.getContext("2d");
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  if (!points.length) return;
  ctx.beginPath();
  points.forEach(([x, y], i) => {
    const method = i ? "lineTo" : "moveTo";
    ctx[method](x * overlay.width, y * overlay.height);
  });
  ctx.closePath();
  ctx.strokeStyle = sharp ? "#43f3ad" : "#ffbf4b";
  ctx.lineWidth = Math.max(3, overlay.width / 180);
  ctx.stroke();
}

async function watchLive(session) {
  let previous = null, stable = 0;
  while (session === liveSession && liveStream) {
    try {
      if (!video.videoWidth || video.readyState < 2) {
        await new Promise(resolve => setTimeout(resolve, 200));
        continue;
      }
      const scale = Math.min(1, 800 / Math.max(video.videoWidth, video.videoHeight));
      frameCanvas.width = Math.round(video.videoWidth * scale);
      frameCanvas.height = Math.round(video.videoHeight * scale);
      overlay.width = frameCanvas.width;
      overlay.height = frameCanvas.height;
      frameCanvas.getContext("2d").drawImage(video, 0, 0, frameCanvas.width, frameCanvas.height);
      const frame = await canvasBlob(frameCanvas, 0.78);
      const response = await fetch("/detect", {
        method: "POST", headers: {"X-Scanner-Request": "1", "Content-Type": "application/octet-stream"},
        body: frame
      });
      if (!response.ok) throw new Error("Canlı tespit başarısız.");
      const detection = await response.json();
      if (session !== liveSession) return;
      drawOutline(detection.points, detection.sharp);
      if (detection.found && detection.sharp) {
        const movement = previous ? detection.points.reduce((sum, p, i) =>
          sum + Math.hypot(p[0] - previous[i][0], p[1] - previous[i][1]), 0) / 4 : 1;
        stable = movement < 0.025 ? stable + 1 : 0;
        previous = detection.points;
        el("liveStatus").textContent = stable ? "Belge sabit, otomatik çekiliyor…" : "Belge bulundu, telefonu sabit tut.";
        if (stable >= 2) {
          const full = document.createElement("canvas");
          full.width = video.videoWidth;
          full.height = video.videoHeight;
          full.getContext("2d").drawImage(video, 0, 0);
          const photo = await canvasBlob(full, 0.94);
          if (session !== liveSession) return;
          closeLive();
          setPhoto(photo);
          el("scan").click();
          return;
        }
      } else {
        stable = 0;
        previous = null;
        el("liveStatus").textContent = detection.found
          ? "Görüntü bulanık. Netlik için telefonu sabit tut ve ışığı artır."
          : "Belgenin tamamını kameraya göster.";
      }
    } catch (error) {
      if (session !== liveSession) return;
      stable = 0;
      previous = null;
      el("liveStatus").textContent = "Bağlantı bekleniyor. USB bağlantısını kontrol et.";
    }
    await new Promise(resolve => setTimeout(resolve, 550));
  }
}

el("camera").onclick = async () => {
  const session = ++liveSession;
  el("live").hidden = false;
  el("fallbackCamera").hidden = true;
  el("liveStatus").textContent = "Kamera açılıyor…";
  try {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error("Kamera desteği yok.");
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: false, video: {facingMode: {ideal: "environment"}, width: {ideal: 1920}, height: {ideal: 1080}}
    });
    if (session !== liveSession) {
      stream.getTracks().forEach(track => track.stop());
      return;
    }
    liveStream = stream;
    const track = stream.getVideoTracks()[0];
    if (track.getCapabilities?.().focusMode?.includes("continuous")) {
      try { await track.applyConstraints({advanced: [{focusMode: "continuous"}]}); } catch (_) {}
    }
    video.srcObject = stream;
    await video.play();
    if (session === liveSession) watchLive(session);
  } catch (error) {
    if (session !== liveSession) return;
    if (liveStream) liveStream.getTracks().forEach(track => track.stop());
    liveStream = null;
    el("liveStatus").textContent = "Kamera açılamadı. Chrome kamera iznini kontrol et veya telefon kamerasını kullan.";
    el("fallbackCamera").hidden = false;
  }
};
el("closeLive").onclick = closeLive;
el("fallbackCamera").onclick = () => {
  closeLive();
  el("cameraFile").click();
};
document.addEventListener("visibilitychange", () => {
  if (document.hidden && liveStream) closeLive();
});

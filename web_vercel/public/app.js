(() => {
  const INPUT_SIZE = 416;
  const IOU_THRESHOLD = 0.45;
  const AGNOSTIC_IOU_THRESHOLD = 0.80;
  const PALETTE = [
    "#00d7ff",
    "#32dc5a",
    "#ffa52d",
    "#eb5fd7",
    "#557dff",
    "#facc15",
    "#fb7185",
  ];

  let session = null;
  let inputName = "images";
  let classNames = [];
  let webcamStream = null;
  let webcamRunning = false;
  let busy = false;
  let loadedImage = null;

  const prepCanvas = document.createElement("canvas");
  prepCanvas.width = INPUT_SIZE;
  prepCanvas.height = INPUT_SIZE;
  const prepCtx = prepCanvas.getContext("2d", { willReadFrequently: true });
  const inputBuffer = new Float32Array(3 * INPUT_SIZE * INPUT_SIZE);

  const statusEl = document.getElementById("model-status");
  const videoEl = document.getElementById("webcam-video");
  const webcamPlaceholder = document.getElementById("webcam-placeholder");
  const rtCanvas = document.getElementById("rt-canvas");
  const rtCtx = rtCanvas.getContext("2d");
  const rtFpsEl = document.getElementById("rt-fps");
  const rtJsonEl = document.getElementById("rt-json");
  const rtConfEl = document.getElementById("rt-conf");
  const rtConfValEl = document.getElementById("rt-conf-val");
  const btnStartCam = document.getElementById("btn-start-cam");
  const btnStopCam = document.getElementById("btn-stop-cam");

  const imgInput = document.getElementById("img-input");
  const imgPreview = document.getElementById("img-preview");
  const imgPlaceholder = document.getElementById("img-placeholder");
  const imgCanvas = document.getElementById("img-canvas");
  const imgCtx = imgCanvas.getContext("2d");
  const imgMsEl = document.getElementById("img-ms");
  const imgJsonEl = document.getElementById("img-json");
  const imgConfEl = document.getElementById("img-conf");
  const imgConfValEl = document.getElementById("img-conf-val");
  const btnRunImg = document.getElementById("btn-run-img");

  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });

  rtConfEl.addEventListener("input", () => {
    rtConfValEl.textContent = Number(rtConfEl.value).toFixed(2);
  });
  imgConfEl.addEventListener("input", () => {
    imgConfValEl.textContent = Number(imgConfEl.value).toFixed(2);
    if (loadedImage && session) runImageInference();
  });

  async function initModel() {
    try {
      if (window.ort && ort.env && ort.env.wasm) {
        ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
      }
      const clsResp = await fetch("./models/ntbr1_classes.json");
      classNames = await clsResp.json();

      statusEl.textContent = "Đang nạp NTbr1 ONNX (WebGPU/WASM)...";
      try {
        session = await ort.InferenceSession.create("./models/ntbr1_416.onnx", {
          executionProviders: ["webgpu", "wasm"],
          graphOptimizationLevel: "all",
        });
      } catch (_webgpuErr) {
        session = await ort.InferenceSession.create("./models/ntbr1_416.onnx", {
          executionProviders: ["wasm"],
          graphOptimizationLevel: "all",
        });
      }
      inputName = session.inputNames[0] || "images";
      statusEl.textContent = "NTbr1 sẵn sàng (Epoch 18 · 80 lớp COCO)";
      statusEl.classList.add("ready");
      if (loadedImage) btnRunImg.disabled = false;
    } catch (err) {
      statusEl.textContent = `Lỗi nạp model: ${err.message || err}`;
      statusEl.classList.add("error");
      console.error(err);
    }
  }

  function letterboxToTensor(source, srcW, srcH) {
    const scale = Math.min(INPUT_SIZE / srcW, INPUT_SIZE / srcH);
    const newW = Math.max(1, Math.round(srcW * scale));
    const newH = Math.max(1, Math.round(srcH * scale));
    const padX = Math.floor((INPUT_SIZE - newW) / 2);
    const padY = Math.floor((INPUT_SIZE - newH) / 2);

    prepCtx.fillStyle = "rgb(114, 114, 114)";
    prepCtx.fillRect(0, 0, INPUT_SIZE, INPUT_SIZE);
    prepCtx.drawImage(source, 0, 0, srcW, srcH, padX, padY, newW, newH);

    const { data } = prepCtx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE);
    const plane = INPUT_SIZE * INPUT_SIZE;
    for (let i = 0; i < plane; i++) {
      const p = i * 4;
      inputBuffer[i] = data[p] / 255.0;
      inputBuffer[plane + i] = data[p + 1] / 255.0;
      inputBuffer[2 * plane + i] = data[p + 2] / 255.0;
    }

    return {
      tensor: new ort.Tensor("float32", inputBuffer, [1, 3, INPUT_SIZE, INPUT_SIZE]),
      scale,
      padX,
      padY,
    };
  }

  function iou(a, b) {
    const ix1 = Math.max(a.bbox[0], b.bbox[0]);
    const iy1 = Math.max(a.bbox[1], b.bbox[1]);
    const ix2 = Math.min(a.bbox[2], b.bbox[2]);
    const iy2 = Math.min(a.bbox[3], b.bbox[3]);
    const iw = Math.max(0, ix2 - ix1);
    const ih = Math.max(0, iy2 - iy1);
    const inter = iw * ih;
    const areaA = Math.max(0, a.bbox[2] - a.bbox[0]) * Math.max(0, a.bbox[3] - a.bbox[1]);
    const areaB = Math.max(0, b.bbox[2] - b.bbox[0]) * Math.max(0, b.bbox[3] - b.bbox[1]);
    const union = areaA + areaB - inter;
    return union > 0 ? inter / union : 0;
  }

  function nms(dets, iouThr, classAware) {
    dets.sort((a, b) => b.confidence - a.confidence);
    const kept = [];
    for (const cand of dets) {
      let suppress = false;
      for (const prev of kept) {
        if (classAware && prev.class_id !== cand.class_id) continue;
        if (iou(prev, cand) > iouThr) {
          suppress = true;
          break;
        }
      }
      if (!suppress) kept.push(cand);
    }
    return kept;
  }

  function decodeOutput(outputTensor, confThreshold, scale, padX, padY, origW, origH) {
    const dims = outputTensor.dims; // [1, 4 + C, N]
    const channels = dims[1];
    const numAnchors = dims[2];
    const numClasses = channels - 4;
    const data = outputTensor.data;
    const invScale = 1.0 / Math.max(scale, 1e-12);
    const candidates = [];

    for (let a = 0; a < numAnchors; a++) {
      let bestCls = -1;
      let bestScore = confThreshold;
      for (let c = 0; c < numClasses; c++) {
        const score = data[(4 + c) * numAnchors + a];
        if (score >= bestScore) {
          bestScore = score;
          bestCls = c;
        }
      }
      if (bestCls < 0) continue;

      const cx = data[0 * numAnchors + a];
      const cy = data[1 * numAnchors + a];
      const bw = data[2 * numAnchors + a];
      const bh = data[3 * numAnchors + a];

      const x1 = Math.max(0, Math.min(origW - 1, (cx - 0.5 * bw - padX) * invScale));
      const y1 = Math.max(0, Math.min(origH - 1, (cy - 0.5 * bh - padY) * invScale));
      const x2 = Math.max(0, Math.min(origW - 1, (cx + 0.5 * bw - padX) * invScale));
      const y2 = Math.max(0, Math.min(origH - 1, (cy + 0.5 * bh - padY) * invScale));
      if (x2 - x1 < 2 || y2 - y1 < 2) continue;

      candidates.push({
        class_id: bestCls,
        label: classNames[bestCls] || `class_${bestCls}`,
        confidence: Number(bestScore.toFixed(3)),
        bbox: [Number(x1.toFixed(1)), Number(y1.toFixed(1)), Number(x2.toFixed(1)), Number(y2.toFixed(1))],
      });
    }

    const stage1 = nms(candidates, IOU_THRESHOLD, true);
    return nms(stage1, AGNOSTIC_IOU_THRESHOLD, false);
  }

  function drawDetections(canvas, ctx, source, srcW, srcH, detections) {
    if (canvas.width !== srcW || canvas.height !== srcH) {
      canvas.width = srcW;
      canvas.height = srcH;
    }
    ctx.drawImage(source, 0, 0, srcW, srcH);
    ctx.lineWidth = Math.max(2, Math.round(srcW / 320));
    ctx.font = `700 ${Math.max(14, Math.round(srcW / 42))}px Inter, sans-serif`;

    for (const d of detections) {
      const [x1, y1, x2, y2] = d.bbox;
      const color = PALETTE[d.class_id % PALETTE.length];
      ctx.strokeStyle = color;
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

      const text = `${d.label} ${d.confidence.toFixed(2)}`;
      const tw = ctx.measureText(text).width;
      const th = Math.max(18, Math.round(srcW / 34));
      const ty = Math.max(th, y1);
      ctx.fillStyle = "rgba(11, 17, 32, 0.78)";
      ctx.fillRect(x1, ty - th, tw + 10, th);
      ctx.fillStyle = color;
      ctx.fillText(text, x1 + 5, ty - 4);
    }
  }

  async function detectSource(source, srcW, srcH, confThreshold) {
    const { tensor, scale, padX, padY } = letterboxToTensor(source, srcW, srcH);
    const t0 = performance.now();
    const outMap = await session.run({ [inputName]: tensor });
    const inferenceMs = performance.now() - t0;
    const outTensor = outMap[session.outputNames[0]];
    const detections = decodeOutput(outTensor, confThreshold, scale, padX, padY, srcW, srcH);
    return { detections, inferenceMs };
  }

  async function webcamLoop() {
    if (!webcamRunning) return;
    if (session && !busy && videoEl.readyState >= 2 && videoEl.videoWidth > 0) {
      busy = true;
      try {
        const w = videoEl.videoWidth;
        const h = videoEl.videoHeight;
        const { detections, inferenceMs } = await detectSource(
          videoEl,
          w,
          h,
          Number(rtConfEl.value)
        );
        drawDetections(rtCanvas, rtCtx, videoEl, w, h, detections);
        const fps = 1000.0 / Math.max(inferenceMs, 1);
        rtFpsEl.textContent = `${fps.toFixed(1)} FPS (${inferenceMs.toFixed(0)} ms)`;
        rtJsonEl.textContent = JSON.stringify(
          {
            fps: Number(fps.toFixed(1)),
            inference_time_ms: Number(inferenceMs.toFixed(1)),
            num_detections: detections.length,
            objects: detections.map((d) => `${d.label} (${d.confidence.toFixed(2)})`),
          },
          null,
          2
        );
      } catch (err) {
        console.error(err);
      } finally {
        busy = false;
      }
    }
    if (webcamRunning) {
      requestAnimationFrame(webcamLoop);
    }
  }

  btnStartCam.addEventListener("click", async () => {
    try {
      webcamStream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "environment", width: { ideal: 640 }, height: { ideal: 480 } },
        audio: false,
      });
      videoEl.srcObject = webcamStream;
      await videoEl.play();
      webcamPlaceholder.hidden = true;
      webcamRunning = true;
      btnStartCam.disabled = true;
      btnStopCam.disabled = false;
      requestAnimationFrame(webcamLoop);
    } catch (err) {
      rtJsonEl.textContent = JSON.stringify({ error: `Không mở được webcam: ${err.message || err}` }, null, 2);
    }
  });

  btnStopCam.addEventListener("click", () => {
    webcamRunning = false;
    if (webcamStream) {
      webcamStream.getTracks().forEach((t) => t.stop());
      webcamStream = null;
    }
    videoEl.srcObject = null;
    webcamPlaceholder.hidden = false;
    rtCtx.clearRect(0, 0, rtCanvas.width, rtCanvas.height);
    rtFpsEl.textContent = "0.0 FPS";
    rtJsonEl.textContent = JSON.stringify({ status: "Đã tắt webcam" }, null, 2);
    btnStartCam.disabled = false;
    btnStopCam.disabled = true;
  });

  imgInput.addEventListener("change", (ev) => {
    const file = ev.target.files && ev.target.files[0];
    if (!file) return;
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      loadedImage = img;
      imgPreview.src = url;
      imgPreview.hidden = false;
      imgPlaceholder.hidden = true;
      if (session) {
        btnRunImg.disabled = false;
        runImageInference();
      }
    };
    img.src = url;
  });

  async function runImageInference() {
    if (!loadedImage || !session) return;
    btnRunImg.disabled = true;
    try {
      const w = loadedImage.naturalWidth;
      const h = loadedImage.naturalHeight;
      const { detections, inferenceMs } = await detectSource(
        loadedImage,
        w,
        h,
        Number(imgConfEl.value)
      );
      drawDetections(imgCanvas, imgCtx, loadedImage, w, h, detections);
      imgMsEl.textContent = `${inferenceMs.toFixed(0)} ms`;
      imgJsonEl.textContent = JSON.stringify(
        {
          inference_time_ms: Number(inferenceMs.toFixed(1)),
          num_detections: detections.length,
          detections,
        },
        null,
        2
      );
    } finally {
      btnRunImg.disabled = false;
    }
  }

  btnRunImg.addEventListener("click", runImageInference);

  initModel();
})();

// Webcam access, sending frames to Flask, and sentence building.
const $ = (id) => document.getElementById(id);
const video = $("video"), output = $("output"), message = $("message");
const canvas = document.createElement("canvas");

const FRAME_GAP_MS = 1000;   // pause between frames
const HOLD_MS = 1000;       // how long a sign must be steady before it is typed

let stream = null;
let session = 0;            // changes on Start/Stop so old replies are ignored
let candidate = null, candidateSince = 0, lastAdded = null;

function resetSign() {
  candidate = null;
  lastAdded = null;
  showResult("–", 0);
}

function showResult(label, confidence) {
  $("gesture").textContent = label;
  $("confidence").value = confidence;
  $("confidenceText").textContent = Math.round(confidence * 100) + "%";
}

// Single letters/digits join together (H + I = HI); longer labels are words.
function addToSentence(label) {
  if (label.length === 1) {
    output.value += label;
  } else {
    const needsSpace = output.value && !output.value.endsWith(" ");
    output.value += (needsSpace ? " " : "") + label + " ";
  }
}

function handleResult(result) {
  if (result.state === "no_hand") {
    resetSign();
    message.textContent = "No hand detected. Show your hand inside the camera view.";
    return;
  }
  if (result.state !== "recognised") {
    candidate = null;
    showResult(result.state === "unknown" ? "Unknown" : "Hand found", result.confidence);
    message.textContent = result.state === "unknown"
      ? "Sign not recognised. Try a supported sign, or adjust your position."
      : "Hand detected, but no model is trained yet (see README).";
    return;
  }
  showResult(result.label, result.confidence);
  if (result.label !== candidate) {
    candidate = result.label;
    candidateSince = Date.now();
  }
  if (candidate !== lastAdded && Date.now() - candidateSince >= HOLD_MS) {
    addToSentence(candidate);
    lastAdded = candidate;
  }
  message.textContent = candidate === lastAdded ? "Added ✓" : "Hold steady…";
}

async function processFrames(mySession) {
  while (mySession === session) {
    try {
      if (video.videoWidth) {
        canvas.width = 640;
        canvas.height = Math.round(640 * video.videoHeight / video.videoWidth);
        canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
        const blob = await new Promise((done) => canvas.toBlob(done, "image/jpeg", 0.8));
        const response = await fetch("/api/predict", {
          method: "POST", headers: { "Content-Type": "image/jpeg" }, body: blob,
        });
        const result = await response.json();
        if (mySession !== session) return;
        if (!response.ok) throw new Error(result.error);
        handleResult(result);
      }
    } catch (error) {
      if (mySession !== session) return;
      candidate = null;
      message.textContent = "Cannot reach the server: " + error.message;
      await new Promise((done) => setTimeout(done, 1500));
    }
    await new Promise((done) => setTimeout(done, FRAME_GAP_MS));
  }
}

async function startCamera() {
  if (!navigator.mediaDevices?.getUserMedia) {
    message.textContent = "Camera needs http://127.0.0.1:5000 or an HTTPS address.";
    return;
  }
  $("startBtn").disabled = true;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" }, audio: false,
    });
    video.srcObject = stream;
    await video.play();
  } catch (error) {
    stopCamera();
    message.textContent = "Camera failed (" + error.name + "). Allow camera access and close other apps using it.";
    return;
  }
  $("stopBtn").disabled = false;
  $("placeholder").hidden = true;
  message.textContent = "Camera on. Show a sign.";
  processFrames(++session);
}

function stopCamera() {
  session++;
  stream?.getTracks().forEach((track) => track.stop());
  stream = null;
  video.srcObject = null;
  $("startBtn").disabled = false;
  $("stopBtn").disabled = true;
  $("placeholder").hidden = false;
  resetSign();
  message.textContent = "Camera stopped.";
}

$("startBtn").onclick = startCamera;
$("stopBtn").onclick = stopCamera;
$("spaceBtn").onclick = () => { output.value += " "; };
$("clearBtn").onclick = () => { output.value = ""; };
$("deleteBtn").onclick = () => {
  output.value = output.value.trimEnd().replace(/\S+$/, "");
};
$("speakBtn").onclick = () => {
  if (!("speechSynthesis" in window)) {
    message.textContent = "This browser does not support speech.";
    return;
  }
  if (!output.value.trim()) return;
  speechSynthesis.cancel();
  const speech = new SpeechSynthesisUtterance(output.value.trim().toLowerCase());
  speech.lang = "en-IN";
  speechSynthesis.speak(speech);
};

// Show whether a model is ready.
fetch("/api/status").then((r) => r.json()).then((info) => {
  $("modelInfo").textContent = info.model_ready
    ? "Model ready. Supported signs: " + info.gestures.join(", ")
    : "No trained model yet. Collect samples and run train_model.py, then reload this page.";
  if (info.gestures.length) $("gestureList").textContent = info.gestures.join(", ");
}).catch(() => { $("modelInfo").textContent = "Could not check the model status."; });

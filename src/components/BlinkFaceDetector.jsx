import React, { useEffect, useRef, useState } from "react";
import * as faceapi from "face-api.js";

const FaceRecognizer = () => {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const [message, setMessage] = useState("Loading models...");
  const [finished, setFinished] = useState(false); // ✅ stop after one attempt

  const MODEL_URL = "/models"; // folder in public/

  // ✅ Retry handler
  const handleRetry = () => {
    setFinished(false);
    setMessage("Retrying detection...");
    if (videoRef.current) {
      runDetection(); // restart detection
    }
  };

  useEffect(() => {
    let stream;

    const loadModels = async () => {
      await Promise.all([
        faceapi.nets.tinyFaceDetector.loadFromUri(MODEL_URL),
        faceapi.nets.faceLandmark68Net.loadFromUri(MODEL_URL),
        faceapi.nets.faceRecognitionNet.loadFromUri(MODEL_URL),
      ]);
      setMessage("Models loaded ✅ Starting webcam...");
      startVideo();
    };

    const startVideo = async () => {
      try {
        stream = await navigator.mediaDevices.getUserMedia({ video: {} });
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          videoRef.current.onloadedmetadata = () => {
            videoRef.current.play();
            runDetection();
          };
        }
      } catch (err) {
        console.error("Webcam error:", err);
        setMessage("Cannot access webcam");
        setFinished(true);
      }
    };

    loadModels();

    return () => {
      if (stream) stream.getTracks().forEach((track) => track.stop());
      if (videoRef.current) videoRef.current.srcObject = null;
    };
  }, []);

  // ✅ Face detection
  const runDetection = async () => {
    const labels = ["prem", "rohit"];
    const labeledFaceDescriptors = await Promise.all(
      labels.map(async (label) => {
        const descriptors = [];
        for (let i = 1; i <= 2; i++) {
          try {
            const img = await faceapi.fetchImage(`/labels/${label}/${i}.jpg`);
            const detection = await faceapi
              .detectSingleFace(img, new faceapi.TinyFaceDetectorOptions())
              .withFaceLandmarks()
              .withFaceDescriptor();
            if (detection) descriptors.push(detection.descriptor);
          } catch {
            console.warn(`Image not found: ${label}/${i}.jpg`);
          }
        }
        if (descriptors.length > 0)
          return new faceapi.LabeledFaceDescriptors(label, descriptors);
        return null;
      })
    ).then((arr) => arr.filter(Boolean));

    if (!labeledFaceDescriptors.length) {
      setMessage("No labeled faces found");
      setFinished(true);
      return;
    }

    const faceMatcher = new faceapi.FaceMatcher(labeledFaceDescriptors, 0.6);
    const video = videoRef.current;
    const canvas = canvasRef.current;

    if (!video || !canvas) return;

    const displaySize = { width: 720, height: 500 };
    canvas.width = displaySize.width;
    canvas.height = displaySize.height;
    faceapi.matchDimensions(canvas, displaySize);

    // ✅ Try only once per run
    const detections = await faceapi
      .detectAllFaces(video, new faceapi.TinyFaceDetectorOptions())
      .withFaceLandmarks()
      .withFaceDescriptors();

    const resizedDetections = faceapi.resizeResults(detections, displaySize);

    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (resizedDetections.length > 0) {
      const face = resizedDetections[0];
      const bestMatch = faceMatcher.findBestMatch(face.descriptor);

      // Always show either the matched name or "Unknown"
      const label = bestMatch.label === "unknown" ? "Unknown" : bestMatch.label;

      // Draw box
      const drawBox = new faceapi.draw.DrawBox(face.detection.box, {
        label: `${label} (${Math.round((1 - bestMatch.distance) * 100)}%)`,
      });
      drawBox.draw(canvas);

      // Show message below video
      setMessage(`Detected: ${label}`);
    } else {
      setMessage("No face detected ❌");
    }

    setFinished(true); // ✅ allow Retry
  };

  return (
    <div
      style={{
        position: "relative",
        display: "inline-block",
        width: "720px",
        height: "500px",
      }}
    >
      <video
        ref={videoRef}
        autoPlay
        muted
        style={{
          width: "720px",
          height: "500px",
          borderRadius: "12px",
          boxShadow: "0 4px 15px rgba(0,0,0,0.25)",
          background: "#000",
          objectFit: "cover",
          display: "block",
        }}
      />
      <canvas
        ref={canvasRef}
        style={{
          position: "absolute",
          top: 0,
          left: 0,
        }}
      />
      <div
        style={{
          marginTop: "10px",
          fontSize: "20px",
          color: "#1565c0",
          fontWeight: "bold",
          textAlign: "center",
        }}
      >
        {message}
      </div>

      {/* ✅ Show Retry button after one detection attempt */}
      {finished && (
        <div style={{ textAlign: "center", marginTop: "10px" }}>
          <button
            onClick={handleRetry}
            style={{
              padding: "8px 20px",
              fontSize: "16px",
              borderRadius: "6px",
              border: "none",
              background: "#1976d2",
              color: "#fff",
              cursor: "pointer",
              fontWeight: "bold",
              boxShadow: "0 2px 8px rgba(0,0,0,0.10)",
            }}
          >
            Retry
          </button>
        </div>
      )}
    </div>
  );
};

export default FaceRecognizer;

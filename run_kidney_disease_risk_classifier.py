#!/usr/bin/env python3
# =========================================================
# Model   14: Kidney Disease Risk Classifier
# Domain : Health & Medicine
# File   : kidney_disease_risk_classifier.onnx
# Output : ckd_risk_score
# =========================================================
# Estimates chronic kidney disease risk from metabolic and lifestyle risk factors.
#
# Input features (shape [1, 5]):
#   [0] diabetes_present               — Diabetic 1=yes
#   [1] hypertension                   — Hypertensive 1=yes
#   [2] bmi_high                       — BMI > 30 → 1
#   [3] nsaid_use                      — Frequent NSAID use 0–1
#   [4] age_norm                       — Age / 80
#
# Score < 0.5 → LOW RISK ✅
# Score ≥ 0.5 → CKD RISK 🔴
#
# Run : py run_kidney_disease_risk_classifier.py
# Need: pip install onnxruntime numpy
# =========================================================

import numpy as np
import onnxruntime as rt
import os

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kidney_disease_risk_classifier.onnx")

print(f"\nLoading kidney_disease_risk_classifier.onnx ...")
session = rt.InferenceSession(MODEL_PATH)
print("Model ready!\n")

def predict(values: list) -> dict:
    """Run inference. Pass a list of 5 floats."""
    x = np.array([values], dtype=np.float32)
    score = float(session.run(None, {"features": x})[0][0][0])
    label = "CKD RISK 🔴" if score >= 0.5 else "LOW RISK ✅"
    conf  = score if score >= 0.5 else 1 - score
    bar   = "█" * int(conf * 20) + "░" * (20 - int(conf * 20))
    return {"score": score, "label": label, "confidence": conf, "bar": bar}

def show(result, values, label=""):
    if label: print(f"  Scenario   : {label}")
    print(f"  Input      : {values}")
    print(f"  Result     : {result['label']}")
    print(f"  Confidence : [{result['bar']}] {result['confidence']*100:.1f}%")
    print(f"  Raw score  : {result['score']:.4f}")
    print()

# ── Demo ──────────────────────────────────────────────────
print("=" * 58)
print(f"  Kidney Disease Risk Classifier — Demo")
print("=" * 58 + "\n")

samples = [
    {"label": "Young healthy", "values": [0.0, 0.0, 0.0, 0.0, 0.2], "expected": "LOW RISK"},
    {"label": "Diabetic hypertensive elder", "values": [1.0, 1.0, 1.0, 0.5, 0.8], "expected": "CKD RISK"},
    {"label": "NSAID-heavy middle-aged", "values": [0.0, 0.5, 0.5, 0.9, 0.5], "expected": "CKD RISK"},
]
for s in samples:
    show(predict(s["values"]), s["values"], s["label"])

# ── Interactive ───────────────────────────────────────────
print("✏️  Type 5 comma-separated values (or 'quit'):")
print(f"   Features: diabetes_present, hypertension, bmi_high, nsaid_use, age_norm\n")
while True:
    raw = input("   > ").strip()
    if raw.lower() in ("quit","exit","q"): break
    if not raw: continue
    try:
        vals = [float(x) for x in raw.split(",")]
        if len(vals) != 5: print(f"   Need exactly 5 values\n"); continue
        show(predict(vals), vals)
    except ValueError:
        print("   Numbers only, please\n")

import os
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, request, render_template_string

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "logistic.pkl"

FEATURES = [
    ("Major_Category", "Major category code", "code"),
    ("Year_of_Study", "Year of study code", "code"),
    ("Pre_Semester_GPA", "Pre-semester GPA", "decimal"),
    ("Weekly_GenAI_Hours", "Weekly GenAI hours", "decimal"),
    ("Primary_Use_Case", "Primary use-case code", "code"),
    ("Prompt_Engineering_Skill", "Prompt engineering skill code", "code"),
    ("Paid_Subscription", "Paid subscription code", "code"),
    ("Traditional_Study_Hours", "Traditional study hours", "decimal"),
    ("Perceived_AI_Dependency", "Perceived AI dependency code", "code"),
    ("Institutional_Policy", "Institutional policy code", "code"),
    ("Skill_Retention_Score", "Skill retention score", "decimal"),
]

try:
    model = joblib.load(MODEL_PATH)
except Exception as exc:
    model = None
    MODEL_ERROR = str(exc)
else:
    MODEL_ERROR = None

PAGE = r"""
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AI Impact Predictor</title>
<style>
:root{--bg:#08111f;--panel:#111e31;--panel2:#172840;--text:#eef5ff;--muted:#9fb0c8;--accent:#69e0c2;--blue:#78a9ff;--line:rgba(255,255,255,.10)}
*{box-sizing:border-box} body{margin:0;font-family:Inter,Segoe UI,Arial,sans-serif;background:radial-gradient(circle at 12% 0%,#17345a 0,transparent 35%),linear-gradient(135deg,#08111f,#0c1728 60%,#101d32);color:var(--text);min-height:100vh}
.wrap{max-width:1120px;margin:auto;padding:34px 20px 60px}.hero{display:flex;align-items:center;justify-content:space-between;gap:24px;margin-bottom:26px}
.eyebrow{color:var(--accent);font-weight:800;letter-spacing:2px;text-transform:uppercase;font-size:11px}
h1{font-size:clamp(30px,5vw,48px);line-height:1.05;margin:10px 0 12px;letter-spacing:-1.5px}
.sub{color:var(--muted);max-width:650px;line-height:1.65;margin:0}
.pill{border:1px solid rgba(105,224,194,.35);color:var(--accent);padding:10px 14px;border-radius:30px;font-size:12px;white-space:nowrap;background:rgba(105,224,194,.07)}
.layout{display:grid;grid-template-columns:1.4fr .8fr;gap:20px;align-items:start}
.card{background:linear-gradient(160deg,rgba(23,40,64,.96),rgba(14,27,45,.96));border:1px solid var(--line);border-radius:22px;padding:24px;box-shadow:0 20px 60px rgba(0,0,0,.22)}
.card h2{margin:0 0 6px;font-size:20px}.hint{color:var(--muted);font-size:13px;line-height:1.55;margin:0 0 20px}
.fields{display:grid;grid-template-columns:1fr 1fr;gap:15px}
.field label{display:block;font-size:12px;color:#c5d3e6;font-weight:700;margin:0 0 7px}
.field input{width:100%;background:#0b1728;border:1px solid #2a3d57;border-radius:11px;padding:13px 12px;color:white;font-size:15px;outline:none}
.field input:focus{border-color:var(--accent);box-shadow:0 0 0 3px rgba(105,224,194,.12)}
.small{font-size:11px;color:#8296b2;margin-top:5px}
button{margin-top:20px;width:100%;border:0;border-radius:12px;padding:15px 18px;background:linear-gradient(90deg,#69e0c2,#78a9ff);color:#061321;font-size:15px;font-weight:900;cursor:pointer;transition:.2s}
button:hover{transform:translateY(-2px);filter:brightness(1.06)}
.notice{margin-top:16px;padding:13px 14px;border-radius:12px;background:rgba(255,190,92,.09);border:1px solid rgba(255,190,92,.22);color:#f5d6a3;font-size:12px;line-height:1.55}
.result{margin-top:18px;padding:18px;border-radius:16px;background:rgba(105,224,194,.08);border:1px solid rgba(105,224,194,.25)}
.result .label{font-size:11px;color:var(--accent);font-weight:800;letter-spacing:1.5px;text-transform:uppercase}
.result .value{font-size:32px;font-weight:900;margin:7px 0}
.result p{color:var(--muted);font-size:13px;margin:0}
.prob{margin-top:14px}.probrow{display:flex;justify-content:space-between;font-size:12px;color:#d7e3f4;margin:10px 0 5px}
.bar{height:7px;background:#263850;border-radius:9px;overflow:hidden}.fill{height:100%;background:linear-gradient(90deg,#69e0c2,#78a9ff);border-radius:9px}
.side-title{font-size:13px;color:var(--accent);font-weight:800;letter-spacing:1px;text-transform:uppercase;margin-bottom:12px}
.step{display:flex;gap:12px;margin:16px 0}.num{width:28px;height:28px;flex:none;border-radius:9px;background:#213a57;color:var(--accent);display:grid;place-items:center;font-weight:900;font-size:12px}
.step b{font-size:13px}.step p{margin:4px 0 0;color:var(--muted);font-size:12px;line-height:1.5}
.footer{text-align:center;color:#70839e;font-size:11px;margin-top:22px}
.error{padding:14px;border-radius:12px;background:rgba(255,90,90,.1);border:1px solid rgba(255,90,90,.25);color:#ffc4c4;font-size:13px;line-height:1.5;margin-top:15px}
@media(max-width:820px){.layout{grid-template-columns:1fr}.hero{display:block}.pill{display:inline-block;margin-top:16px}}
@media(max-width:540px){.wrap{padding:22px 13px 40px}.card{padding:18px}.fields{grid-template-columns:1fr}}
</style>
</head>
<body>
<div class="wrap">
  <header class="hero">
    <div>
      <div class="eyebrow">Machine Learning • Logistic Regression</div>
      <h1>AI Impact<br><span style="color:#69e0c2">Predictor</span></h1>
      <p class="sub">Enter the student and AI-usage details to estimate the model's predicted impact category. A clean, simple interface powered by your trained Logistic Regression model.</p>
    </div>
    <div class="pill">● MODEL CONNECTED</div>
  </header>

  <div class="layout">
    <main class="card">
      <h2>Student information</h2>
      <p class="hint">Fill in all 11 inputs, then select Predict to see the model result.</p>
      {% if error %}<div class="error">{{ error }}</div>{% endif %}
      <form method="POST">
        <div class="fields">
        {% for f in fields %}
          <div class="field">
            <label for="{{ f[0] }}">{{ f[1] }}</label>

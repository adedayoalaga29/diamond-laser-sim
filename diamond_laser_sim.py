#!/usr/bin/env python
# -*- coding: utf-8 -*-
# -----------------------------------------
# 💎 Laser-Induced Boron Doping Simulator
# Author: Adedayo Alaga | Thesis Demo 2025
# -----------------------------------------

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
import streamlit as st

# ---------- Synthetic dataset ----------
data = [
    (1.47,  10,   1, 0,  1.8, 0.2),
    (0.50,  10,   1, 0,  1.7, 0.25),
    (0.50,  50,   1, 0,  1.6, 0.3),
    (0.34, 500,   1, 1,  1.9, 0.1),
    (0.34, 200,   1, 0,  1.8, 0.2),
    (0.34, 1000,  1, 1,  1.9, 0.1),
    (0.17, 500,   1, 0,  1.8, 0.2),
    (0.17, 5000,  1, 1,  1.9, 0.1),
    (0.17, 100,   0, 0,  1.6, 0.35),
    (0.10, 100,   0, 0,  1.5, 0.4),
    (0.10, 1000,  0, 0,  1.4, 0.5),
    (0.50, 1000,  1, 1,  1.9, 0.15),
    (1.47, 5000,  1, 1,  1.9, 0.1),
]

df = pd.DataFrame(data, columns=["Energy", "Shots", "Boron", "Delam", "Peak", "FWHM"])

# ---------- Train simple ML model ----------
X = df[["Energy", "Shots"]]
y_boron = df["Boron"]
boron_model = RandomForestClassifier(n_estimators=100, random_state=42)
boron_model.fit(X, y_boron)

# ---------- Streamlit UI ----------
st.set_page_config(page_title="Laser Boron Doping Simulator", layout="centered")
st.title("💎 Laser-Induced Boron Doping Simulator")
st.markdown("""
Explore how **laser energy density** and **pulse number** affect boron incorporation
and delamination risk in polycrystalline diamond films.
""")

# ---------- Input controls ----------
energy_input = st.slider("Energy Density (J/cm²)", 0.1, 2.0, 0.34, 0.01)
shots_input = st.slider("Number of Laser Shots", 10, 10000, 500, 10)

# ---------- Predictions ----------
input_data = np.array([[energy_input, shots_input]])
boron_prob = boron_model.predict_proba(input_data)[0][1]

# Rule-based delamination model
if energy_input > 0.34:
    delam_prob = 1.0
elif shots_input > 500 and energy_input > 0.17:
    delam_prob = 1.0
elif energy_input <= 0.17 and shots_input >= 5000:
    delam_prob = 1.0
else:
    delam_prob = 0.0

# ---------- Output section ----------
st.subheader("Prediction Summary")
st.write(f"**Boron Incorporation Probability:** {boron_prob:.2f}")
st.write(f"**Delamination Probability:** {delam_prob:.2f}")

if boron_prob > 0.45 and delam_prob < 0.1:
    st.success("✅ Strong Boron Incorporation (Stable)")
elif boron_prob > 0.5 and delam_prob > 0.1:
    st.warning("⚠️ High Incorporation but Delamination Possible")
elif delam_prob >= 0.2:
    st.error("❌ High Delamination Risk")
else:
    st.info("Low Incorporation Likelihood")

# ---------- Visualization ----------
st.subheader("Simulation Space Visualization")

E_range = np.linspace(0.1, 1.5, 50)
S_range = np.linspace(10, 5000, 50)
E_grid, S_grid = np.meshgrid(E_range, S_range)
preds = np.array([boron_model.predict_proba([[e, s]])[0][1] for e, s in zip(E_grid.ravel(), S_grid.ravel())])
preds = preds.reshape(E_grid.shape)

fig, ax = plt.subplots()
cs = ax.contourf(E_range, S_range, preds, levels=15, cmap="coolwarm")
plt.colorbar(cs, label="Boron Incorporation Probability")
ax.scatter(energy_input, shots_input, color="black", s=80, marker="x")
ax.set_xlabel("Energy Density (J/cm²)")
ax.set_ylabel("Laser Shots")
ax.set_title("Predicted Boron Incorporation Map")
st.pyplot(fig)

st.markdown("---")
st.caption("© 2025 Adedayo Alaga — Polycrystalline Diamond Laser Doping Thesis Demo")

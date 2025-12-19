# Consistency-Models-for-Diffusion-Based-Time-Series-Modeling-Applications
EE5260 Project

# Consistency Models for Diffusion-Based Time Series Modeling Applications

This project implements a diffusion-based transformer pipeline for time-series modeling with consistency distillation for fast sampling and transfer learning for forecasting. The workflow covers TSF parsing, windowing/patchification, diffusion pretraining, consistency distillation, and forecasting fine‑tuning.

## Project Structure
- `EE5620_code_final.ipynb` — Full implementation and results.

## Dataset
- **Traffic Dataset (TSF format)**  
  862 hourly time series (2015–2016), equal length (17,544 points each), no missing values.

## Method Overview
1. **Data Processing**  
   Parse TSF, build per‑series arrays, create windows (L=336), instance‑normalize per window, and patchify (P=8, N=42).
2. **Diffusion Pretraining**  
   Transformer encoder–decoder trained with a cosine diffusion schedule and per‑patch noising. Loss is patch‑wise MSE between predicted and clean patches.
3. **Consistency Distillation**  
   Teacher–student training aligns predictions across noise levels to enable 1–2 step sampling.
4. **Forecasting Transfer**  
   Reuse pretrained encoder + MLP head to predict the next 24 hours from a 336‑hour context (head‑only training → fine‑tuning).

## Key Parameters
- Window length `L=336`
- Patch size `P=8` → `N=42` patches per window
- Forecast horizon `H=24`
- Diffusion steps `T=1000` (cosine schedule)

## Results (from notebook outputs)
- **Pretraining loss:** 0.805 → 0.213 (10 epochs)
- **Distillation loss:** 0.886 → 0.193 (5 epochs)
- **Sampling time:** 1‑step ≈ 0.08 s, 2‑step ≈ 0.15 s per batch
- **Forecasting:** val MSE improves from 0.742 (head‑only) to 0.592 after fine‑tuning

## How to Run
Open `EE5620_code_final.ipynb` in Jupyter/Colab and run the cells in order.

## Notes
- The code assumes access to `traffic_hourly_dataset.tsf`.
- Mixed precision is enabled in TensorFlow for speed.


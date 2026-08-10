# Enhanced Fingerprint Recognition System Using ResNet18-Based Siamese Network with SIFT Fusion

##  Overview

This project presents a fingerprint recognition and verification system based on a **Siamese ResNet18 Network** combined with **SIFT (Scale-Invariant Feature Transform)** through weighted score fusion.

The system takes two fingerprint images as input, processes them using a common preprocessing pipeline, extracts deep feature representations using a Siamese ResNet18 network, and combines the resulting CNN similarity score with a SIFT-based similarity score.

The final fused score is compared with an automatically determined **EER-based decision threshold** to classify the fingerprint pair as **MATCH** or **NON-MATCH**.

A **Streamlit web application** is also developed to provide real-time interactive fingerprint verification.

---

##  Objectives

- Develop a fingerprint verification system using a Siamese Neural Network.
- Use ResNet18 as the deep feature extraction backbone.
- Train the model using the combined FVC2002 fingerprint databases.
- Develop a sensor-agnostic fingerprint preprocessing pipeline.
- Extract 128-dimensional fingerprint embeddings.
- Combine deep CNN similarity with SIFT-based local feature matching.
- Use weighted score fusion to improve matching reliability.
- Determine the operating threshold using Equal Error Rate (EER).
- Evaluate the system using ROC and AUC metrics.
- Develop a real-time Streamlit interface for fingerprint comparison.

---

##  System Architecture

The proposed fingerprint verification system consists of four major stages:

```text
                    ┌───────────────────────────┐
                    │   Fingerprint Image Pair  │
                    │     Image 1 + Image 2     │
                    └─────────────┬─────────────┘
                                  │
                    ┌─────────────▼─────────────┐
                    │     Image Preprocessing   │
                    │                           │
                    │ • Local Variance Analysis │
                    │ • ROI Segmentation        │
                    │ • Otsu Thresholding       │
                    │ • Morphological Filtering │
                    │ • ROI Cropping            │
                    │ • Center & Median Padding │
                    │ • Resize → 224 × 224      │
                    │ • CLAHE Enhancement       │
                    └─────────────┬─────────────┘
                                  │
                 ┌────────────────┴────────────────┐
                 │                                 │
                 ▼                                 ▼
       ┌─────────────────────┐          ┌─────────────────────┐
       │   Siamese ResNet18  │          │   SIFT Descriptor   │
       │      Branch 1       │          │    Feature Matching │
       └──────────┬──────────┘          └──────────┬──────────┘
                  │                                │
                  ▼                                ▼
       ┌─────────────────────┐          ┌─────────────────────┐
       │  128-D Embedding    │          │   Good Keypoint     │
       │    (Image 1)        │          │       Matches       │
       └──────────┬──────────┘          └──────────┬──────────┘
                  │                                │
                  │                                ▼
                  │                      ┌─────────────────────┐
                  │                      │   SIFT Similarity   │
                  │                      │       Score         │
                  │                      └──────────┬──────────┘
                  │                                 │
                  │                                 │
                  ▼                                 │
       ┌─────────────────────┐                      │
       │  128-D Embedding    │                      │
       │    (Image 2)        │                      │
       └──────────┬──────────┘                      │
                  │                                 │
                  └────────────┐                    │
                               ▼                    │
                    ┌─────────────────────┐         │
                    │ Absolute Embedding  │         │
                    │      Difference     │         │
                    └──────────┬──────────┘         │
                               │                    │
                               ▼                    │
                    ┌─────────────────────┐         │
                    │  Fully Connected    │         │
                    │       Head          │         │
                    │                     │         │
                    │  128 → 64 → 1       │         │
                    │  ReLU + Dropout     │         │
                    │  Sigmoid            │         │
                    └──────────┬──────────┘         │
                               │                    │
                               ▼                    │
                    ┌─────────────────────┐         │
                    │     Similarity      │         │
                    │       Score         │         │
                    └──────────┬──────────┘         │
                               │                    │
                               └─────────┬──────────┘
                                         ▼
                              ┌─────────────────────┐
                              │    Weighted Score   │
                              │       Fusion        │
                              │                     │
                              │ Final = 0.9 × ResNet│
                              │       + 0.1 × SIFT  │
                              └──────────┬──────────┘
                                         │
                                         ▼
                              ┌─────────────────────┐
                              │    EER Decision     │
                              │      Threshold      │
                              └──────────┬──────────┘
                                         │
                              ┌──────────┴──────────┐
                              ▼                     ▼
                       ┌────────────┐        ┌──────────────┐
                       │   MATCH    │        │  NON-MATCH   │
                       └────────────┘        └──────────────┘

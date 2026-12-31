# Hotel Recommendation System Using Hybrid Collaborative and Content-Based Filtering with Dynamic Weighting

A hotel recommendation system developed as part of my undergraduate thesis at Universitas Sanata Dharma.

This project combines **Collaborative Filtering** and **Content-Based Filtering** using a Dynamic Weighting approach to generate hotel recommendations and address the cold-start problem.

## Project Overview

The system provides personalized hotel recommendations based on user preferences and hotel characteristics.

It uses two recommendation approaches:

- **Collaborative Filtering:** Generates recommendations based on user rating patterns and similarities.
- **Content-Based Filtering:** Generates recommendations based on hotel attributes and user preferences.
- **Dynamic Weighting:** Adjusts the contribution of both recommendation methods to produce hybrid recommendations.

## Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Matplotlib

## Dataset

The dataset used in this research is the TripAdvisor Hotel Reviews dataset obtained from Kaggle.

The dataset contains hotel review information used to develop the recommendation system.

The following attributes are utilized:

- **Collaborative Filtering (CF):** `author` and `ratings`.
- **Content-Based Filtering (CBF):** `hotel_class`, `region`, and `locality`.

A popularity-based recommendation approach is also implemented to handle the user cold-start problem.

## Evaluation Results

The recommendation system was evaluated using Leave-One-Out Cross Validation (LOOCV).

The Hybrid Recommendation method achieved the following results:

| Evaluation Metric | K | Result |
|---|---:|---:|
| MAE | 5 | 0.746971 |
| RMSE | 10 | 0.987865 |

The Hybrid Recommendation method outperformed the individual Collaborative Filtering and Content-Based Filtering approaches based on the evaluation results.

## Main Application

The application was developed using Streamlit and provides a user interface for interacting with the hotel recommendation system.

Main source code: `appRekomendasi.py`

## Repository

This repository contains the source code and supporting files for the hotel recommendation system.

Developed by **Nicolas Rendy**  
B.Sc. in Informatics – Universitas Sanata Dharma

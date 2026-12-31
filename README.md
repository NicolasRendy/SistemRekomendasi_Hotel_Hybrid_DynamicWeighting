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

The research uses a hotel recommendation dataset
containing user, hotel, and review information.

The dataset was processed and prepared for
Collaborative Filtering and Content-Based Filtering.

## Evaluation Results

The hybrid recommendation model achieved the following results using K=5:

| Evaluation Metric | Result |
|---|---:|
| MAE | 0.746971 |
| RMSE | 0.987865  |

## Main Application

The application was developed using Streamlit and provides a user interface for interacting with the hotel recommendation system.

Main source code: `appRekomendasi.py`

## Repository

This repository contains the source code and supporting files for the hotel recommendation system.

Developed by **Nicolas Rendy**  
B.Sc. in Informatics – Universitas Sanata Dharma

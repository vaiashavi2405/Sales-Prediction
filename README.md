🛒 Outlet Sales AI

📌 Project Overview

Outlet Sales AI is a Machine Learning web application that predicts expected retail outlet sales using KNN (K-Nearest Neighbors) Regression.

The application provides a simple and attractive Streamlit interface where users enter product and outlet information and receive an instant predicted sales value.

🤖 Machine Learning Model

Algorithm: KNN Regression

Task: Regression / Sales Prediction

Input: Product and outlet characteristics

Output: Predicted outlet sales

Preprocessing: Saved scaler is used before prediction

✨ Features

🛒 Retail outlet sales prediction

🤖 KNN Regression based prediction

⚡ Instant prediction

🎯 Simple and user-friendly interface

🖼️ Visual retail/AI presentation

📦 No dataset upload required from the user

👀 Review selected input details before prediction

🎉 Prediction result with visual feedback

💾 Prediction history can be stored locally

👩‍💻 Developed by Vaishnavi Dawkhar

📝 Input Features

Product Information

Item Weight

Item Fat Content

Item Visibility

Item MRP

Item Type

Outlet Information

Outlet Identifier

Outlet Establishment Year

Outlet Size

Outlet Location Type

Outlet Type

📂 Project Files

Keep these files in the same folder:

Outlet Sales AI/
│
├── Outlet_Sales_AI_CLEAN_FINAL.py
├── knn_model.pkl
├── scaler.pkl
├── features.pkl
└── README.md

File Description

File

Purpose

Outlet_Sales_AI_CLEAN_FINAL.py

Main Streamlit application

knn_model.pkl

Trained KNN Regression model

scaler.pkl

Saved feature scaler used during preprocessing

features.pkl

Saved feature names/order used by the model

README.md

Project documentation

⚙️ Technologies Used

Python

Streamlit

Pandas

NumPy

Scikit-learn

Pickle

KNN Regression

Machine Learning

🚀 How to Run

1. Install required libraries

pip install streamlit pandas numpy scikit-learn

2. Open the project folder

Make sure the Python file and pickle files are in the same folder.

3. Run the Streamlit application

streamlit run Outlet_Sales_AI_CLEAN_FINAL.py

4. Use the application

Enter product details.

Enter outlet details.

Review the selected information.

Click PREDICT OUTLET SALES.

View the predicted sales value.

🎯 Project Objective

The main objective of this project is to use Machine Learning to estimate outlet sales from product and outlet characteristics through an easy-to-use prediction application.

📊 Prediction Workflow

User Input
    ↓
Product & Outlet Details
    ↓
Feature Preparation
    ↓
Saved Scaler
    ↓
KNN Regression Model
    ↓
Predicted Outlet Sales

👩‍💻 Developer

Vaishnavi Dawkhar

Machine Learning / AI Project

⭐ If you find this project useful, consider giving the repository a star!

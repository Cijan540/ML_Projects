# Car Price Prediction - Linear Regression with Streamlit

A machine learning web application that predicts car prices using linear regression. Built with Streamlit, scikit-learn, and pandas.

## Features
- Data exploration and cleaning
- Feature engineering and preprocessing
- Ridge regression model training
- Interactive web interface for predictions
- Real-time price predictions with multiple car features

## Tech Stack
- **Framework**: Streamlit
- **ML Library**: scikit-learn
- **Data Processing**: pandas, numpy
- **Model Serialization**: joblib

## Installation

1. Clone the repository
2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

Train the model:
```bash
jupyter notebook train_model.ipynb
```

Run the web app:
```bash
streamlit run app.py
```

The app will be available at `http://localhost:8501`

## File Structure
- `app.py` - Streamlit web application
- `train_model.ipynb` - Model training notebook
- `car.csv` - Dataset
- `car_price_bundle.pkl` - Trained model bundle
- `requirements.txt` - Python dependencies

## Model Details
- **Algorithm**: Ridge Regression
- **Target**: Selling Price
- **Features**: Year, KM Driven, Fuel Type, Seller Type, Transmission, Owner Type, Mileage, Engine, Max Power, Seats

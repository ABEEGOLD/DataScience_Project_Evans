from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
import uvicorn
from pathlib import Path

# Load the model
MODEL_PATH = Path("model/telecom_customer_churn_model")
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found at {MODEL_PATH}")

model = joblib.load(MODEL_PATH)

app = FastAPI(title="Telecom Customer Churn Prediction API")

class CustomerData(BaseModel):
    Gender: str
    Age: int
    Married: str
    Number_of_Dependents: int
    City: str
    Zip_Code: int
    Latitude: float
    Longitude: float
    Number_of_Referrals: int
    Tenure_in_Months: int
    Offer: str
    Phone_Service: str
    Avg_Monthly_Long_Distance_Charges: float
    Multiple_Lines: str
    Internet_Service: str
    Internet_Type: str
    Avg_Monthly_GB_Download: float
    Online_Security: str
    Online_Backup: str
    Device_Protection_Plan: str
    Premium_Tech_Support: str
    Streaming_TV: str
    Streaming_Movies: str
    Streaming_Music: str
    Unlimited_Data: str
    Contract: str
    Paperless_Billing: str
    Payment_Method: str
    Monthly_Charge: float
    Total_Charges: float
    Total_Refunds: float
    Total_Extra_Data_Charges: float
    Total_Long_Distance_Charges: float
    Total_Revenue: float

    class Config:
        schema_extra = {
            "example": {
                "Gender": "Female",
                "Age": 37,
                "Married": "Yes",
                "Number_of_Dependents": 0,
                "City": "Los Angeles",
                "Zip_Code": 90003,
                "Latitude": 33.964131,
                "Longitude": -118.272783,
                "Number_of_Referrals": 2,
                "Tenure_in_Months": 9,
                "Offer": "None",
                "Phone_Service": "Yes",
                "Avg_Monthly_Long_Distance_Charges": 10.47,
                "Multiple_Lines": "No",
                "Internet_Service": "Yes",
                "Internet_Type": "Cable",
                "Avg_Monthly_GB_Download": 16.0,
                "Online_Security": "No",
                "Online_Backup": "No",
                "Device_Protection_Plan": "No",
                "Premium_Tech_Support": "Yes",
                "Streaming_TV": "Yes",
                "Streaming_Movies": "No",
                "Streaming_Music": "No",
                "Unlimited_Data": "Yes",
                "Contract": "Month-to-Month",
                "Paperless_Billing": "Yes",
                "Payment_Method": "Bank Withdrawal",
                "Monthly_Charge": 65.6,
                "Total_Charges": 593.3,
                "Total_Refunds": 0.0,
                "Total_Extra_Data_Charges": 0.0,
                "Total_Long_Distance_Charges": 94.23,
                "Total_Revenue": 687.53
            }
        }

@app.get("/")
def read_root():
    return {"message": "Welcome to the Telecom Customer Churn Prediction API"}

@app.post("/predict")
def predict(customer: CustomerData):
    try:
        input_data = {
            'Gender': customer.Gender,
            'Age': customer.Age,
            'Married': customer.Married,
            'Number of Dependents': customer.Number_of_Dependents,
            'City': customer.City,
            'Zip Code': customer.Zip_Code,
            'Latitude': customer.Latitude,
            'Longitude': customer.Longitude,
            'Number of Referrals': customer.Number_of_Referrals,
            'Tenure in Months': customer.Tenure_in_Months,
            'Offer': customer.Offer,
            'Phone Service': customer.Phone_Service,
            'Avg Monthly Long Distance Charges': customer.Avg_Monthly_Long_Distance_Charges,
            'Multiple Lines': customer.Multiple_Lines,
            'Internet Service': customer.Internet_Service,
            'Internet Type': customer.Internet_Type,
            'Avg Monthly GB Download': customer.Avg_Monthly_GB_Download,
            'Online Security': customer.Online_Security,
            'Online Backup': customer.Online_Backup,
            'Device Protection Plan': customer.Device_Protection_Plan,
            'Premium Tech Support': customer.Premium_Tech_Support,
            'Streaming TV': customer.Streaming_TV,
            'Streaming Movies': customer.Streaming_Movies,
            'Streaming Music': customer.Streaming_Music,
            'Unlimited Data': customer.Unlimited_Data,
            'Contract': customer.Contract,
            'Paperless Billing': customer.Paperless_Billing,
            'Payment Method': customer.Payment_Method,
            'Monthly Charge': customer.Monthly_Charge,
            'Total Charges': customer.Total_Charges,
            'Total Refunds': customer.Total_Refunds,
            'Total Extra Data Charges': customer.Total_Extra_Data_Charges,
            'Total Long Distance Charges': customer.Total_Long_Distance_Charges,
            'Total Revenue': customer.Total_Revenue
        }
        
        df_input = pd.DataFrame([input_data])
        
        # Make prediction
        prediction = model.predict(df_input)
        
        return {"prediction": prediction[0]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)

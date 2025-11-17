
# Hospital Forecast — Enterprise Streamlit App

**Features**:
- Upload CSV with hospital patient records (must include `Admission_Date` column).
- Multiple forecasting models: Prophet, ARIMA (pmdarima), XGBoost.
- Auto EDA: monthly counts, seasonal breakdown, top-condition forecasts.
- Download combined forecasts as CSV.
- Ready to run in VS Code / Terminal.

**How to run**:
1. Create and activate a Python virtual environment (recommended).
2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
3. Run the Streamlit app:
   ```
   streamlit run app.py
   ```

**Notes**:
- ARIMA requires `pmdarima` (may need C/C++ build tools on Windows).
- XGBoost install can be heavy; if you face problems, use Prophet or ARIMA.
- For better accuracy, include more history (> 2 years) and external features like weather, holidays, or test positivity rates.

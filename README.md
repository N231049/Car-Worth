# CarWorth starter website

## Open the website

Open `index.html` in a modern browser. Enter the car details and select **Estimate my car's value**. The page is self-contained and stores/sends no user input.

## Important: what the current estimate means

The browser calculation is a transparent prototype heuristic based on age, annual mileage, condition, ownership, accident history, fuel and transmission. It is **not trained on real sales data**, and the displayed range is illustrative. Use it for a software demo, not a real quote.

## Train a model on your own records

Use records you have permission to use. The target (`sale_price`) should consistently mean completed sale price if the product is intended to estimate a seller's actual proceeds. If you have listing prices instead, label the result as a listing-price estimate.

CSV fields required by `train_model.py`:

`make, model, variant, year, km_driven, city, fuel, transmission, owners, condition, new_price, sale_price`

Optional field: `sale_date` in a date format pandas can parse. The script holds out the newest 20% when dates are usable; otherwise it uses a random split. It reports median and mean absolute error and saves a model plus `model_metrics.json`.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python train_model.py .\your_licensed_sales.csv
uvicorn app:app --reload
```

The API loads `carworth_model.joblib` if it exists. `GET /model-status` reports whether it loaded; `POST /predict` accepts the same car fields. When served by this API, the website automatically uses the trained model if present and otherwise falls back to its labeled baseline. For dependable estimates, gather recent records across the target locations and variants, evaluate error by market segment, and recalibrate the range against held-out residuals before using it with customers.

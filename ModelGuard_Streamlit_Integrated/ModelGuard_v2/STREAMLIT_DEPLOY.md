# Run ModelGuard Streamlit

```bash
pip install -r requirements.txt
streamlit run app.py
```

Deploy on Streamlit Community Cloud by selecting this repository and `app.py` as the main file. Keep the complete `src/`, `configs/`, `models/`, `evaluation/`, and `dataset/` folders in the repository because the app loads the trained weights, taxonomy, tabular scaler, evaluation thresholds, and included sample data.

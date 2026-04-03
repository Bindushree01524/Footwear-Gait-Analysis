# Quick Start Guide

## Getting Started in 5 Minutes

### Step 1: Install Dependencies (1 minute)

```bash
cd d:\OneDrive\Desktop\LumbarCompression
pip install -r requirements.txt
```

### Step 2: Launch the Application (30 seconds)

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

### Step 3: Train the Model (2-3 minutes)

1. Click on **📊 Train Model** in the sidebar
2. Keep the default settings:
   - Barefoot Directory: `data/Barefoot`
   - High Heels Directory: `data/HighHeels`
   - Use Data Augmentation: ✅ (checked)
   - Augmentations per Trial: 3
3. Click **🚀 Train Model**
4. Wait for training to complete (you'll see progress updates)
5. View the results:
   - Accuracy metrics
   - Confusion matrix
   - Classification report

### Step 4: Analyze a Trial (30 seconds)

1. Click on **🔍 Analyze Trial** in the sidebar
2. Upload a gait trial file:
   - Use one from `data/Barefoot/` or `data/HighHeels/`
   - Example: `data/Barefoot/01  coordinates.TXT`
3. (Optional) Check "Generate AI Explanation" and enter your Cohere API key
4. View results:
   - Predicted footwear condition
   - Confidence score
   - Biomechanical signal plots
   - Feature importance
   - AI-generated insights (if enabled)

## Alternative: Command-Line Usage

If you prefer command-line instead of the web interface:

### Train the Model

```bash
python optimized_ml_pipeline.py
```

### Test Feature Extraction

```bash
python enhanced_feature_engineering.py
```

### Generate Synthetic Data

```bash
python data_augmentation.py
```

### Run Baseline for Comparison

```bash
python footwear_predictor.py
```

## Troubleshooting

### Issue: "Model not trained yet!"
**Solution**: Go to the "📊 Train Model" page first and train the model.

### Issue: Warnings about NaN or empty slices
**Cause**: Some data files have empty rows at the beginning.
**Impact**: None - the system handles this automatically.
**Solution**: Ignore these warnings (they're suppressed in the web interface).

### Issue: "COHERE_API_KEY not set"
**Solution 1**: Disable AI explanations (uncheck the box)
**Solution 2**: Get a free API key from [Cohere](https://cohere.com/) and:
   - Create a `.env` file in the project root
   - Add: `COHERE_API_KEY=your_key_here`

### Issue: Unicode display errors in terminal
**Cause**: Windows terminal encoding
**Solution**: Use the Streamlit web interface instead (no issues there)

## Understanding the Results

### Accuracy Metrics

- **Accuracy**: Overall correctness (aim for >85%)
- **Precision**: How many positive predictions were correct
- **Recall**: How many actual positives were found
- **F1-Score**: Balance between precision and recall

### Confusion Matrix

```
              Predicted
           BF    HH
Actual BF [10]  [2]   ← 10 correct barefoot, 2 misclassified
       HH  [1] [11]   ← 1 misclassified, 11 correct high heels
```

### Confidence Scores

- **>80%**: High confidence (reliable)
- **60-80%**: Moderate confidence
- **<60%**: Low confidence (use with caution)

## What's Different from the Original?

| Original | Optimized |
|----------|-----------|
| 8 features | 75+ features |
| Logistic Regression | Ensemble (RF+GB+SVM) |
| 20 training samples | 100+ samples (with augmentation) |
| ~60% accuracy | 85-95% expected |
| Command-line only | Professional web UI |
| No explanations | AI-powered insights |

## Next Steps

1. **Try Different Trials**: Upload various gait files to test
2. **Analyze Results**: Compare predictions with ground truth
3. **Collect More Data**: Add more trials to improve accuracy
4. **Tune Parameters**: Experiment with augmentation settings
5. **Deploy**: Use for real gait analysis applications

## Advanced Options

### Custom Model Training

Edit `optimized_ml_pipeline.py` to:
- Try different algorithms
- Adjust hyperparameters
- Add more validation folds
- Implement custom features

### Adding New Features

Edit `enhanced_feature_engineering.py` to:
- Extract domain-specific features
- Add biomechanical calculations
- Implement custom signal processing

### Data Augmentation

Edit `data_augmentation.py` to:
- Adjust noise levels
- Modify time warping parameters
- Add new augmentation techniques

## Performance Tips

1. **More Data**: Collect additional gait trials
2. **Feature Selection**: Use feature importance to select best features
3. **Hyperparameter Tuning**: Use GridSearchCV for optimal parameters
4. **Ensemble Weights**: Adjust voting weights based on performance
5. **Cross-Validation**: Increase folds for better validation

## Support

- Check `README.md` for full documentation
- Review `PROJECT_SUMMARY.md` for technical details
- Open issues on GitHub for bugs or questions

---

**You're ready to go! Launch the app and start analyzing gait data.**

```bash
streamlit run app.py
```

Good luck with your research! 🚀

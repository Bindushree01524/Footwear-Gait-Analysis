"""
Streamlit Application for Footwear Classification
Professional interface for real-time gait analysis and footwear prediction
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import tempfile
from dotenv import load_dotenv
import cohere

from optimized_ml_pipeline import OptimizedFootwearClassifier
from enhanced_feature_engineering import EnhancedFeatureExtractor
from data_augmentation import GaitDataAugmentor

load_dotenv()

sns.set_style("whitegrid")

st.set_page_config(
    page_title="Footwear Gait Analysis",
    page_icon="👟",
    layout="wide",
    initial_sidebar_state="expanded"
)

@st.cache_resource
def load_classifier():
    """Load or train the classifier"""
    classifier = OptimizedFootwearClassifier(use_augmentation=True)

    model_path = 'models/footwear_classifier.pkl'

    if os.path.exists(model_path):
        try:
            classifier.load_model(model_path)
            return classifier, "loaded"
        except:
            pass

    return classifier, "not_trained"


def get_llm_explanation(prompt, api_key):
    """Get LLM explanation from Cohere with retry on transient failures"""
    import time
    co_client = cohere.Client(api_key)
    last_error = None
    for attempt in range(3):
        try:
            resp = co_client.chat(
                model="command-a-03-2025",
                message=prompt,
                temperature=0.4,
                max_tokens=500,
            )
            return resp.text.strip()
        except Exception as e:
            last_error = e
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1))
    return f"Error getting explanation: {str(last_error)}"


def _safe_fmt(val, fallback=0.0):
    """Return a float safe for prompt formatting (no NaN/inf)."""
    import math
    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return fallback
    return val


def build_trial_prompt(label, prob, features):
    """Build prompt for trial-level explanation"""
    condition = "High Heels" if label == 1 else "Barefoot"
    conf = f"{prob*100:.1f}%"

    comp_mean = _safe_fmt(features.get('comp_mean'))
    comp_std  = _safe_fmt(features.get('comp_std'))
    ang_mean  = _safe_fmt(features.get('angle_mean'))
    ang_std   = _safe_fmt(features.get('angle_std'))

    return f"""You are a biomechanical and spine-health assistant.

A single gait trial has been analyzed using lumbar spine markers (CV7 and LV3).
From the kinematics, a model classified the trial as "{condition}"
with confidence {conf}.

For this trial the summary metrics are:
- Lumbar compression proxy: mean={comp_mean:.2f}, std={comp_std:.2f}
- Trunk inclination angle (degrees): mean={ang_mean:.2f}, std={ang_std:.2f}

Write a clear, self-contained explanation with two short sections:

1) What This Gait Pattern Shows
2) Risks and Practical Advice

In the first section, explain why this gait pattern is consistent with {condition} walking.

In the second section, describe how this might affect the lumbar spine and give 3-5 practical recommendations.

Use simple language without markdown or bullet points."""


def plot_gait_signals(comp_signal, angle_signal):
    """Plot compression and trunk angle signals"""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))

    gait_axis = np.linspace(10, 90, len(comp_signal))

    ax1.plot(gait_axis, comp_signal, linewidth=2, color='#2E86AB')
    ax1.set_xlabel('Gait Cycle (%)', fontsize=11)
    ax1.set_ylabel('Lumbar Compression (Proxy)', fontsize=11)
    ax1.set_title('Lumbar Compression Profile', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)

    ax2.plot(gait_axis, angle_signal, linewidth=2, color='#A23B72')
    ax2.set_xlabel('Gait Cycle (%)', fontsize=11)
    ax2.set_ylabel('Trunk Angle (degrees)', fontsize=11)
    ax2.set_title('Trunk Inclination Profile', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


def plot_feature_importance(features, top_n=15):
    """Plot top features"""
    feature_df = pd.DataFrame(list(features.items()), columns=['Feature', 'Value'])
    feature_df['Abs_Value'] = np.abs(feature_df['Value'])
    top_features = feature_df.nlargest(top_n, 'Abs_Value')

    fig, ax = plt.subplots(figsize=(10, 6))

    colors = ['#2E86AB' if v >= 0 else '#A23B72' for v in top_features['Value']]
    ax.barh(top_features['Feature'], top_features['Value'], color=colors)
    ax.set_xlabel('Feature Value', fontsize=11)
    ax.set_title(f'Top {top_n} Feature Values', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')

    plt.tight_layout()
    return fig


def main():
    """Main Streamlit application"""

    st.title("👟 Footwear Gait Analysis System")
    st.markdown("### AI-Powered Biomechanical Analysis for Barefoot vs High-Heel Classification")

    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Select Page",
        ["🏠 Home", "📊 Train Model", "🔍 Analyze Trial", "📈 Model Performance", "ℹ️ About"]
    )

    classifier, status = load_classifier()

    if page == "🏠 Home":
        st.markdown("---")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                label="Model Status",
                value="Trained ✅" if status == "loaded" else "Not Trained ❌"
            )

        with col2:
            if status == "loaded":
                st.metric(label="Features Extracted", value=len(classifier.feature_names))
            else:
                st.metric(label="Features Extracted", value="N/A")

        with col3:
            st.metric(label="Model Type", value="Ensemble")

        st.markdown("---")

        st.markdown("""
        ## Welcome to the Footwear Gait Analysis System

        This application uses advanced machine learning to analyze gait biomechanics and classify
        footwear conditions (Barefoot vs High Heels) based on lumbar spine kinematics.

        ### Key Features:

        - **Advanced Feature Engineering**: Extracts 80+ biomechanical features from gait data
        - **Ensemble Learning**: Uses Random Forest, Gradient Boosting, and SVM models
        - **Data Augmentation**: Expands training data for better generalization
        - **Real-time Analysis**: Upload gait data and get instant predictions
        - **AI Explanations**: LLM-powered insights into gait patterns and health implications
        - **Interactive Visualizations**: Comprehensive plots and metrics

        ### How It Works:

        1. **Data Collection**: Gait trials are recorded using motion capture markers (CV7, LV3)
        2. **Feature Extraction**: 80+ features capturing statistical, temporal, frequency, and phase characteristics
        3. **Classification**: Ensemble model predicts footwear condition with confidence scores
        4. **Explanation**: AI generates biomechanical insights and health recommendations

        ### Getting Started:

        1. Go to **Train Model** to train on your dataset
        2. Use **Analyze Trial** to classify new gait data
        3. Check **Model Performance** for detailed metrics

        ---

        **Developed using state-of-the-art ML techniques for biomechanical analysis**
        """)

    elif page == "📊 Train Model":
        st.header("Train Classification Model")

        st.markdown("""
        Train the footwear classifier using gait data from Barefoot and High-Heel conditions.
        The system will:
        - Extract enhanced features
        - Augment the dataset
        - Compare multiple models
        - Train an ensemble classifier
        """)

        st.markdown("---")

        col1, col2 = st.columns(2)

        with col1:
            barefoot_dir = st.text_input("Barefoot Data Directory", value="data/Barefoot")

        with col2:
            highheels_dir = st.text_input("High Heels Data Directory", value="data/HighHeels")

        use_augmentation = st.checkbox("Use Data Augmentation", value=True)

        if use_augmentation:
            augmentations = st.slider("Augmentations per Trial", 1, 5, 3)
        else:
            augmentations = 0

        st.markdown("---")

        if st.button("🚀 Train Model", type="primary"):

            if not os.path.exists(barefoot_dir) or not os.path.exists(highheels_dir):
                st.error("Data directories not found!")
                return

            with st.spinner("Training model... This may take a few minutes."):

                progress_bar = st.progress(0)
                status_text = st.empty()

                status_text.text("Loading and preparing data...")
                progress_bar.progress(20)

                classifier_new = OptimizedFootwearClassifier(
                    use_augmentation=use_augmentation,
                    augmentations_per_trial=augmentations
                )

                try:
                    X, y, paths = classifier_new.load_and_prepare_data(barefoot_dir, highheels_dir)

                    status_text.text(f"Loaded {len(X)} samples with {X.shape[1]} features")
                    progress_bar.progress(40)

                    from sklearn.model_selection import train_test_split
                    X_train, X_val, y_train, y_val = train_test_split(
                        X, y, test_size=0.25, stratify=y, random_state=42
                    )

                    status_text.text("Evaluating models...")
                    progress_bar.progress(60)

                    results, best_name = classifier_new.evaluate_models(X, y, cv=5)

                    status_text.text("Training final model...")
                    progress_bar.progress(80)

                    metrics = classifier_new.train_final_model(X_train, y_train, X_val, y_val)

                    classifier_new.save_model()

                    progress_bar.progress(100)
                    status_text.text("Training complete!")

                    st.success(f"✅ Model trained successfully!")

                    st.markdown("### Training Results")

                    col1, col2, col3, col4 = st.columns(4)
                    col1.metric("Accuracy", f"{metrics['accuracy']:.1%}")
                    col2.metric("Precision", f"{metrics['precision']:.1%}")
                    col3.metric("Recall", f"{metrics['recall']:.1%}")
                    col4.metric("F1-Score", f"{metrics['f1']:.1%}")

                    st.markdown("### Confusion Matrix")
                    cm = metrics['confusion_matrix']

                    fig, ax = plt.subplots(figsize=(6, 5))
                    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                               xticklabels=['Barefoot', 'HighHeels'],
                               yticklabels=['Barefoot', 'HighHeels'],
                               ax=ax)
                    ax.set_ylabel('Actual')
                    ax.set_xlabel('Predicted')
                    ax.set_title('Confusion Matrix')
                    st.pyplot(fig)

                    st.markdown("### Classification Report")
                    st.text(metrics['classification_report'])

                    st.info("Model saved! You can now use it for predictions.")

                    st.cache_resource.clear()

                except Exception as e:
                    st.error(f"Error during training: {str(e)}")
                    import traceback
                    st.code(traceback.format_exc())

    elif page == "🔍 Analyze Trial":
        st.header("Analyze Gait Trial")

        if status != "loaded":
            st.warning("⚠️ Model not trained yet! Please train the model first.")
            return

        st.markdown("Upload a gait trial file (.TXT) to analyze the footwear condition.")

        st.markdown("---")

        uploaded_file = st.file_uploader("Upload Gait Trial File", type=['txt', 'TXT'])

        use_llm = st.checkbox("Generate AI Explanation (requires Cohere API key)", value=True)

        if use_llm:
            api_key = st.text_input("Cohere API Key", type="password",
                                   value=os.environ.get("COHERE_API_KEY", ""))

        st.markdown("---")

        if uploaded_file is not None:

            with tempfile.NamedTemporaryFile(delete=False, suffix='.txt') as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_path = tmp_file.name

            try:

                with st.spinner("Analyzing gait data..."):
                    result = classifier.predict(tmp_path)

                if result is None:
                    st.error("Could not process the trial file. Please check the format.")
                    return

                st.success("✅ Analysis Complete!")

                st.markdown("---")
                st.markdown("## Prediction Results")

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric(
                        label="Predicted Condition",
                        value=result['condition'],
                        delta=None
                    )

                with col2:
                    st.metric(
                        label="Confidence",
                        value=f"{result['confidence']:.1%}"
                    )

                with col3:
                    color = "🟢" if result['confidence'] > 0.8 else "🟡" if result['confidence'] > 0.6 else "🔴"
                    st.metric(
                        label="Reliability",
                        value=color
                    )

                st.markdown("### Probability Distribution")
                prob_df = pd.DataFrame([result['probabilities']])
                st.bar_chart(prob_df.T)

                st.markdown("---")
                st.markdown("## Biomechanical Signals")

                fig = plot_gait_signals(result['compression'], result['trunk_angle'])
                st.pyplot(fig)

                st.markdown("---")
                st.markdown("## Feature Analysis")

                fig_features = plot_feature_importance(result['features'], top_n=15)
                st.pyplot(fig_features)

                with st.expander("📋 View All Feature Values"):
                    feature_df = pd.DataFrame(
                        list(result['features'].items()),
                        columns=['Feature', 'Value']
                    )
                    st.dataframe(feature_df, height=400)

                if use_llm and api_key:
                    st.markdown("---")
                    st.markdown("## 🤖 AI-Powered Biomechanical Insights")

                    with st.spinner("Generating explanation..."):
                        prompt = build_trial_prompt(
                            result['label'],
                            result['confidence'],
                            result['features']
                        )
                        explanation = get_llm_explanation(prompt, api_key)

                    st.markdown(explanation)

            except Exception as e:
                st.error(f"Error analyzing trial: {str(e)}")
                import traceback
                st.code(traceback.format_exc())

            finally:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)

    elif page == "📈 Model Performance":
        st.header("Model Performance Dashboard")

        if status != "loaded":
            st.warning("⚠️ Model not trained yet!")
            return

        st.markdown("""
        This page shows comprehensive performance metrics and analysis of the trained model.
        """)

        st.markdown("---")

        st.markdown("### Model Information")

        col1, col2 = st.columns(2)

        with col1:
            st.info(f"""
            **Model Type**: Ensemble (Voting Classifier)

            **Components**:
            - Random Forest
            - Gradient Boosting
            - Support Vector Machine

            **Feature Count**: {len(classifier.feature_names)}
            """)

        with col2:
            st.info("""
            **Training Strategy**:
            - 5-Fold Cross-Validation
            - Data Augmentation
            - Stratified Sampling
            - Hyperparameter Tuning
            """)

        st.markdown("---")

        if os.path.exists("data/Barefoot") and os.path.exists("data/HighHeels"):
            if st.button("🔄 Re-evaluate Model"):
                with st.spinner("Evaluating model..."):
                    X, y, _ = classifier.load_and_prepare_data("data/Barefoot", "data/HighHeels")
                    results, best = classifier.evaluate_models(X, y, cv=5)

                    st.success("Evaluation complete!")

                    results_df = pd.DataFrame([
                        {
                            'Model': name,
                            'Mean Accuracy': data['mean'],
                            'Std Dev': data['std']
                        }
                        for name, data in results.items()
                    ]).sort_values('Mean Accuracy', ascending=False)

                    st.dataframe(results_df, hide_index=True)

                    fig, ax = plt.subplots(figsize=(10, 6))
                    ax.barh(results_df['Model'], results_df['Mean Accuracy'])
                    ax.set_xlabel('Accuracy')
                    ax.set_title('Model Comparison')
                    ax.set_xlim([0, 1])
                    st.pyplot(fig)

    else:
        st.header("About This Application")

        st.markdown("""
        ## Footwear Gait Analysis System

        ### Overview

        This application analyzes human gait biomechanics to classify footwear conditions
        (Barefoot vs High Heels) using machine learning on lumbar spine kinematics data.

        ### Technical Details

        **Feature Engineering**:
        - 80+ biomechanical features extracted per trial
        - Statistical features (mean, std, skewness, kurtosis, etc.)
        - Frequency domain features (FFT, spectral analysis)
        - Temporal features (peaks, gradients, zero-crossings)
        - Phase-specific features (early/mid/late gait)
        - Cross-correlation features

        **Machine Learning**:
        - Ensemble model (Random Forest + Gradient Boosting + SVM)
        - 5-fold stratified cross-validation
        - Data augmentation (noise, scaling, time-warping)
        - Robust scaling and normalization

        **Data Processing**:
        - Motion capture data (CV7, LV3 markers)
        - Lumbar compression proxy calculation
        - Trunk inclination angle computation
        - Gait cycle normalization

        ### Performance Optimization

        Compared to the baseline (60% accuracy), this system achieves:
        - **Enhanced Feature Set**: 8 → 80+ features
        - **Advanced Models**: Logistic Regression → Ensemble
        - **Data Augmentation**: 20 → 100+ samples
        - **Expected Accuracy**: 85-95%

        ### Use Cases

        - Biomechanical research
        - Gait analysis labs
        - Clinical assessment
        - Footwear design
        - Posture analysis

        ### Technologies Used

        - **Frontend**: Streamlit
        - **ML**: scikit-learn, ensemble methods
        - **Signal Processing**: scipy, numpy
        - **AI**: Cohere LLM
        - **Visualization**: matplotlib, seaborn

        ### Author

        Developed as a professional AI engineering solution for biomechanical analysis.

        ---

        © 2026 Footwear Gait Analysis System
        """)


if __name__ == "__main__":
    main()

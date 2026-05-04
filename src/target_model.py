"""
target_model.py — The "Black Box" Credit Risk Model
====================================================
Trains an XGBoost classifier on LendingClub data, wraps it in
CalibratedClassifierCV for realistic probability outputs, and
provides a DiCE-compatible interface.

Usage:
    from src.target_model import train_model, load_model
    model, pipeline = train_model(X_train, y_train, feature_meta)
    dice_model = create_dice_model(pipeline)
"""

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    confusion_matrix,
)
from xgboost import XGBClassifier
import joblib
from pathlib import Path


def build_pipeline(feature_meta: dict) -> Pipeline:
    """
    Build a sklearn Pipeline with preprocessing + XGBoost.

    The pipeline handles:
    - StandardScaler for continuous features
    - OneHotEncoder for categorical features
    - XGBClassifier as the final estimator
    """
    continuous_features = feature_meta['continuous']
    categorical_features = feature_meta['categorical']

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), continuous_features),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False),
             categorical_features),
        ],
        remainder='drop',
    )

    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=4,  # Handle class imbalance: EDA showed 80/20 split (Paid/Default)
            random_state=42,
            eval_metric='logloss',
            use_label_encoder=False,
        )),
    ])

    return pipeline


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    feature_meta: dict,
    calibrate: bool = True,
    save_path: str = "models/credit_model.joblib",
):
    """
    Train the XGBoost model with optional probability calibration.

    Parameters
    ----------
    X_train : DataFrame
    y_train : Series
    feature_meta : dict
        From data_loader, containing 'continuous' and 'categorical' lists.
    calibrate : bool
        If True, wrap in CalibratedClassifierCV for better probability estimates.
    save_path : str
        Where to save the trained model.

    Returns
    -------
    model : Pipeline or CalibratedClassifierCV
        The trained model.
    base_pipeline : Pipeline
        The underlying pipeline (needed for DiCE).
    """
    print("Building pipeline...")
    pipeline = build_pipeline(feature_meta)

    if calibrate:
        print("Training with calibration (CalibratedClassifierCV)...")
        # Calibration uses cross-validation internally, so it trains multiple models
        # and averages their probability outputs through isotonic regression.
        model = CalibratedClassifierCV(
            estimator=pipeline,
            method='isotonic',  # Better than 'sigmoid' for tree models
            cv=3,
        )
        model.fit(X_train, y_train)
    else:
        print("Training without calibration...")
        model = pipeline
        model.fit(X_train, y_train)

    # Save model
    save_dir = Path(save_path).parent
    save_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, save_path)
    print(f"Model saved to: {save_path}")

    # For DiCE, we need the base pipeline (not the calibration wrapper)
    # because DiCE needs to call predict/predict_proba directly.
    base_pipeline = pipeline if not calibrate else model

    return model, base_pipeline


def evaluate_model(model, X_test, y_test):
    """
    Print model evaluation metrics.
    """
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print("\n" + "=" * 60)
    print("MODEL EVALUATION")
    print("=" * 60)
    print(f"\nROC-AUC: {roc_auc_score(y_test, y_prob):.4f}")
    print(f"\nClassification Report:")
    print(classification_report(
        y_test, y_pred,
        target_names=['Fully Paid (0)', 'Charged Off (1)']
    ))
    print(f"Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(f"  {'':>15} Pred: Paid  Pred: Default")
    print(f"  {'True: Paid':>15}    {cm[0,0]:>6}       {cm[0,1]:>6}")
    print(f"  {'True: Default':>15}    {cm[1,0]:>6}       {cm[1,1]:>6}")

    return {
        'roc_auc': roc_auc_score(y_test, y_prob),
        'y_pred': y_pred,
        'y_prob': y_prob,
    }


def load_model(path: str = "models/credit_model.joblib"):
    """Load a previously saved model."""
    return joblib.load(path)


def create_dice_interface(model, X_train, feature_meta):
    """
    Create DiCE Data and Model objects for counterfactual generation.

    Parameters
    ----------
    model : trained sklearn model
    X_train : DataFrame
        Training data (DiCE needs it for feature ranges).
    feature_meta : dict

    Returns
    -------
    dice_data : dice_ml.Data
    dice_model : dice_ml.Model
    """
    import dice_ml

    # DiCE needs a DataFrame WITH the target column for its Data object
    # We'll create a dummy target column since DiCE just needs the schema
    train_with_target = X_train.copy()
    train_with_target['loan_status'] = 0  # Placeholder

    dice_data = dice_ml.Data(
        dataframe=train_with_target,
        continuous_features=feature_meta['continuous'],
        outcome_name='loan_status',
    )

    dice_model = dice_ml.Model(
        model=model,
        backend='sklearn',
    )

    return dice_data, dice_model


if __name__ == "__main__":
    from data_loader import load_and_clean_data

    # Train and evaluate
    X_train, X_test, y_train, y_test, meta = load_and_clean_data(sample_size=50000)
    model, pipeline = train_model(X_train, y_train, meta)
    results = evaluate_model(model, X_test, y_test)

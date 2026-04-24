from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np
import os
import pickle
from typing import Dict, Any, Tuple

app = Flask(__name__)

# Path to the saved XGBoost model
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'diabetes_model.pkl')


def _load_model_with_backoffs(model_path: str):
	errors = []
	# 1) joblib
	try:
		return joblib.load(model_path), None
	except Exception as e:
		errors.append(f"joblib.load error: {e}")
	# 2) pickle
	try:
		with open(model_path, 'rb') as f:
			return pickle.load(f), None
	except Exception as e:
		errors.append(f"pickle.load error: {e}")
	# 3) xgboost Booster (if file is an XGBoost model saved via save_model)
	try:
		import xgboost as xgb
		booster = xgb.Booster()
		booster.load_model(model_path)
		# Wrap in a simple adapter that exposes predict_proba-like API
		class BoosterAdapter:
			def __init__(self, booster_obj):
				self.booster = booster_obj
			def predict_proba(self, features_2d: np.ndarray) -> np.ndarray:
				# Convert to DMatrix; assume binary:logistic objective → returns probabilities
				import xgboost as xgb
				dm = xgb.DMatrix(features_2d)
				p = self.booster.predict(dm)
				p = np.asarray(p).reshape(-1)
				p0 = 1.0 - p
				return np.vstack([p0, p]).T
			def predict(self, features_2d: np.ndarray) -> np.ndarray:
				proba = self.predict_proba(features_2d)
				return (proba[:, 1] >= 0.5).astype(int)
		return BoosterAdapter(booster), None
	except Exception as e:
		errors.append(f"xgboost.Booster load error: {e}")
	return None, RuntimeError("; ".join(errors))

# Load model once at startup
model, _model_load_error = _load_model_with_backoffs(MODEL_PATH)

# Expected feature order
FEATURE_NAMES = [
	"Pregnancies",
	"Glucose",
	"BloodPressure",
	"SkinThickness",
	"Insulin",
	"BMI",
	"DiabetesPedigreeFunction",
	"Age",
]


def ensure_model_loaded() -> None:
	if _model_load_error is not None or model is None:
		raise RuntimeError(f"Failed to load model from {MODEL_PATH}: {_model_load_error}")


def build_feature_array(payload: Dict[str, Any]) -> np.ndarray:
	"""Create a 2D numpy array in the required feature order from input payload."""
	missing = [name for name in FEATURE_NAMES if name not in payload]
	if missing:
		raise ValueError(f"Missing keys: {', '.join(missing)}")

	values = []
	for name in FEATURE_NAMES:
		value = payload[name]
		try:
			values.append(float(value))
		except (TypeError, ValueError):
			raise ValueError(f"Invalid value for {name}: {value}")

	return np.array([values], dtype=float)


def predict_probability(features_2d: np.ndarray) -> Tuple[float, str]:
	"""Return (probability_of_diabetes, label)."""
	ensure_model_loaded()

	# Prefer predict_proba if available
	prob: float
	if hasattr(model, 'predict_proba'):
		proba = model.predict_proba(features_2d)
		prob = float(proba[0][1])
	else:
		# Fallback: try decision_function or predict and map to probability heuristically
		if hasattr(model, 'decision_function'):
			score = float(model.decision_function(features_2d)[0])
			# Sigmoid to map to (0,1)
			prob = 1.0 / (1.0 + np.exp(-score))
		else:
			pred = int(model.predict(features_2d)[0])
			prob = 0.9 if pred == 1 else 0.1

	label = "Diabetic" if prob >= 0.5 else "Non-Diabetic"
	return prob, label


@app.route('/', methods=['GET', 'POST'])
def index():
	prediction = None
	probability_pct = None
	form_data = {}

	if request.method == 'POST':
		# Collect form values
		form_data = {name: request.form.get(name, '') for name in FEATURE_NAMES}
		try:
			features = build_feature_array(form_data)
			prob, label = predict_probability(features)
			prediction = label
			probability_pct = int(round(prob * 100))
		except Exception as e:
			return render_template('index.html', error=str(e), form_data=form_data)

	return render_template('index.html', prediction=prediction, probability_pct=probability_pct, form_data=form_data)


@app.route('/predict', methods=['POST'])
def predict():
	try:
		payload = request.get_json(force=True, silent=False)
		features = build_feature_array(payload)
		prob, label = predict_probability(features)
		return jsonify({
			"probability": prob,
			"prediction": label
		})
	except ValueError as ve:
		return jsonify({"error": str(ve)}), 400
	except RuntimeError as re:
		return jsonify({"error": str(re)}), 500
	except Exception as e:
		return jsonify({"error": f"Unexpected error: {e}"}), 500


if __name__ == '__main__':
	# For local development/testing
	app.run(host='0.0.0.0', port=5000, debug=True)

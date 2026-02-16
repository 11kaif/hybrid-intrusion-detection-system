from flask import Flask, render_template, request, redirect, url_for
import pandas as pd
import numpy as np
import joblib
import pickle
import os
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import custom_object_scope
from tensorflow.keras import metrics
from waitress import serve

app = Flask(__name__)

from tensorflow.keras.metrics import Metric
import tensorflow as tf

# Define and register metrics
@tf.keras.utils.register_keras_serializable()
def binary_acc(y_true, y_pred):
    return tf.keras.metrics.binary_accuracy(y_true, y_pred)

@tf.keras.utils.register_keras_serializable()
def mse_metric(y_true, y_pred):
    return tf.keras.metrics.mean_squared_error(y_true, y_pred)

CUSTOM_OBJECTS = {
    'binary_acc': binary_acc,
    'mse_metric': mse_metric,
    'binary_accuracy': binary_acc,  # Aliases for compatibility
    'mean_squared_error': mse_metric
}

def load_models():
    try:
        with tf.keras.utils.custom_object_scope(CUSTOM_OBJECTS):
            cnn = load_model('cnn_intrusion_detection.h5')
            ae = load_model('autoencoder_anomaly_detection.h5')
            return {
                'cnn': cnn,
                'autoencoder': ae,
                'threshold': np.load('ae_threshold.npy'),
                'scaler': joblib.load('scaler.pkl'),
                'feature_names': joblib.load('feature_names.pkl'),  # Added this line
                'status': 'individual_files'
            }
    except Exception as e:
        raise RuntimeError(f"Failed to load models: {str(e)}")

models = load_models()
print("✅ All models loaded successfully!")

@app.route('/')
def home():
    return render_template('index.html')

def preprocess_input(df):
    """Preprocess input data matching training pipeline"""
    try:
        # 1. One-hot encode categorical features
        df = pd.get_dummies(df, columns=['protocol_type', 'service', 'flag'])
        
        # 2. Ensure all expected features are present
        expected_features = models['feature_names']
        for feature in expected_features:
            if feature not in df.columns:
                df[feature] = 0  # Add missing features with 0 values
        
        # 3. Reorder columns to match training order
        df = df[expected_features]
        
        # 4. Scale numerical features
        return models['scaler'].transform(df)
    except Exception as e:
        raise ValueError(f"Preprocessing failed: {e}")

@app.route('/analyze', methods=['POST'])
def analyze():
    # Handle sample data case
    if 'file' not in request.files or request.files['file'].filename == '':
        # Create complete sample data with all possible feature values
        sample_data = {
    'duration': [1],
    'protocol_type': ['tcp'],
    'service': ['telnet'],
    'flag': ['SF'],
    'src_bytes': [5000],
    'dst_bytes': [100],
    'land': [0],
    'wrong_fragment': [0],
    'urgent': [0],
    'hot': [10],
    'num_failed_logins': [0],
    'logged_in': [1],
    'num_compromised': [5],
    'root_shell': [1],
    'su_attempted': [1],
    'num_root': [10],
    'num_file_creations': [5],
    'num_shells': [1],
    'num_access_files': [3],
    'num_outbound_cmds': [0],
    'is_host_login': [0],
    'is_guest_login': [0],
    'count': [50],
    'srv_count': [50],
    'serror_rate': [0.2],
    'srv_serror_rate': [0.2],
    'rerror_rate': [0.1],
    'srv_rerror_rate': [0.1],
    'same_srv_rate': [0.3],
    'diff_srv_rate': [0.4],
    'srv_diff_host_rate': [0.1],
    'dst_host_count': [100],
    'dst_host_srv_count': [100],
    'dst_host_same_srv_rate': [0.3],
    'dst_host_diff_srv_rate': [0.4],
    'dst_host_same_src_port_rate': [0.3],
    'dst_host_srv_diff_host_rate': [0.2],
    'dst_host_serror_rate': [0.2],
    'dst_host_srv_serror_rate': [0.2],
    'dst_host_rerror_rate': [0.1],
    'dst_host_srv_rerror_rate': [0.1]
}



        df = pd.DataFrame(sample_data)
    else:
        # Handle file upload case
        file = request.files['file']
        if not file.filename.endswith('.csv'):
            return redirect(url_for('home'))
        df = pd.read_csv(file)
    
    try:
        # Preprocess the data
        X = preprocess_input(df)
        X_cnn = X.reshape((X.shape[0], X.shape[1], 1))
        
        # Get predictions
        cnn_probs = models['cnn'].predict(X_cnn).flatten()
        reconstructions = models['autoencoder'].predict(X)
        mse = np.mean(np.power(X - reconstructions, 2), axis=1)
        
        # Generate results
        results = []
        for i in range(len(X)):
            if cnn_probs[i] > 0.9 or cnn_probs[i] < 0.1:
                pred = "Attack" if cnn_probs[i] > 0.5 else "Normal"
                model = "CNN"
                conf = float(cnn_probs[i])
            else:
                pred = "Attack" if mse[i] > models['threshold'] else "Normal"
                model = "Autoencoder"
                conf = float(mse[i])
            
            results.append({
                'id': i+1,
                'prediction': pred,
                'confidence': conf,
                'model_used': model
            })
        
        return render_template(
            'results.html',
            results=results,
            attack_count=sum(1 for r in results if r['prediction'] == "Attack")
        )
    
    except Exception as e:
        # Simple error handling if error.html doesn't exist
        return f"""
        <h1>Error</h1>
        <p>{str(e)}</p>
        <a href="/">Return to home</a>
        """

if __name__ == '__main__':
    # Create models directory if not exists
    os.makedirs('models', exist_ok=True)
    
    # Start production server
    print("Starting server at http://localhost:5000")
    serve(app, host='0.0.0.0', port=5000)
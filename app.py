# app.py
from flask import Flask, request, jsonify, render_template, send_file
import tensorflow as tf
import numpy as np
import cv2
import json
import os
from werkzeug.utils import secure_filename
import io

app = Flask(__name__)

# Configuration
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}

# Create upload directory
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load model and data
print("Loading car detection model...")
try:
    model = tf.keras.models.load_model('best_car_model.h5')
    print("✅ Model loaded successfully!")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    model = None

# Load class indices and specifications
try:
    with open('class_indices.json', 'r') as f:
        class_indices = json.load(f)
    class_names = {v: k for k, v in class_indices.items()}
    print("✅ Class indices loaded successfully!")
except Exception as e:
    print(f"❌ Error loading class indices: {e}")
    class_names = {}

try:
    with open('car_specifications.json', 'r') as f:
        car_specs = json.load(f)
    print("✅ Car specifications loaded successfully!")
except Exception as e:
    print(f"❌ Error loading car specifications: {e}")
    car_specs = {}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_image(image):
    """Preprocess image for model prediction"""
    # Resize to match model input
    image = cv2.resize(image, (224, 224))
    # Normalize pixel values
    image = image / 255.0
    # Add batch dimension
    image = np.expand_dims(image, axis=0)
    return image

def get_top_predictions(predictions, top_k=5):
    """Get top K predictions with confidence scores"""
    top_indices = np.argsort(predictions[0])[-top_k:][::-1]
    top_predictions = []
    
    for idx in top_indices:
        if idx in class_names:
            class_name = class_names[idx]
            confidence = float(predictions[0][idx])
            top_predictions.append({
                'class_name': class_name,
                'confidence': confidence,
                'specifications': car_specs.get(class_name, {})
            })
    
    return top_predictions

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if file and allowed_file(file.filename):
        try:
            # Read image file
            filename = secure_filename(file.filename)
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(file_path)
            
            # Read and preprocess image
            image = cv2.imread(file_path)
            if image is None:
                return jsonify({'error': 'Invalid image file'}), 400
            
            processed_image = preprocess_image(image)
            
            # Make prediction
            if model is None:
                return jsonify({'error': 'Model not loaded'}), 500
            
            predictions = model.predict(processed_image)
            
            # Get top predictions
            top_predictions = get_top_predictions(predictions, top_k=3)
            
            # Clean up uploaded file
            os.remove(file_path)
            
            return jsonify({
                'success': True,
                'predictions': top_predictions
            })
            
        except Exception as e:
            # Clean up on error
            if os.path.exists(file_path):
                os.remove(file_path)
            return jsonify({'error': f'Prediction failed: {str(e)}'}), 500
    
    return jsonify({'error': 'Invalid file type'}), 400

@app.route('/specifications/<class_name>')
def get_specifications(class_name):
    """Get detailed specifications for a car class"""
    specs = car_specs.get(class_name, {})
    if not specs:
        return jsonify({'error': 'Specifications not found'}), 404
    
    return jsonify({
        'success': True,
        'specifications': specs
    })

@app.route('/download_report', methods=['POST'])
def download_report():
    """Generate and download a detailed report"""
    data = request.json
    class_name = data.get('class_name')
    
    if not class_name or class_name not in car_specs:
        return jsonify({'error': 'Invalid class name'}), 400
    
    specs = car_specs[class_name]
    
    # Generate report content
    report_content = f"""
CAR DETAILED REPORT
{'=' * 50}

BASIC INFORMATION:
• Brand: {specs.get('brand', 'N/A')}
• Model: {specs.get('model', 'N/A')}
• Vehicle Type: {specs.get('vehicle_type', 'N/A')}
• Class ID: {specs.get('class_id', 'N/A')}

PERFORMANCE SPECIFICATIONS:
• Engine: {specs.get('engine', 'N/A')}
• Horsepower: {specs.get('horsepower', 'N/A')}
• Torque: {specs.get('torque', 'N/A')}
• Transmission: {specs.get('transmission', 'N/A')}
• Drive Type: {specs.get('drive_type', 'N/A')}

DIMENSIONS & CAPACITY:
• Passenger Capacity: {specs.get('passenger_capacity', 'N/A')}
• Fuel Type: {specs.get('fuel_type', 'N/A')}
• Fuel Efficiency: {specs.get('fuel_efficiency', 'N/A')}

PRICING & FEATURES:
• Market Price: {specs.get('market_price', 'N/A')}
• Total Images in Dataset: {specs.get('total_images', 'N/A')}

FEATURES:
{chr(10).join(['• ' + feature for feature in specs.get('features', [])])}

DESCRIPTION:
{specs.get('description', 'N/A')}

{'=' * 50}
Report generated by Car Detection System
    """
    
    return jsonify({
        'success': True,
        'report_content': report_content,
        'filename': f"{specs.get('brand', 'car')}_{specs.get('model', 'report').replace(' ', '_')}.txt"
    })

@app.route('/all_classes')
def get_all_classes():
    """Get list of all available car classes"""
    classes = []
    for class_name, specs in car_specs.items():
        classes.append({
            'class_name': class_name,
            'display_name': specs.get('model', class_name),
            'brand': specs.get('brand', 'Unknown'),
            'vehicle_type': specs.get('vehicle_type', 'Unknown')
        })
    
    return jsonify({
        'success': True,
        'classes': classes
    })

if __name__ == '__main__':
    print("\n🚗 Starting Car Detection Web Application...")
    print("📍 Access the application at: http://localhost:5000")
    app.run(debug=True, host='0.0.0.0', port=5000)
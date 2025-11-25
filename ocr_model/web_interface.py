"""
Web interface for OCR inference using Flask
"""
import os
import io
import base64
import json
from flask import Flask, request, jsonify, render_template_string
from PIL import Image
import torch

from src.inference import PrescriptionOCR


app = Flask(__name__)

# Global OCR model
ocr_model = None

HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Prescription OCR</title>
    <style>
        body { font-family: Arial, sans-serif; max-width: 800px; margin: 0 auto; padding: 20px; }
        .upload-area { border: 2px dashed #ccc; padding: 40px; text-align: center; margin: 20px 0; }
        .upload-area.dragover { border-color: #007bff; background-color: #f8f9fa; }
        .result { margin-top: 20px; padding: 20px; background-color: #f8f9fa; border-radius: 5px; }
        .image-preview { max-width: 100%; height: auto; margin: 20px 0; }
        .loading { display: none; text-align: center; margin: 20px 0; }
        .confidence { font-size: 0.9em; color: #666; }
        button { background-color: #007bff; color: white; padding: 10px 20px; border: none; border-radius: 5px; cursor: pointer; }
        button:hover { background-color: #0056b3; }
        button:disabled { background-color: #6c757d; cursor: not-allowed; }
    </style>
</head>
<body>
    <h1>🏥 Prescription OCR</h1>
    <p>Upload an image of a handwritten prescription to extract text using AI.</p>
    
    <div class="upload-area" id="uploadArea">
        <p>Drag and drop an image here, or click to select a file</p>
        <input type="file" id="imageInput" accept="image/*" style="display: none;">
        <button onclick="document.getElementById('imageInput').click()">Choose File</button>
    </div>
    
    <div class="loading" id="loading">
        <p>🔄 Processing image... Please wait.</p>
    </div>
    
    <div id="result" style="display: none;">
        <h3>📋 Extracted Text:</h3>
        <div id="extractedText" style="font-size: 18px; font-weight: bold; color: #007bff;"></div>
        <div id="confidence" class="confidence"></div>
        <img id="imagePreview" class="image-preview" style="display: none;">
    </div>

    <script>
        const uploadArea = document.getElementById('uploadArea');
        const imageInput = document.getElementById('imageInput');
        const loading = document.getElementById('loading');
        const result = document.getElementById('result');

        // Drag and drop functionality
        uploadArea.addEventListener('dragover', (e) => {
            e.preventDefault();
            uploadArea.classList.add('dragover');
        });

        uploadArea.addEventListener('dragleave', () => {
            uploadArea.classList.remove('dragover');
        });

        uploadArea.addEventListener('drop', (e) => {
            e.preventDefault();
            uploadArea.classList.remove('dragover');
            const files = e.dataTransfer.files;
            if (files.length > 0) {
                processImage(files[0]);
            }
        });

        imageInput.addEventListener('change', (e) => {
            if (e.target.files.length > 0) {
                processImage(e.target.files[0]);
            }
        });

        function processImage(file) {
            // Show loading
            loading.style.display = 'block';
            result.style.display = 'none';

            // Show image preview
            const reader = new FileReader();
            reader.onload = (e) => {
                const imagePreview = document.getElementById('imagePreview');
                imagePreview.src = e.target.result;
                imagePreview.style.display = 'block';
            };
            reader.readAsDataURL(file);

            // Prepare form data
            const formData = new FormData();
            formData.append('image', file);

            // Send to server
            fetch('/predict', {
                method: 'POST',
                body: formData
            })
            .then(response => response.json())
            .then(data => {
                loading.style.display = 'none';
                
                if (data.success) {
                    document.getElementById('extractedText').textContent = data.text || 'No text detected';
                    document.getElementById('confidence').textContent = `Confidence: ${(data.confidence * 100).toFixed(1)}%`;
                    result.style.display = 'block';
                } else {
                    alert('Error: ' + data.error);
                }
            })
            .catch(error => {
                loading.style.display = 'none';
                alert('Error processing image: ' + error);
            });
        }
    </script>
</body>
</html>
"""


@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route('/predict', methods=['POST'])
def predict():
    try:
        if 'image' not in request.files:
            return jsonify({'success': False, 'error': 'No image uploaded'})
        
        file = request.files['image']
        if file.filename == '':
            return jsonify({'success': False, 'error': 'No image selected'})
        
        # Load image
        image = Image.open(file.stream)
        
        # Make prediction
        if ocr_model is None:
            return jsonify({'success': False, 'error': 'OCR model not loaded'})
        
        text, confidence = ocr_model.predict(image, return_confidence=True)
        
        return jsonify({
            'success': True,
            'text': text,
            'confidence': confidence
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})


@app.route('/health')
def health():
    return jsonify({'status': 'healthy', 'model_loaded': ocr_model is not None})


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='OCR Web Interface')
    parser.add_argument('--model_path', type=str, required=True, help='Path to trained model')
    parser.add_argument('--host', type=str, default='127.0.0.1', help='Host address')
    parser.add_argument('--port', type=int, default=5000, help='Port number')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode')
    
    args = parser.parse_args()
    
    # Load OCR model
    global ocr_model
    print(f"Loading OCR model from {args.model_path}...")
    
    try:
        ocr_model = PrescriptionOCR(args.model_path)
        print("✅ OCR model loaded successfully!")
    except Exception as e:
        print(f"❌ Error loading OCR model: {e}")
        return 1
    
    # Start web server
    print(f"🌐 Starting web server at http://{args.host}:{args.port}")
    print("📝 Upload prescription images to extract text!")
    
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == '__main__':
    main()

# Usage:
# python web_interface.py --model_path checkpoints/best_model.pth --host 0.0.0.0 --port 5000
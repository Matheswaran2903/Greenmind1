"""
Disease Detection AI - Complete Implementation
A sustainable, explainable AI system for medical image analysis
"""

import os
import io
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import cv2
from flask import Flask, request, render_template_string, jsonify
import base64
from datetime import datetime

# ============================================
# CONFIGURATION
# ============================================

class Config:
    """Configuration parameters"""
    IMAGE_SIZE = 224
    NUM_CLASSES = 7  # HAM10000 skin lesion classes
    MODEL_PATH = 'disease_model.pth'
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Disease labels for HAM10000 dataset
    CLASS_NAMES = [
        'Actinic Keratoses',
        'Basal Cell Carcinoma',
        'Benign Keratosis',
        'Dermatofibroma',
        'Melanoma',
        'Melanocytic Nevi',
        'Vascular Lesions'
    ]
    
    # Risk levels
    RISK_LEVELS = {
        'Melanoma': 'High Risk',
        'Basal Cell Carcinoma': 'High Risk',
        'Actinic Keratoses': 'Medium Risk',
        'Vascular Lesions': 'Low Risk',
        'Dermatofibroma': 'Low Risk',
        'Benign Keratosis': 'Low Risk',
        'Melanocytic Nevi': 'Low Risk'
    }

# ============================================
# MODEL ARCHITECTURE
# ============================================

class DiseaseDetectionModel(nn.Module):
    """Efficient CNN model using transfer learning"""
    
    def __init__(self, num_classes=7, pretrained=True):
        super(DiseaseDetectionModel, self).__init__()
        
        # Use EfficientNet-B0 for sustainability (lightweight)
        self.backbone = models.efficientnet_b0(pretrained=pretrained)
        
        # Replace classifier
        num_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(num_features, num_classes)
        )
        
    def forward(self, x):
        return self.backbone(x)

# ============================================
# GRAD-CAM IMPLEMENTATION
# ============================================

class GradCAM:
    """Gradient-weighted Class Activation Mapping for XAI"""
    
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        target_layer.register_forward_hook(self.save_activation)
        target_layer.register_backward_hook(self.save_gradient)
    
    def save_activation(self, module, input, output):
        self.activations = output.detach()
    
    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()
    
    def generate_cam(self, input_image, class_idx):
        # Forward pass
        self.model.eval()
        output = self.model(input_image)
        
        # Backward pass
        self.model.zero_grad()
        class_loss = output[0, class_idx]
        class_loss.backward()
        
        # Generate CAM
        gradients = self.gradients[0]
        activations = self.activations[0]
        
        weights = torch.mean(gradients, dim=(1, 2))
        cam = torch.zeros(activations.shape[1:], dtype=torch.float32)
        
        for i, w in enumerate(weights):
            cam += w * activations[i]
        
        cam = torch.relu(cam)
        cam = cam.cpu().numpy()
        cam = cv2.resize(cam, (224, 224))
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        
        return cam

# ============================================
# IMAGE PREPROCESSING
# ============================================

def get_transform():
    """Image preprocessing pipeline"""
    return transforms.Compose([
        transforms.Resize((Config.IMAGE_SIZE, Config.IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])

def preprocess_image(image):
    """Preprocess PIL image for model input"""
    transform = get_transform()
    return transform(image).unsqueeze(0)

# ============================================
# PREDICTION ENGINE
# ============================================

class DiseasePredictor:
    """Main prediction engine with XAI"""
    
    def __init__(self):
        self.model = DiseaseDetectionModel(num_classes=Config.NUM_CLASSES)
        self.model = self.model.to(Config.DEVICE)
        self.model.eval()
        
        # Initialize with pre-trained weights if available
        if os.path.exists(Config.MODEL_PATH):
            self.model.load_state_dict(torch.load(Config.MODEL_PATH, map_location=Config.DEVICE))
        
        # Setup Grad-CAM
        target_layer = self.model.backbone.features[-1]
        self.grad_cam = GradCAM(self.model, target_layer)
    
    def predict(self, image_path):
        """Make prediction with confidence score and heatmap"""
        # Load and preprocess image
        image = Image.open(image_path).convert('RGB')
        image_tensor = preprocess_image(image).to(Config.DEVICE)
        
        # Prediction
        with torch.no_grad():
            outputs = self.model(image_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
        
        predicted_class = Config.CLASS_NAMES[predicted.item()]
        confidence_score = confidence.item()
        
        # Generate Grad-CAM heatmap
        cam = self.grad_cam.generate_cam(image_tensor, predicted.item())
        
        # Create visualization
        heatmap_img = self.create_heatmap_overlay(image, cam)
        
        return {
            'disease': predicted_class,
            'confidence': confidence_score,
            'risk_level': Config.RISK_LEVELS.get(predicted_class, 'Unknown'),
            'heatmap': heatmap_img,
            'all_probabilities': {Config.CLASS_NAMES[i]: probabilities[0][i].item() 
                                 for i in range(len(Config.CLASS_NAMES))}
        }
    
    def create_heatmap_overlay(self, original_image, cam):
        """Create heatmap overlay on original image"""
        # Convert PIL to numpy
        img_array = np.array(original_image.resize((224, 224)))
        
        # Create heatmap
        heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        
        # Overlay
        overlay = cv2.addWeighted(img_array, 0.6, heatmap, 0.4, 0)
        
        # Convert to base64 for web display
        pil_img = Image.fromarray(overlay)
        buffered = io.BytesIO()
        pil_img.save(buffered, format="PNG")
        img_str = base64.b64encode(buffered.getvalue()).decode()
        
        return f"data:image/png;base64,{img_str}"

# ============================================
# FLASK WEB APPLICATION
# ============================================

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
predictor = DiseasePredictor()

# HTML Template
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Disease Detection AI - Sustainable Healthcare</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        
        .container {
            max-width: 1200px;
            margin: 0 auto;
            background: white;
            border-radius: 20px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            overflow: hidden;
        }
        
        .header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 30px;
            text-align: center;
        }
        
        .header h1 {
            font-size: 2.5em;
            margin-bottom: 10px;
        }
        
        .header p {
            font-size: 1.1em;
            opacity: 0.9;
        }
        
        .content {
            padding: 40px;
        }
        
        .upload-section {
            text-align: center;
            padding: 40px;
            border: 3px dashed #667eea;
            border-radius: 15px;
            margin-bottom: 30px;
            background: #f8f9ff;
            transition: all 0.3s;
        }
        
        .upload-section:hover {
            border-color: #764ba2;
            background: #f0f2ff;
        }
        
        .upload-btn {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 15px 40px;
            border: none;
            border-radius: 30px;
            font-size: 1.1em;
            cursor: pointer;
            transition: transform 0.2s;
        }
        
        .upload-btn:hover {
            transform: scale(1.05);
        }
        
        .result-section {
            display: none;
            margin-top: 30px;
        }
        
        .result-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 30px;
            margin-top: 20px;
        }
        
        .result-card {
            background: #f8f9ff;
            padding: 25px;
            border-radius: 15px;
            box-shadow: 0 5px 15px rgba(0,0,0,0.1);
        }
        
        .result-card h3 {
            color: #667eea;
            margin-bottom: 15px;
            font-size: 1.3em;
        }
        
        .disease-name {
            font-size: 1.8em;
            font-weight: bold;
            color: #333;
            margin: 10px 0;
        }
        
        .confidence-bar {
            background: #e0e0e0;
            height: 30px;
            border-radius: 15px;
            overflow: hidden;
            margin: 15px 0;
        }
        
        .confidence-fill {
            height: 100%;
            background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
            display: flex;
            align-items: center;
            justify-content: center;
            color: white;
            font-weight: bold;
            transition: width 0.5s;
        }
        
        .risk-badge {
            display: inline-block;
            padding: 8px 20px;
            border-radius: 20px;
            font-weight: bold;
            margin-top: 10px;
        }
        
        .risk-high { background: #ff4444; color: white; }
        .risk-medium { background: #ffaa00; color: white; }
        .risk-low { background: #00cc66; color: white; }
        
        .heatmap-container {
            text-align: center;
        }
        
        .heatmap-container img {
            max-width: 100%;
            border-radius: 10px;
            box-shadow: 0 5px 15px rgba(0,0,0,0.2);
        }
        
        .features {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            margin: 30px 0;
        }
        
        .feature-card {
            background: #f8f9ff;
            padding: 20px;
            border-radius: 10px;
            text-align: center;
        }
        
        .feature-icon {
            font-size: 2em;
            margin-bottom: 10px;
        }
        
        .loading {
            display: none;
            text-align: center;
            padding: 40px;
        }
        
        .spinner {
            border: 4px solid #f3f3f3;
            border-top: 4px solid #667eea;
            border-radius: 50%;
            width: 50px;
            height: 50px;
            animation: spin 1s linear infinite;
            margin: 0 auto;
        }
        
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
        
        @media (max-width: 768px) {
            .result-grid {
                grid-template-columns: 1fr;
            }
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🏥 Disease Detection AI</h1>
            <p>Sustainable, Explainable AI for Healthcare</p>
        </div>
        
        <div class="content">
            <div class="upload-section">
                <h2>Upload Medical Image</h2>
                <p style="margin: 15px 0; color: #666;">Upload skin lesion or medical image for AI analysis</p>
                <input type="file" id="imageInput" accept="image/*" style="display: none;">
                <button class="upload-btn" onclick="document.getElementById('imageInput').click()">
                    📤 Select Image
                </button>
            </div>
            
            <div class="features">
                <div class="feature-card">
                    <div class="feature-icon">🌱</div>
                    <h4>Sustainable AI</h4>
                    <p>Energy-efficient model using transfer learning</p>
                </div>
                <div class="feature-card">
                    <div class="feature-icon">🔍</div>
                    <h4>Explainable AI</h4>
                    <p>Visual heatmaps show decision process</p>
                </div>
                <div class="feature-card">
                    <div class="feature-icon">⚡</div>
                    <h4>Fast Detection</h4>
                    <p>Real-time analysis in seconds</p>
                </div>
                <div class="feature-card">
                    <div class="feature-icon">🎯</div>
                    <h4>High Accuracy</h4>
                    <p>Trained on validated medical datasets</p>
                </div>
            </div>
            
            <div class="loading">
                <div class="spinner"></div>
                <p style="margin-top: 20px; color: #667eea; font-weight: bold;">Analyzing image...</p>
            </div>
            
            <div class="result-section">
                <h2 style="color: #667eea; margin-bottom: 20px;">📊 Analysis Results</h2>
                <div class="result-grid">
                    <div class="result-card">
                        <h3>Diagnosis</h3>
                        <div class="disease-name" id="diseaseName">-</div>
                        <div class="confidence-bar">
                            <div class="confidence-fill" id="confidenceBar" style="width: 0%">0%</div>
                        </div>
                        <div id="riskBadge"></div>
                        <p style="margin-top: 15px; color: #666; font-size: 0.9em;">
                            ⚠️ This is an AI-assisted diagnosis. Please consult a medical professional for confirmation.
                        </p>
                    </div>
                    
                    <div class="result-card">
                        <h3>Explainable AI Heatmap</h3>
                        <div class="heatmap-container">
                            <img id="heatmapImage" src="" alt="Heatmap">
                            <p style="margin-top: 10px; color: #666; font-size: 0.9em;">
                                Red areas indicate regions the AI focused on for diagnosis
                            </p>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    </div>
    
    <script>
        document.getElementById('imageInput').addEventListener('change', function(e) {
            const file = e.target.files[0];
            if (file) {
                uploadImage(file);
            }
        });
        
        async function uploadImage(file) {
            const formData = new FormData();
            formData.append('image', file);
            
            // Show loading
            document.querySelector('.loading').style.display = 'block';
            document.querySelector('.result-section').style.display = 'none';
            
            try {
                const response = await fetch('/predict', {
                    method: 'POST',
                    body: formData
                });
                
                const result = await response.json();
                displayResults(result);
            } catch (error) {
                alert('Error analyzing image: ' + error.message);
            } finally {
                document.querySelector('.loading').style.display = 'none';
            }
        }
        
        function displayResults(result) {
            document.querySelector('.result-section').style.display = 'block';
            
            // Update disease name
            document.getElementById('diseaseName').textContent = result.disease;
            
            // Update confidence
            const confidence = Math.round(result.confidence * 100);
            document.getElementById('confidenceBar').style.width = confidence + '%';
            document.getElementById('confidenceBar').textContent = confidence + '%';
            
            // Update risk badge
            const riskLevel = result.risk_level;
            let riskClass = 'risk-low';
            if (riskLevel.includes('High')) riskClass = 'risk-high';
            else if (riskLevel.includes('Medium')) riskClass = 'risk-medium';
            
            document.getElementById('riskBadge').innerHTML = 
                `<span class="risk-badge ${riskClass}">${riskLevel}</span>`;
            
            // Update heatmap
            document.getElementById('heatmapImage').src = result.heatmap;
            
            // Scroll to results
            document.querySelector('.result-section').scrollIntoView({ behavior: 'smooth' });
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
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400
    
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No image selected'}), 400
    
    # Save temporarily
    temp_path = 'temp_image.jpg'
    file.save(temp_path)
    
    try:
        # Make prediction
        result = predictor.predict(temp_path)
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        # Clean up
        if os.path.exists(temp_path):
            os.remove(temp_path)

# ============================================
# TRAINING FUNCTION (Optional)
# ============================================

def train_model(train_loader, num_epochs=10):
    """Train the model (for reference)"""
    model = DiseaseDetectionModel()
    model = model.to(Config.DEVICE)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        
        for images, labels in train_loader:
            images, labels = images.to(Config.DEVICE), labels.to(Config.DEVICE)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
        
        print(f'Epoch {epoch+1}/{num_epochs}, Loss: {running_loss/len(train_loader):.4f}')
    
    # Save model
    torch.save(model.state_dict(), Config.MODEL_PATH)
    print(f'Model saved to {Config.MODEL_PATH}')

# ============================================
# MAIN EXECUTION
# ============================================

if __name__ == '__main__':
    print("=" * 60)
    print("🏥 Disease Detection AI - Starting Server")
    print("=" * 60)
    print(f"Device: {Config.DEVICE}")
    print(f"Model Classes: {len(Config.CLASS_NAMES)}")
    print(f"Ready to detect: {', '.join(Config.CLASS_NAMES[:3])}...")
    print("=" * 60)
    # Run Flask app
    app.run(debug=True, host='0.0.0.0', port=5000)
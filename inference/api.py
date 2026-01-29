"""
Flask API for Cotton Crop Classifier
Endpoint: POST /predict with image file
Returns: JSON with stage, health score, and metadata
"""
from flask import Flask, request, jsonify
import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np
import io
import base64
from datetime import datetime
import os

from config.config import Config
from models.multitask_model import create_model
from utils.augmentation import AgriculturalAugmentation

app = Flask(__name__)

# Load model (global)
MODEL = None
TRANSFORM = None
DEVICE = Config.DEVICE

def load_model():
    global MODEL, TRANSFORM
    
    print("Loading model...")
    MODEL = create_model(Config)
    
    if os.path.exists(Config.MODEL_SAVE_PATH):
        checkpoint = torch.load(Config.MODEL_SAVE_PATH, map_location=DEVICE)
        MODEL.load_state_dict(checkpoint['model_state_dict'])
        print(f"✓ Model loaded from {Config.MODEL_SAVE_PATH}")
    else:
        print("⚠ No checkpoint found, using untrained model")
    
    MODEL.eval()
    TRANSFORM = AgriculturalAugmentation(is_train=False).get_val_transform()

def process_image(image_file):
    """Convert uploaded file to tensor"""
    img = Image.open(io.BytesIO(image_file)).convert('RGB')
    img_array = np.array(img)
    
    # Apply transforms
    img_tensor = TRANSFORM(image=img_array)['image']
    img_tensor = img_tensor.unsqueeze(0).to(DEVICE)
    
    return img_tensor, img

def predict(image_tensor):
    """Run inference"""
    with torch.no_grad():
        stage_logits, health_pred = MODEL(image_tensor)
        stage_probs = F.softmax(stage_logits, dim=1)
        
        # Get predictions
        pred_class = stage_logits.argmax(dim=1).item()
        confidence = stage_probs[0, pred_class].item()
        health_score = health_pred.item()
    
    return pred_class, confidence, health_score, stage_probs[0]

def determine_ripeness(stage_class, health_score):
    """Determine if crop is ripe/ready for harvest"""
    # Phase 3 (Bursting) or Phase 4 (Harvest Ready) with good health
    if stage_class == 3:  # Phase 4: Harvest Ready
        return True
    elif stage_class == 2 and health_score >= Config.HEALTH_THRESHOLD:  # Phase 3: Bursting
        return True
    return False

def create_response(pred_class, confidence, health_score, stage_probs):
    """Format API response"""
    stage_name = Config.STAGE_CLASSES[pred_class]
    is_ripped = pred_class >= 2  # Phase 3 or 4
    is_healthy = health_score >= Config.HEALTH_THRESHOLD
    is_harvest_ready = determine_ripeness(pred_class, health_score)
    
    # Stage probabilities
    stage_distribution = {}
    for i, cls in enumerate(Config.STAGE_CLASSES):
        stage_distribution[cls] = float(stage_probs[i])
    
    response = {
        "status": "success",
        "timestamp": datetime.now().isoformat(),
        "predictions": {
            "growth_stage": {
                "stage": stage_name,
                "stage_index": pred_class,
                "confidence": float(confidence),
                "all_probabilities": stage_distribution
            },
            "health_assessment": {
                "health_score": float(health_score),
                "status": "healthy" if is_healthy else "damaged",
                "threshold": Config.HEALTH_THRESHOLD,
                "is_healthy": is_healthy
            },
            "crop_status": {
                "is_ripped": is_ripped,
                "is_harvest_ready": is_harvest_ready
            }
        },
        "recommendations": generate_recommendations(pred_class, health_score, is_harvest_ready)
    }
    
    return response

def generate_recommendations(stage_class, health_score, is_harvest_ready):
    """Generate actionable recommendations for farmers"""
    recommendations = []
    
    if is_harvest_ready:
        recommendations.append("🌾 Crop is ready for harvest. Optimal harvest window: next 3-5 days.")
    elif stage_class == 0:  # Vegetative
        recommendations.append("🌱 Crop is in early growth phase. Ensure adequate irrigation and nutrients.")
    elif stage_class == 1:  # Flowering
        recommendations.append("🌸 Flowering stage. Monitor for pest activity, especially bollworms.")
    elif stage_class == 2:  # Bursting
        recommendations.append("🎯 Bursting phase. Prepare for harvest within 1-2 weeks.")
    
    if health_score < 50:
        recommendations.append("⚠️ Critical health issue detected. Immediate inspection recommended.")
        recommendations.append("📋 Check for pink bollworm, leaf curl, or nutrient deficiency.")
    elif health_score < Config.HEALTH_THRESHOLD:
        recommendations.append("⚠️ Moderate health concern. Monitor closely and consider treatment.")
    else:
        recommendations.append("✓ Crop health is good. Continue current care regimen.")
    
    return recommendations

@app.route('/health', methods=['GET'])
def health_check():
    """API health check"""
    return jsonify({
        "status": "healthy",
        "model_loaded": MODEL is not None,
        "device": str(DEVICE),
        "timestamp": datetime.now().isoformat()
    })

@app.route('/predict', methods=['POST'])
def predict_endpoint():
    """
    Main prediction endpoint
    
    Expected: multipart/form-data with 'image' field
    Returns: JSON with predictions
    """
    try:
        # Check if image is provided
        if 'image' not in request.files:
            return jsonify({
                "status": "error",
                "message": "No image file provided"
            }), 400
        
        image_file = request.files['image'].read()
        
        # Process and predict
        image_tensor, original_img = process_image(image_file)
        pred_class, confidence, health_score, stage_probs = predict(image_tensor)
        
        # Create response
        response = create_response(pred_class, confidence, health_score, stage_probs)
        
        # Optional: include base64 image in response
        if request.args.get('include_image') == 'true':
            buffered = io.BytesIO()
            original_img.save(buffered, format="JPEG")
            img_str = base64.b64encode(buffered.getvalue()).decode()
            response['image_base64'] = img_str
        
        return jsonify(response), 200
    
    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e),
            "timestamp": datetime.now().isoformat()
        }), 500

@app.route('/batch_predict', methods=['POST'])
def batch_predict():
    """
    Batch prediction endpoint
    Accepts multiple images
    """
    try:
        if 'images' not in request.files:
            return jsonify({
                "status": "error",
                "message": "No images provided"
            }), 400
        
        files = request.files.getlist('images')
        results = []
        
        for file in files:
            try:
                image_file = file.read()
                image_tensor, _ = process_image(image_file)
                pred_class, confidence, health_score, stage_probs = predict(image_tensor)
                
                result = {
                    "filename": file.filename,
                    "stage": Config.STAGE_CLASSES[pred_class],
                    "confidence": float(confidence),
                    "health_score": float(health_score),
                    "is_harvest_ready": determine_ripeness(pred_class, health_score)
                }
                results.append(result)
            except Exception as e:
                results.append({
                    "filename": file.filename,
                    "error": str(e)
                })
        
        return jsonify({
            "status": "success",
            "total_images": len(files),
            "results": results,
            "timestamp": datetime.now().isoformat()
        }), 200
    
    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500

@app.route('/model_info', methods=['GET'])
def model_info():
    """Return model information"""
    return jsonify({
        "model_name": "Cotton Crop Multi-Task Classifier",
        "backbone": Config.BACKBONE,
        "num_stages": Config.NUM_STAGES,
        "stage_classes": Config.STAGE_CLASSES,
        "health_threshold": Config.HEALTH_THRESHOLD,
        "input_size": Config.IMG_SIZE,
        "device": str(DEVICE),
        "version": "1.0.0"
    })

if __name__ == "__main__":
    # Load model on startup
    load_model()
    
    print(f"\n{'='*60}")
    print("🌾 Cotton Crop Classifier API")
    print(f"{'='*60}")
    print(f"Device: {DEVICE}")
    print(f"Model: {Config.BACKBONE}")
    print(f"\nEndpoints:")
    print("  POST /predict - Single image prediction")
    print("  POST /batch_predict - Batch prediction")
    print("  GET  /model_info - Model information")
    print("  GET  /health - Health check")
    print(f"\nStarting server on {Config.API_HOST}:{Config.API_PORT}")
    print(f"{'='*60}\n")
    
    app.run(
        host=Config.API_HOST,
        port=Config.API_PORT,
        debug=False
    )
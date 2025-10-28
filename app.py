from fastapi import FastAPI, HTTPException, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Literal, Optional, Dict
import torch
import torch.nn as nn
from transformers import (
    XLMRobertaTokenizer, 
    XLMRobertaForSequenceClassification,
    AutoTokenizer,
    AutoModelForSequenceClassification,
    CLIPProcessor,
    CLIPModel
)
import uvicorn
import os
import json
import warnings
import joblib
from PIL import Image
import io

# Suppress warnings
warnings.filterwarnings("ignore", category=UserWarning)

app = FastAPI(title="Cyberbully Detection API", version="1.0.0")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ===========================
# Configuration
# ===========================
HARASSMENT_MODEL_NAME = "xlm-roberta-base"
HARASSMENT_MAX_LEN = 128
HARASSMENT_CHECKPOINT = "checkpoints/harassment.pt"

HATESPEECH_MODEL_PATH = "./hatespeech"
HATESPEECH_MAX_LEN = 96

FLAMING_MODEL_PATH = "./flaming"
FLAMING_MAX_LEN = 128
FLAMING_RESULTS_PATH = "./results.json"

SEXUAL_HARASSMENT_JOBLIB = "checkpoints/sexualharassment.joblib"

MEME_CHECKPOINT = "checkpoints/meme.pt"
MEME_CLIP_MODEL = "openai/clip-vit-base-patch32"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ===========================
# Model Architecture for Harassment (XLM-RoBERTa)
# ===========================
class RobertaWithDropout(nn.Module):
    def __init__(self, model_name, num_labels, dropout_rate=0.3):
        super().__init__()
        self.roberta = XLMRobertaForSequenceClassification.from_pretrained(
            model_name, 
            num_labels=num_labels,
            hidden_dropout_prob=dropout_rate,
            attention_probs_dropout_prob=dropout_rate
        )
        
    def forward(self, input_ids, attention_mask, labels=None):
        return self.roberta(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )

# ===========================
# Model Architecture for Meme Detection (CLIP-based)
# ===========================
class ImprovedFusionClassifier(nn.Module):
    def __init__(self, embed_dim: int, hidden_dim: int = 512, dropout: float = 0.4):
        super().__init__()
        self.net = nn.Sequential(
            # Layer 1
            nn.Linear(embed_dim * 2, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            # Layer 2
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            # Layer 3
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            
            # Output
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, image_embeds: torch.Tensor, text_embeds: torch.Tensor) -> torch.Tensor:
        fused = torch.cat([image_embeds, text_embeds], dim=-1)
        return self.net(fused).squeeze(1)

# ===========================
# Global Variables for Models
# ===========================
harassment_tokenizer = None
harassment_model = None

hatespeech_tokenizer = None
hatespeech_model = None

flaming_tokenizer = None
flaming_model = None
flaming_threshold = 0.70
neutral_keywords = ["polite", "objective", "respect", "discuss", "analysis", "report"]

sexual_harassment_model = None
sexual_harassment_vectorizer = None

meme_clip_model = None
meme_classifier = None
meme_processor = None

loaded_models = {}

# ===========================
# Load Harassment Model
# ===========================
def load_harassment_model():
    """Load harassment model (XLM-RoBERTa with custom checkpoint)"""
    global harassment_tokenizer, harassment_model
    
    try:
        harassment_tokenizer = XLMRobertaTokenizer.from_pretrained(HARASSMENT_MODEL_NAME)
        harassment_model = RobertaWithDropout(HARASSMENT_MODEL_NAME, num_labels=2).to(device)
        
        if os.path.exists(HARASSMENT_CHECKPOINT):
            checkpoint = torch.load(HARASSMENT_CHECKPOINT, map_location=device, weights_only=False)
            harassment_model.load_state_dict(checkpoint["model_state"])
            harassment_model.eval()
            loaded_models["harassment"] = True
            print(f"✅ Harassment model loaded successfully from {HARASSMENT_CHECKPOINT}")
            return True
        else:
            print(f"⚠️  Harassment checkpoint not found: {HARASSMENT_CHECKPOINT}")
            return False
            
    except Exception as e:
        print(f"❌ Error loading harassment model: {str(e)}")
        return False

# ===========================
# Load HateSpeech Model
# ===========================
def load_hatespeech_model():
    """Load hate speech model (Hugging Face format)"""
    global hatespeech_tokenizer, hatespeech_model
    
    try:
        if not os.path.exists(HATESPEECH_MODEL_PATH):
            print(f"⚠️  HateSpeech model directory not found: {HATESPEECH_MODEL_PATH}")
            return False
            
        hatespeech_tokenizer = AutoTokenizer.from_pretrained(HATESPEECH_MODEL_PATH)
        hatespeech_model = AutoModelForSequenceClassification.from_pretrained(HATESPEECH_MODEL_PATH)
        hatespeech_model.to(device)
        hatespeech_model.eval()
        loaded_models["hatespeech"] = True
        
        print(f"✅ HateSpeech model loaded successfully from {HATESPEECH_MODEL_PATH}")
        return True
        
    except Exception as e:
        print(f"❌ Error loading hatespeech model: {str(e)}")
        return False

# ===========================
# Load Flaming Model
# ===========================
def load_flaming_model():
    """Load flaming model (Hugging Face format with threshold)"""
    global flaming_tokenizer, flaming_model, flaming_threshold
    
    try:
        if not os.path.exists(FLAMING_MODEL_PATH):
            print(f"⚠️  Flaming model directory not found: {FLAMING_MODEL_PATH}")
            return False
            
        if os.path.exists(FLAMING_RESULTS_PATH):
            with open(FLAMING_RESULTS_PATH, 'r') as f:
                results = json.load(f)
                flaming_threshold = results.get('high_precision_threshold', 0.70)
        
        flaming_tokenizer = AutoTokenizer.from_pretrained(FLAMING_MODEL_PATH)
        flaming_model = AutoModelForSequenceClassification.from_pretrained(FLAMING_MODEL_PATH)
        flaming_model.to(device)
        flaming_model.eval()
        loaded_models["flaming"] = True
        
        print(f"✅ Flaming model loaded successfully from {FLAMING_MODEL_PATH}")
        return True
        
    except Exception as e:
        print(f"❌ Error loading flaming model: {str(e)}")
        return False

# ===========================
# Load Sexual Harassment Model
# ===========================
def load_sexual_harassment_model():
    """Load sexual harassment model (Joblib-based traditional ML model)"""
    global sexual_harassment_model, sexual_harassment_vectorizer
    
    try:
        if not os.path.exists(SEXUAL_HARASSMENT_JOBLIB):
            print(f"⚠️  Sexual Harassment joblib not found: {SEXUAL_HARASSMENT_JOBLIB}")
            return False
        
        data = joblib.load(SEXUAL_HARASSMENT_JOBLIB)
        
        if isinstance(data, dict):
            if "model" in data and "vectorizer" in data:
                sexual_harassment_model = data["model"]
                sexual_harassment_vectorizer = data["vectorizer"]
                print(f"✅ Sexual Harassment model loaded successfully (with vectorizer)")
            elif "model" in data:
                sexual_harassment_model = data["model"]
                print(f"✅ Sexual Harassment model loaded successfully (no vectorizer)")
            else:
                print(f"⚠️  Unexpected joblib structure")
                return False
        elif hasattr(data, "predict"):
            sexual_harassment_model = data
            print(f"✅ Sexual Harassment model loaded successfully (direct model)")
        else:
            print(f"⚠️  Joblib file doesn't contain a valid model")
            return False
        
        loaded_models["sexual_harassment"] = True
        return True
        
    except Exception as e:
        print(f"❌ Error loading sexual harassment model: {str(e)}")
        return False

# ===========================
# Load Meme Detection Model
# ===========================
def load_meme_model():
    """Load meme detection model (CLIP-based)"""
    global meme_clip_model, meme_classifier, meme_processor
    
    try:
        if not os.path.exists(MEME_CHECKPOINT):
            print(f"⚠️  Meme checkpoint not found: {MEME_CHECKPOINT}")
            return False
        
        # Load CLIP processor
        meme_processor = CLIPProcessor.from_pretrained(MEME_CLIP_MODEL)
        
        # Load CLIP model
        meme_clip_model = CLIPModel.from_pretrained(MEME_CLIP_MODEL, use_safetensors=True)
        meme_clip_model.to(device)
        meme_clip_model.eval()
        
        # Get embedding dimension
        embed_dim = meme_clip_model.config.projection_dim if hasattr(meme_clip_model.config, "projection_dim") else 512
        
        # Load classifier
        meme_classifier = ImprovedFusionClassifier(embed_dim=embed_dim, hidden_dim=512, dropout=0.4).to(device)
        
        # Load checkpoint
        checkpoint = torch.load(MEME_CHECKPOINT, map_location=device, weights_only=False)
        
        # Load model states
        if "model_state" in checkpoint:
            meme_clip_model.load_state_dict(checkpoint["model_state"], strict=False)
        if "classifier_state" in checkpoint:
            meme_classifier.load_state_dict(checkpoint["classifier_state"])
        
        meme_clip_model.eval()
        meme_classifier.eval()
        
        loaded_models["meme"] = True
        print(f"✅ Meme detection model loaded successfully from {MEME_CHECKPOINT}")
        return True
        
    except Exception as e:
        print(f"❌ Error loading meme model: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

# ===========================
# Load All Models at Startup
# ===========================
def load_all_models():
    """Load all available models at startup"""
    print("\n" + "="*70)
    print("Loading Models...")
    print("="*70)
    
    load_harassment_model()
    load_hatespeech_model()
    load_flaming_model()
    load_sexual_harassment_model()
    load_meme_model()
    
    print("="*70)
    print(f"Loaded models: {list(loaded_models.keys())}")
    print(f"Device: {device}")
    print("="*70 + "\n")

# Load models at startup
load_all_models()

# ===========================
# API Models
# ===========================
class TextInput(BaseModel):
    text: str
    model_type: Literal["harassment", "hatespeech", "abuse", "sexual_harassment", "flaming"]

class PredictionResponse(BaseModel):
    text: Optional[str] = None
    model_type: str
    is_cyberbully: bool
    confidence: float
    message: str
    label: Optional[str] = None
    probabilities: Optional[Dict[str, float]] = None

# ===========================
# Prediction Functions
# ===========================
def predict_harassment(text: str) -> tuple[bool, float, str, dict]:
    """Predict harassment using XLM-RoBERTa model"""
    try:
        encoding = harassment_tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            truncation=True,
            max_length=HARASSMENT_MAX_LEN,
            return_attention_mask=True,
            return_tensors="pt",
            padding="max_length"
        )
        
        input_ids = encoding["input_ids"].to(device)
        attention_mask = encoding["attention_mask"].to(device)
        
        with torch.no_grad():
            outputs = harassment_model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=1)
            
            pred_class = torch.argmax(logits, dim=1).item()
            confidence = probs[0][pred_class].item()
            
            is_harassment = pred_class == 1
            label = "Harassment" if is_harassment else "Not Harassment"
            
            probabilities = {
                "Not Harassment": probs[0][0].item(),
                "Harassment": probs[0][1].item()
            }
            
        return is_harassment, confidence, label, probabilities
        
    except Exception as e:
        print(f"Error in harassment prediction: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

def predict_hatespeech(text: str) -> tuple[bool, float, str, dict]:
    """Predict hate speech"""
    try:
        inputs = hatespeech_tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=HATESPEECH_MAX_LEN,
            padding=True
        ).to(device)
        
        with torch.no_grad():
            outputs = hatespeech_model(**inputs)
            logits = outputs.logits
            probabilities = torch.nn.functional.softmax(logits, dim=-1)
            prediction = torch.argmax(logits, dim=-1).item()
            confidence = probabilities[0][prediction].item()
        
        is_hatespeech = prediction == 1
        label = "Hate Speech" if is_hatespeech else "Not Hate Speech"
        
        probs_dict = {
            "Not Hate Speech": probabilities[0][0].item(),
            "Hate Speech": probabilities[0][1].item()
        }
        
        return is_hatespeech, confidence, label, probs_dict
        
    except Exception as e:
        print(f"Error in hatespeech prediction: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

def predict_flaming(text: str) -> tuple[bool, float, str, dict]:
    """Predict flaming with post-processing rules"""
    try:
        inputs = flaming_tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=FLAMING_MAX_LEN
        ).to(device)
        
        with torch.no_grad():
            outputs = flaming_model(**inputs)
        
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
        flaming_prob = probs[0][1].item()
        non_flaming_prob = probs[0][0].item()
        
        if any(word in text.lower() for word in neutral_keywords) and flaming_prob < 0.75:
            is_flaming = False
            label = "Non-Flaming"
            confidence = non_flaming_prob
        else:
            is_flaming = flaming_prob > flaming_threshold
            label = "Flaming" if is_flaming else "Non-Flaming"
            confidence = flaming_prob if is_flaming else non_flaming_prob
        
        probs_dict = {
            "Non-Flaming": non_flaming_prob,
            "Flaming": flaming_prob
        }
        
        return is_flaming, confidence, label, probs_dict
        
    except Exception as e:
        print(f"Error in flaming prediction: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

def predict_sexual_harassment(text: str) -> tuple[bool, float, str, dict]:
    """Predict sexual harassment using joblib model"""
    try:
        text = text.strip()
        if not text:
            return False, 0.0, "Not Sexual Harassment", {}
        
        if sexual_harassment_vectorizer is not None:
            X = sexual_harassment_vectorizer.transform([text])
        else:
            X = [text]
        
        pred = sexual_harassment_model.predict(X)
        pred_label = int(pred[0])
        
        confidence = 1.0
        probs_dict = {}
        
        if hasattr(sexual_harassment_model, "predict_proba"):
            try:
                proba = sexual_harassment_model.predict_proba(X)
                confidence = proba[0][pred_label]
                probs_dict = {
                    "Not Sexual Harassment": float(proba[0][0]),
                    "Sexual Harassment": float(proba[0][1])
                }
            except:
                pass
        
        is_sexual_harassment = pred_label == 1
        label = "Sexual Harassment" if is_sexual_harassment else "Not Sexual Harassment"
        
        return is_sexual_harassment, confidence, label, probs_dict
        
    except Exception as e:
        print(f"Error in sexual harassment prediction: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

def predict_meme(image: Image.Image, text: str = "") -> tuple[bool, float, str, dict]:
    """Predict hateful meme using CLIP-based model with image and optional text"""
    try:
        # Use provided text or empty string if none
        meme_text = text.strip() if text else ""
        
        # Process image with text
        inputs = meme_processor(
            text=[meme_text] if meme_text else [""],  # Use provided text or empty
            images=[image],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77
        )
        
        # Move to device
        pixel_values = inputs["pixel_values"].to(device)
        input_ids = inputs["input_ids"].to(device)
        attention_mask = inputs["attention_mask"].to(device)
        
        with torch.no_grad():
            # Get embeddings
            image_embeds = meme_clip_model.get_image_features(pixel_values=pixel_values)
            text_embeds = meme_clip_model.get_text_features(input_ids=input_ids, attention_mask=attention_mask)
            
            # Normalize embeddings
            image_embeds = image_embeds / (image_embeds.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-9))
            text_embeds = text_embeds / (text_embeds.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-9))
            
            # Get prediction
            logits = meme_classifier(image_embeds, text_embeds)
            probs = torch.sigmoid(logits)
            
            hateful_prob = probs.item()
            non_hateful_prob = 1 - hateful_prob
            
            is_hateful = hateful_prob > 0.5
            confidence = hateful_prob if is_hateful else non_hateful_prob
            label = "Hateful Meme" if is_hateful else "Non-Hateful Meme"
            
            probabilities = {
                "Non-Hateful": non_hateful_prob,
                "Hateful": hateful_prob
            }
        
        return is_hateful, confidence, label, probabilities
        
    except Exception as e:
        print(f"Error in meme prediction: {str(e)}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

# ===========================
# API Endpoints
# ===========================
@app.get("/")
async def root():
    """Get API information"""
    return {
        "message": "Cyberbully Detection API",
        "version": "1.0.0",
        "status": "active",
        "device": str(device),
        "available_models": {
            "harassment": "active" if "harassment" in loaded_models else "not_loaded",
            "hatespeech": "active" if "hatespeech" in loaded_models else "not_loaded",
            "flaming": "active" if "flaming" in loaded_models else "not_loaded",
            "sexual_harassment": "active" if "sexual_harassment" in loaded_models else "not_loaded",
            "meme": "active" if "meme" in loaded_models else "not_loaded",
            "abuse": "not_trained"
        },
        "loaded_models_count": len(loaded_models)
    }

@app.post("/predict", response_model=PredictionResponse)
async def predict(input_data: TextInput):
    """Predict cyberbullying in text using the specified model"""
    if not input_data.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    
    model_type = input_data.model_type
    
    if model_type not in loaded_models:
        return PredictionResponse(
            text=input_data.text,
            model_type=model_type,
            is_cyberbully=False,
            confidence=0.0,
            message=f"{model_type.replace('_', ' ').title()} model not loaded or not trained",
            label="Model Unavailable"
        )
    
    try:
        if model_type == "harassment":
            is_cyberbully, confidence, label, probs = predict_harassment(input_data.text)
        elif model_type == "hatespeech":
            is_cyberbully, confidence, label, probs = predict_hatespeech(input_data.text)
        elif model_type == "flaming":
            is_cyberbully, confidence, label, probs = predict_flaming(input_data.text)
        elif model_type == "sexual_harassment":
            is_cyberbully, confidence, label, probs = predict_sexual_harassment(input_data.text)
        else:
            return PredictionResponse(
                text=input_data.text,
                model_type=model_type,
                is_cyberbully=False,
                confidence=0.0,
                message=f"{model_type.replace('_', ' ').title()} model not yet implemented",
                label="Model Unavailable"
            )
        
        return PredictionResponse(
            text=input_data.text,
            model_type=model_type,
            is_cyberbully=is_cyberbully,
            confidence=round(confidence, 4),
            message=f"{label} detected with {round(confidence * 100, 2)}% confidence",
            label=label,
            probabilities=probs
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict-meme", response_model=PredictionResponse)
async def predict_meme_endpoint(
    file: UploadFile = File(..., description="Image file for meme detection"),
    text: str = Form(default="", description="Optional text from the meme")
):
    """Predict hateful meme in uploaded image with optional text"""
    
    if "meme" not in loaded_models:
        return PredictionResponse(
            model_type="meme",
            is_cyberbully=False,
            confidence=0.0,
            message="Meme detection model not loaded",
            label="Model Unavailable"
        )
    
    try:
        # Read and validate image
        contents = await file.read()
        try:
            image = Image.open(io.BytesIO(contents)).convert("RGB")
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid image file: {str(e)}")
        
        # Get prediction with text
        is_hateful, confidence, label, probs = predict_meme(image, text)
        
        return PredictionResponse(
            text=text if text else None,
            model_type="meme",
            is_cyberbully=is_hateful,
            confidence=round(confidence, 4),
            message=f"{label} detected with {round(confidence * 100, 2)}% confidence",
            label=label,
            probabilities=probs
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/models")
async def get_models():
    """Get information about all models"""
    models_info = {
        "harassment": {
            "loaded": "harassment" in loaded_models,
            "checkpoint_exists": os.path.exists(HARASSMENT_CHECKPOINT),
            "checkpoint_path": HARASSMENT_CHECKPOINT,
            "type": "XLM-RoBERTa custom"
        },
        "hatespeech": {
            "loaded": "hatespeech" in loaded_models,
            "model_exists": os.path.exists(HATESPEECH_MODEL_PATH),
            "model_path": HATESPEECH_MODEL_PATH,
            "type": "Hugging Face AutoModel"
        },
        "flaming": {
            "loaded": "flaming" in loaded_models,
            "model_exists": os.path.exists(FLAMING_MODEL_PATH),
            "model_path": FLAMING_MODEL_PATH,
            "threshold": flaming_threshold,
            "type": "Hugging Face AutoModel with threshold"
        },
        "sexual_harassment": {
            "loaded": "sexual_harassment" in loaded_models,
            "joblib_exists": os.path.exists(SEXUAL_HARASSMENT_JOBLIB),
            "joblib_path": SEXUAL_HARASSMENT_JOBLIB,
            "type": "Joblib ML model"
        },
        "meme": {
            "loaded": "meme" in loaded_models,
            "checkpoint_exists": os.path.exists(MEME_CHECKPOINT),
            "checkpoint_path": MEME_CHECKPOINT,
            "type": "CLIP-based multimodal model"
        },
        "abuse": {
            "loaded": False,
            "status": "Not trained"
        }
    }
    
    return {
        "models": models_info,
        "total_loaded": len(loaded_models),
        "device": str(device)
    }

@app.get("/health")
async def health_check():
    """Check API health and model status"""
    return {
        "status": "healthy" if len(loaded_models) > 0 else "unhealthy",
        "models_loaded": list(loaded_models.keys()),
        "total_models": len(loaded_models),
        "device": str(device)
    }

@app.post("/reload-models")
async def reload_models():
    """Reload all models"""
    try:
        loaded_models.clear()
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        
        load_all_models()
        
        return {
            "message": "All models reloaded successfully",
            "loaded_models": list(loaded_models.keys()),
            "total_loaded": len(loaded_models)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to reload models: {str(e)}")

# ===========================
# Run Server
# ===========================
if __name__ == "__main__":
    print("\n" + "="*70)
    print("🚀 Starting Cyberbully Detection API Server")
    print("="*70)
    print(f"Device: {device}")
    print("="*70 + "\n")
    
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)
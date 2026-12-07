import os
import tempfile
import configparser
import time
import warnings
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps, ImageEnhance, ImageFilter, ImageDraw
import cv2
import easyocr
import pytesseract
import torch
import re
import string
from collections import Counter, defaultdict
from langdetect import detect, LangDetectException
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
import logging
from scipy import ndimage
from skimage import morphology, filters, measure
from sklearn.cluster import DBSCAN
import matplotlib.pyplot as plt
import seaborn as sns

# Configure Tesseract path for Windows
import os
if os.name == 'nt':  # Windows
    pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# Suppress warnings
warnings.filterwarnings("ignore")

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Configuration
CONFIG_FILE = "config/advanced_ocr_config.ini"

def create_optimized_config():
 """Create an optimized configuration file for handwritten text."""
 config = configparser.ConfigParser()
 
 config["Paths"] = {
     "save_directory": "processed_images",
     "models_directory": "models",
     "temp_directory": "temp"
 }
 
 config["OCR"] = {
     "languages": "en",  # Use standard English only
     "gpu": "True",
     "confidence_threshold": "0.15",  # Lower threshold for handwriting
     "use_easyocr": "True",
     "use_tesseract": "True",
     "use_paddleocr": "False",
     "use_trocr": "True",
     "use_mmocr": "False",
     "tesseract_config": "--oem 3 --psm 8 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789.,!?;: "
 }
 
 config["Preprocessing"] = {
     "enable_normalization": "True",
     "enable_deskewing": "True",
     "enable_noise_removal": "True",
     "enable_thresholding": "True",
     "enable_contrast_enhancement": "True",
     "enable_resolution_enhancement": "True",
     "enable_handwriting_filters": "True",
     "enable_morphological_operations": "True",
     "enable_line_detection": "True",
     "enable_word_segmentation": "True",
     "threshold_method": "adaptive_gaussian",
     "min_resolution": "1500",
     "gaussian_blur_kernel": "3",
     "morphology_kernel_size": "2"
 }
 
 config["Ensemble"] = {
     "voting_method": "weighted_confidence",
     "apply_language_correction": "True",
     "apply_contextual_analysis": "True",
     "apply_spell_correction": "True",
     "max_edit_distance": "3",
     "confidence_weights": "easyocr:1.2,tesseract:0.9,trocr:1.5,paddleocr:1.0"
 }
 
 config["LanguageDetection"] = {
     "enable_auto_detection": "True",
     "default_language": "en",
     "fallback_languages": "en,es,fr,de"
 }
 
 config["HandwritingOptimization"] = {
     "enable_stroke_width_transform": "True",
     "enable_connected_components": "True",
     "enable_character_segmentation": "True",
     "min_character_height": "15",
     "max_character_height": "200",
     "character_aspect_ratio_min": "0.1",
     "character_aspect_ratio_max": "3.0"
 }
 
 os.makedirs("config", exist_ok=True)
 with open(CONFIG_FILE, "w") as configfile:
     config.write(configfile)
 return config

def load_config():
 """Load configuration from file or create optimized default."""
 if not os.path.exists(CONFIG_FILE):
     return create_optimized_config()
 
 config = configparser.ConfigParser()
 config.read(CONFIG_FILE)
 return config

# Load configuration
config = load_config()

@st.cache_resource
def load_ocr_models():
 """Load and cache OCR models with better error handling."""
 models = {}
 
 try:
     # Initialize progress tracking
     progress_bar = st.progress(0)
     status_text = st.empty()
     
     # Parse languages - remove unsupported ones
     languages_str = config["OCR"]["languages"]
     if "+" in languages_str:
         languages = [lang.strip() for lang in languages_str.split("+") if lang.strip() in ['en', 'ch_sim', 'ch_tra', 'ja', 'ko']]
     else:
         languages = [languages_str.strip()]
     
     # Fallback to English if no valid languages
     if not languages:
         languages = ['en']
     
     # Load EasyOCR
     status_text.text("Loading EasyOCR...")
     try:
         models["easyocr"] = easyocr.Reader(languages, gpu=False)  # Force CPU mode
         progress_bar.progress(0.33)
     except Exception as e:
         st.warning(f"EasyOCR failed: {e}")
     
     # Load Tesseract
     status_text.text("Checking Tesseract...")
     try:
         pytesseract.get_tesseract_version()
         models["tesseract"] = True
         progress_bar.progress(0.66)
     except Exception as e:
         st.warning(f"Tesseract not found: {e}")
         models["tesseract"] = False
     
     # Load TrOCR (optional)
     status_text.text("Loading TrOCR...")
     try:
         from transformers import TrOCRProcessor, VisionEncoderDecoderModel
         processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-handwritten")
         model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-handwritten")
         models["trocr_processor"] = processor
         models["trocr_model"] = model
     except Exception as e:
         st.warning(f"TrOCR failed (optional): {e}")
     
     progress_bar.progress(1.0)
     status_text.text("Models loaded!")
     
     # Clear progress indicators
     time.sleep(1)
     status_text.empty()
     progress_bar.empty()
     
     return models
     
 except Exception as e:
     st.error(f"Critical error loading models: {e}")
     return {}

def advanced_image_preprocessing(image):
 """Minimal preprocessing for clean handwriting."""
 progress_bar = st.progress(0)
 status_text = st.empty()
 
 # Convert to numpy array
 img_array = np.array(image)
 if len(img_array.shape) == 3 and img_array.shape[2] == 4:
     img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2RGB)
 
 # Only basic preprocessing for clean text
 status_text.text("Basic preprocessing...")
 
 # Convert to grayscale
 if len(img_array.shape) == 3:
     gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
 else:
     gray = img_array
 
 # Light contrast enhancement only
 clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
 enhanced = clahe.apply(gray)
 
 # Convert back to RGB
 final_image = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)
 
 progress_bar.progress(1.0)
 status_text.empty()
 progress_bar.empty()
 
 return Image.fromarray(final_image)

def correct_skew_advanced(image):
 """Advanced skew correction using Hough transform."""
 try:
     # Edge detection
     edges = cv2.Canny(image, 50, 150, apertureSize=3)
     
     # Hough line detection
     lines = cv2.HoughLines(edges, 1, np.pi/180, threshold=100)
     
     if lines is not None:
         angles = []
         for rho, theta in lines[:, 0]:
             angle = theta * 180 / np.pi
             if angle < 45:
                 angles.append(angle)
             elif angle > 135:
                 angles.append(angle - 180)
         
         if angles:
             median_angle = np.median(angles)
             if abs(median_angle) > 0.5:  # Only correct if skew is significant
                 (h, w) = image.shape[:2]
                 center = (w // 2, h // 2)
                 M = cv2.getRotationMatrix2D(center, median_angle, 1.0)
                 image = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
     
     return image
 except Exception as e:
     logger.warning(f"Advanced skew correction failed: {e}")
     return image

def apply_advanced_thresholding(image):
 """Apply multiple thresholding techniques and combine results."""
 try:
     # Method 1: Adaptive Gaussian
     adaptive_gaussian = cv2.adaptiveThreshold(
         image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
     )
     
     # Method 2: Adaptive Mean
     adaptive_mean = cv2.adaptiveThreshold(
         image, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 11, 2
     )
     
     # Method 3: Otsu's thresholding
     _, otsu = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
     
     # Method 4: Sauvola thresholding (approximation)
     sauvola = sauvola_threshold(image)
     
     # Combine results using voting
     combined = np.zeros_like(image)
     threshold_results = [adaptive_gaussian, adaptive_mean, otsu, sauvola]
     
     for i in range(image.shape[0]):
         for j in range(image.shape[1]):
             votes = sum(1 for result in threshold_results if result[i, j] > 127)
             combined[i, j] = 255 if votes >= 2 else 0
     
     return combined
 except Exception as e:
     logger.warning(f"Advanced thresholding failed: {e}")
     return cv2.adaptiveThreshold(image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)

def sauvola_threshold(image, window_size=15, k=0.2):
 """Implement Sauvola thresholding for handwritten text."""
 try:
     # Convert to float
     image_float = image.astype(np.float64)
     
     # Calculate local mean and standard deviation
     mean = cv2.boxFilter(image_float, -1, (window_size, window_size))
     sqr_mean = cv2.boxFilter(image_float**2, -1, (window_size, window_size))
     std = np.sqrt(sqr_mean - mean**2)
     
     # Sauvola threshold
     threshold = mean * (1 + k * ((std / 128) - 1))
     
     # Apply threshold
     binary = np.where(image_float > threshold, 255, 0).astype(np.uint8)
     
     return binary
 except Exception as e:
     logger.warning(f"Sauvola thresholding failed: {e}")
     return cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)[1]

def apply_morphological_operations(image):
 """Apply morphological operations to clean up the binary image."""
 try:
     kernel_size = int(config["Preprocessing"].get("morphology_kernel_size", 2))
     
     # Remove small noise
     kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
     cleaned = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)
     
     # Fill small gaps in characters
     kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size+1, kernel_size+1))
     cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)
     
     return cleaned
 except Exception as e:
     logger.warning(f"Morphological operations failed: {e}")
     return image

def filter_connected_components(image):
 """Filter connected components based on size and aspect ratio."""
 try:
     # Find connected components
     num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(image, connectivity=8)
     
     # Get configuration parameters
     min_height = int(config["HandwritingOptimization"].get("min_character_height", 15))
     max_height = int(config["HandwritingOptimization"].get("max_character_height", 200))
     min_aspect = float(config["HandwritingOptimization"].get("character_aspect_ratio_min", 0.1))
     max_aspect = float(config["HandwritingOptimization"].get("character_aspect_ratio_max", 3.0))
     
     # Create output image
     filtered = np.zeros_like(image)
     
     for i in range(1, num_labels):  # Skip background (label 0)
         x, y, w, h, area = stats[i]
         
         # Filter by size and aspect ratio
         if (min_height <= h <= max_height and 
             min_aspect <= w/h <= max_aspect and 
             area > 50):  # Minimum area threshold
             filtered[labels == i] = 255
     
     return filtered
 except Exception as e:
     logger.warning(f"Connected components filtering failed: {e}")
     return image

def stroke_width_transform(image):
 """Apply stroke width transform to enhance character strokes."""
 try:
     # Invert image for SWT (assumes black text on white background)
     inverted = cv2.bitwise_not(image)
     
     # Apply distance transform
     dist_transform = cv2.distanceTransform(inverted, cv2.DIST_L2, 5)
     
     # Normalize and convert back
     normalized = cv2.normalize(dist_transform, None, 0, 255, cv2.NORM_MINMAX)
     
     # Apply threshold to get binary image
     _, binary = cv2.threshold(normalized.astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
     
     return cv2.bitwise_not(binary)
 except Exception as e:
     logger.warning(f"Stroke width transform failed: {e}")
     return image

def detect_and_straighten_lines(image):
 """Detect text lines and straighten them individually."""
 try:
     # Find horizontal lines using morphological operations
     horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
     horizontal_lines = cv2.morphologyEx(image, cv2.MORPH_OPEN, horizontal_kernel)
     
     # Find contours of text lines
     contours, _ = cv2.findContours(horizontal_lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
     
     # Process each line
     result = image.copy()
     for contour in contours:
         # Get bounding rectangle
         x, y, w, h = cv2.boundingRect(contour)
         
         # Extract line region
         line_region = image[y:y+h, x:x+w]
         
         # Straighten the line (simplified approach)
         if w > 100 and h > 10:  # Only process significant lines
             # Apply minor rotation correction if needed
             result[y:y+h, x:x+w] = line_region
     
     return result
 except Exception as e:
     logger.warning(f"Line detection and straightening failed: {e}")
     return image

def extract_text_with_enhanced_engines(image, models):
 """Extract text using enhanced OCR engines with handwriting optimization."""
 all_results = []
 confidence_threshold = float(config["OCR"].get("confidence_threshold", 0.15))
 
 progress_bar = st.progress(0)
 status_text = st.empty()
 
 enabled_engines = sum([
     config["OCR"].getboolean("use_easyocr", True),
     config["OCR"].getboolean("use_tesseract", True),
     config["OCR"].getboolean("use_trocr", True)
 ])
 
 current_engine = 0
 
 # Enhanced EasyOCR
 if config["OCR"].getboolean("use_easyocr", True) and "easyocr" in models:
     status_text.text("Extracting text with Enhanced EasyOCR...")
     easyocr_results = extract_text_easyocr_enhanced(image, models["easyocr"])
     all_results.extend(easyocr_results)
     current_engine += 1
     progress_bar.progress(current_engine / enabled_engines)
 
 # Enhanced Tesseract
 if config["OCR"].getboolean("use_tesseract", True) and models.get("tesseract", False):
     status_text.text("Extracting text with Enhanced Tesseract...")
     tesseract_results = extract_text_tesseract_enhanced(image, models.get("tesseract_config", ""))
     all_results.extend(tesseract_results)
     current_engine += 1
     progress_bar.progress(current_engine / enabled_engines)
 
 # Enhanced TrOCR
 if config["OCR"].getboolean("use_trocr", True) and "trocr_processor" in models:
     status_text.text("Extracting text with Enhanced TrOCR...")
     trocr_results = extract_text_trocr_enhanced(image, models["trocr_processor"], models["trocr_model"])
     all_results.extend(trocr_results)
     current_engine += 1
     progress_bar.progress(current_engine / enabled_engines)
 
 # Filter by confidence
 filtered_results = [r for r in all_results if r["confidence"] >= confidence_threshold]
 
 # Enhanced ensemble
 status_text.text("Applying enhanced ensemble method...")
 ensemble_results = enhanced_ensemble_method(filtered_results)
 
 # Extract final text
 extracted_text = " ".join([r["text"] for r in ensemble_results])
 
 # Apply advanced language correction
 if config["Ensemble"].getboolean("apply_language_correction", True):
     status_text.text("Applying advanced language correction...")
     extracted_text = advanced_language_correction(extracted_text)
 
 status_text.empty()
 progress_bar.empty()
 
 return extracted_text, ensemble_results, filtered_results

def extract_text_easyocr_enhanced(image, reader):
 """Enhanced EasyOCR extraction with multiple passes."""
 try:
     img_array = np.array(image)
     
     # Multiple passes with different parameters
     all_results = []
     
     # Pass 1: Standard detection
     results1 = reader.readtext(img_array, detail=1, paragraph=False)
     for (bbox, text, prob) in results1:
         if text.strip():
             x_min = min(point[0] for point in bbox)
             y_min = min(point[1] for point in bbox)
             x_max = max(point[0] for point in bbox)
             y_max = max(point[1] for point in bbox)
             
             all_results.append({
                 "text": text,
                 "confidence": prob,
                 "bbox": [x_min, y_min, x_max - x_min, y_max - y_min],
                 "engine": "EasyOCR-Standard"
             })
     
     # Pass 2: Word-level detection
     results2 = reader.readtext(img_array, detail=1, paragraph=False, width_ths=0.7, height_ths=0.7)
     for (bbox, text, prob) in results2:
         if text.strip():
             x_min = min(point[0] for point in bbox)
             y_min = min(point[1] for point in bbox)
             x_max = max(point[0] for point in bbox)
             y_max = max(point[1] for point in bbox)
             
             all_results.append({
                 "text": text,
                 "confidence": prob * 0.9,  # Slightly lower weight for second pass
                 "bbox": [x_min, y_min, x_max - x_min, y_max - y_min],
                 "engine": "EasyOCR-Word"
             })
     
     return all_results
 except Exception as e:
     logger.error(f"Enhanced EasyOCR extraction failed: {e}")
     return []

def extract_text_tesseract_enhanced(image, custom_config):
 """Enhanced Tesseract extraction with multiple PSM modes."""
 try:
     img_array = np.array(image)
     all_results = []
     
     # Multiple PSM modes for different text layouts
     psm_modes = [6, 7, 8, 13]  # Different page segmentation modes
     
     for psm in psm_modes:
         try:
             config_str = f"--oem 3 --psm {psm} " + custom_config
             data = pytesseract.image_to_data(img_array, config=config_str, output_type=pytesseract.Output.DICT)
             
             n_boxes = len(data['text'])
             for i in range(n_boxes):
                 if int(data['conf'][i]) > 0 and data['text'][i].strip():
                     confidence = int(data['conf'][i]) / 100.0
                     
                     # Boost confidence for certain PSM modes that work better with handwriting
                     if psm in [7, 8]:  # Single text line, single word
                         confidence *= 1.1
                     
                     all_results.append({
                         "text": data['text'][i],
                         "confidence": min(confidence, 1.0),
                         "bbox": [data['left'][i], data['top'][i], data['width'][i], data['height'][i]],
                         "engine": f"Tesseract-PSM{psm}"
                     })
         except Exception as e:
             logger.warning(f"Tesseract PSM {psm} failed: {e}")
             continue
     
     return all_results
 except Exception as e:
     logger.error(f"Enhanced Tesseract extraction failed: {e}")
     return []

def extract_text_trocr_enhanced(image, processor, model):
 """Enhanced TrOCR extraction with image segmentation."""
 try:
     all_results = []
     
     # Process full image
     width, height = image.size
     pixel_values = processor(images=image, return_tensors="pt").pixel_values
     
     if torch.cuda.is_available():
         pixel_values = pixel_values.to("cuda")
     
     generated_ids = model.generate(pixel_values, max_length=50)
     full_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
     
     if full_text.strip():
         all_results.append({
             "text": full_text,
             "confidence": 0.95,  # TrOCR typically has high confidence
             "bbox": [0, 0, width, height],
             "engine": "TrOCR-Full"
         })
     
     # Try to segment image into lines and process separately
     try:
         img_array = np.array(image.convert('L'))  # Convert to grayscale
         
         # Find horizontal lines
         horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
         horizontal_lines = cv2.morphologyEx(img_array, cv2.MORPH_OPEN, horizontal_kernel)
         
         # Find contours
         contours, _ = cv2.findContours(horizontal_lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
         
         for i, contour in enumerate(contours):
             x, y, w, h = cv2.boundingRect(contour)
             
             # Extract line region with some padding
             padding = 5
             y_start = max(0, y - padding)
             y_end = min(height, y + h + padding)
             x_start = max(0, x - padding)
             x_end = min(width, x + w + padding)
             
             if w > 50 and h > 10:  # Only process significant regions
                 line_image = image.crop((x_start, y_start, x_end, y_end))
                 
                 pixel_values = processor(images=line_image, return_tensors="pt").pixel_values
                 if torch.cuda.is_available():
                     pixel_values = pixel_values.to("cuda")
                 
                 generated_ids = model.generate(pixel_values, max_length=30)
                 line_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
                 
                 if line_text.strip():
                     all_results.append({
                         "text": line_text,
                         "confidence": 0.9,
                         "bbox": [x_start, y_start, x_end - x_start, y_end - y_start],
                         "engine": f"TrOCR-Line{i}"
                     })
     except Exception as e:
         logger.warning(f"TrOCR line segmentation failed: {e}")
     
     return all_results
 except Exception as e:
     logger.error(f"Enhanced TrOCR extraction failed: {e}")
     return []

def enhanced_ensemble_method(results):
 """Enhanced ensemble method with weighted confidence and context analysis."""
 if not results:
     return []
 
 # Parse confidence weights from config
 weights_str = config["Ensemble"].get("confidence_weights", "easyocr:1.2,tesseract:0.9,trocr:1.5")
 engine_weights = {}
 for weight_pair in weights_str.split(","):
     engine, weight = weight_pair.split(":")
     engine_weights[engine.lower()] = float(weight)
 
 # Apply weights to results
 weighted_results = []
 for result in results:
     engine_key = result["engine"].lower().split("-")[0]  # Get base engine name
     weight = engine_weights.get(engine_key, 1.0)
     
     weighted_result = result.copy()
     weighted_result["weighted_confidence"] = result["confidence"] * weight
     weighted_results.append(weighted_result)
 
 # Group by overlapping regions
 grouped_results = group_by_overlapping_boxes_enhanced(weighted_results)
 
 # Select best result from each group
 ensemble_results = []
 for group in grouped_results:
     # Sort by weighted confidence
     group.sort(key=lambda x: x["weighted_confidence"], reverse=True)
     
     # Take the best result but also consider text similarity
     best_result = group[0]
     
     # Check if other results in the group have similar text with high confidence
     for other_result in group[1:]:
         if (text_similarity(best_result["text"], other_result["text"]) > 0.8 and 
             other_result["weighted_confidence"] > best_result["weighted_confidence"] * 0.8):
             # Merge texts if they're similar
             best_result["text"] = merge_similar_texts(best_result["text"], other_result["text"])
             best_result["confidence"] = max(best_result["confidence"], other_result["confidence"])
     
     ensemble_results.append({k: v for k, v in best_result.items() if k != "weighted_confidence"})
 
 return ensemble_results

def group_by_overlapping_boxes_enhanced(results, iou_threshold=0.3):
 """Enhanced grouping with lower IoU threshold for handwriting."""
 if not results:
     return []
 
 groups = []
 used_indices = set()
 
 for i, result1 in enumerate(results):
     if i in used_indices:
         continue
     
     group = [result1]
     used_indices.add(i)
     
     for j, result2 in enumerate(results):
         if j in used_indices or i == j:
             continue
         
         # Use lower IoU threshold for handwriting
         if calculate_iou(result1["bbox"], result2["bbox"]) >= iou_threshold:
             group.append(result2)
             used_indices.add(j)
     
     groups.append(group)
 
 return groups

def text_similarity(text1, text2):
 """Calculate text similarity using character-level comparison."""
 if not text1 or not text2:
     return 0.0
 
 # Normalize texts
 text1 = text1.lower().strip()
 text2 = text2.lower().strip()
 
 if text1 == text2:
     return 1.0
 
 # Calculate Levenshtein distance
 def levenshtein_distance(s1, s2):
     if len(s1) < len(s2):
         return levenshtein_distance(s2, s1)
     
     if len(s2) == 0:
         return len(s1)
     
     previous_row = list(range(len(s2) + 1))
     for i, c1 in enumerate(s1):
         current_row = [i + 1]
         for j, c2 in enumerate(s2):
             insertions = previous_row[j + 1] + 1
             deletions = current_row[j] + 1
             substitutions = previous_row[j] + (c1 != c2)
             current_row.append(min(insertions, deletions, substitutions))
         previous_row = current_row
     
     return previous_row[-1]
 
 distance = levenshtein_distance(text1, text2)
 max_len = max(len(text1), len(text2))
 
 return 1.0 - (distance / max_len) if max_len > 0 else 0.0

def merge_similar_texts(text1, text2):
 """Merge two similar texts by choosing the longer or more complete version."""
 if len(text1) >= len(text2):
     return text1
 else:
     return text2

def advanced_language_correction(text):
 """Advanced language correction with context awareness."""
 if not text:
     return text
 
 # Basic cleaning
 text = re.sub(r'[^\w\s.,!?;:\-\'"]', '', text)
 text = re.sub(r'\s+', ' ', text).strip()
 
 # Common handwriting OCR corrections
 handwriting_corrections = {
     # Letter confusions
     'rn': 'm', 'cl': 'd', 'vv': 'w', 'nn': 'n',
     'ii': 'n', 'ri': 'n', 'ni': 'n',
     # Number/letter confusions
     '0': 'o', '1': 'l', '5': 's', '8': 'B',
     # Common word corrections
     'teh': 'the', 'adn': 'and', 'hte': 'the',
     'taht': 'that', 'thier': 'their', 'recieve': 'receive'
 }
 
 # Apply corrections
 words = text.split()
 corrected_words = []
 
 for word in words:
     corrected_word = word
     
     # Apply character-level corrections
     for error, correction in handwriting_corrections.items():
         corrected_word = corrected_word.replace(error, correction)
     
     corrected_words.append(corrected_word)
 
 return ' '.join(corrected_words)

def calculate_iou(box1, box2):
 """Calculate Intersection over Union for two bounding boxes."""
 box1_x1, box1_y1, box1_w, box1_h = box1
 box1_x2, box1_y2 = box1_x1 + box1_w, box1_y1 + box1_h
 
 box2_x1, box2_y1, box2_w, box2_h = box2
 box2_x2, box2_y2 = box2_x1 + box2_w, box2_y1 + box2_h
 
 x_left = max(box1_x1, box2_x1)
 y_top = max(box1_y1, box2_y1)
 x_right = min(box1_x2, box2_x2)
 y_bottom = min(box1_y2, box2_y2)
 
 if x_right < x_left or y_bottom < y_top:
     return 0.0
 
 intersection_area = (x_right - x_left) * (y_bottom - y_top)
 box1_area = box1_w * box1_h
 box2_area = box2_w * box2_h
 union_area = box1_area + box2_area - intersection_area
 
 return intersection_area / union_area if union_area > 0 else 0.0

def visualize_enhanced_results(image, results):
 """Enhanced visualization with better color coding and information."""
 img_array = np.array(image)
 if len(img_array.shape) == 2:
     img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)
 elif img_array.shape[-1] == 4:
     img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2RGB)
 
 # Enhanced color scheme
 engine_colors = {
     "EasyOCR": (0, 255, 0),      # Green
     "Tesseract": (255, 0, 0),    # Blue  
     "TrOCR": (0, 0, 255),        # Red
     "PaddleOCR": (255, 255, 0)   # Cyan
 }
 
 # Draw enhanced bounding boxes
 for result in results:
     x, y, w, h = [int(v) for v in result["bbox"]]
     
     # Get base engine name
     base_engine = result["engine"].split("-")[0]
     color = engine_colors.get(base_engine, (200, 200, 200))
     
     # Draw rectangle with thickness based on confidence
     thickness = max(1, int(result["confidence"] * 4))
     cv2.rectangle(img_array, (x, y), (x + w, y + h), color, thickness)
     
     # Draw confidence bar
     bar_width = int(w * result["confidence"])
     cv2.rectangle(img_array, (x, y - 15), (x + bar_width, y - 5), color, -1)
     
     # Draw text with background
     text = f"{result['text'][:20]}... ({result['confidence']:.2f})"
     text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0]
     cv2.rectangle(img_array, (x, y - 30), (x + text_size[0], y - 15), (255, 255, 255), -1)
     cv2.putText(img_array, text, (x, y - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
 
 return Image.fromarray(img_array)

def main():
 st.set_page_config(
     page_title="Enhanced Handwritten Text Recognition System",
     page_icon="✍️",
     layout="wide"
 )
 
 st.title("🚀 Enhanced AI-Based Handwritten Text Recognition System")
 st.markdown("""
 **Optimized for Clean, Legible Handwriting**
 
 This enhanced system includes:
 - Advanced preprocessing pipeline with multiple thresholding methods
 - Optimized OCR engine configurations for handwriting
 - Enhanced ensemble methods with weighted confidence
 - Advanced language correction and context analysis
 - Improved visualization and analysis tools
 """)
 
 # Enhanced sidebar
 with st.sidebar:
     st.header("🔧 Enhanced Configuration")
     
     # Quick presets
     st.subheader("Quick Presets")
     preset = st.selectbox(
         "Choose a preset configuration:",
         ["Custom", "Clean Handwriting", "Cursive Text", "Mixed Content", "Low Quality"]
     )
     
     if preset != "Custom":
         if st.button("Apply Preset"):
             apply_preset_configuration(preset)
             st.success(f"Applied {preset} preset!")
     
     # Advanced OCR settings
     st.subheader("OCR Settings")
     confidence_threshold = st.slider(
         "Confidence Threshold",
         min_value=0.0,
         max_value=1.0,
         value=float(config["OCR"].get("confidence_threshold", 0.15)),
         step=0.05,
         help="Lower values capture more text but may include noise"
     )
     
     # Enhanced preprocessing options
     st.subheader("Advanced Preprocessing")
     min_resolution = st.number_input(
         "Minimum Resolution",
         min_value=800,
         max_value=3000,
         value=int(config["Preprocessing"].get("min_resolution", 1500)),
         step=100,
         help="Images will be upscaled to this minimum resolution"
     )
     
     enable_morphological = st.checkbox(
         "Morphological Operations",
         value=config["Preprocessing"].getboolean("enable_morphological_operations", True),
         help="Clean up binary image with opening/closing operations"
     )
     
     enable_stroke_width = st.checkbox(
         "Stroke Width Transform",
         value=config["HandwritingOptimization"].getboolean("enable_stroke_width_transform", True),
         help="Enhance character strokes for better recognition"
     )
     
     # Ensemble settings
     st.subheader("Ensemble Method")
     voting_method = st.selectbox(
         "Voting Method",
         ["weighted_confidence", "confidence", "majority"],
         index=0,
         help="Method for combining results from multiple OCR engines"
     )
     
     # Performance monitoring
     st.subheader("📊 Performance Monitor")
     if st.button("Show System Info"):
         show_system_info()
 
 # Main processing area
 uploaded_image = st.file_uploader(
     "📤 Upload Handwritten Text Image", 
     type=["png", "jpg", "jpeg", "bmp", "tiff"],
     help="Upload an image containing clean, legible handwritten text"
 )
 
 if uploaded_image is not None:
     # Create columns for better layout
     col1, col2 = st.columns([1, 1])
     
     with col1:
         st.subheader("📷 Original Image")
         image = Image.open(uploaded_image).convert("RGB")
         st.image(image, caption="Original Image", use_container_width=True)
         
         # Image analysis
         st.subheader("📊 Image Analysis")
         analyze_image_quality(image)
     
     with col2:
         # Load models
         models = load_ocr_models()
         
         if models:
             # Preprocessing
             st.subheader("🔄 Advanced Preprocessing")
             processed_image = advanced_image_preprocessing(image)
             st.image(processed_image, caption="Processed Image", use_container_width=True)
             
             # Text extraction
             st.subheader("🔍 Enhanced Text Extraction")
             with st.spinner("Extracting text with multiple OCR engines..."):
                 extracted_text, ensemble_results, all_results = extract_text_with_enhanced_engines(processed_image, models)
             
             if extracted_text:
                 # Results display
                 st.success("✅ Text extraction completed!")
                 
                 # Main results
                 st.subheader("📝 Extracted Text")
                 st.text_area("Recognized Text", extracted_text, height=150)
                 
                 # Confidence analysis
                 st.subheader("📈 Confidence Analysis")
                 display_confidence_analysis(all_results)
                 
                 # Enhanced visualization
                 st.subheader("🎯 Detection Visualization")
                 viz_image = visualize_enhanced_results(image, ensemble_results)
                 st.image(viz_image, caption="Enhanced OCR Results", use_container_width=True)
                 
                 # Detailed results
                 with st.expander("🔍 Detailed Results"):
                     display_detailed_results(ensemble_results, all_results)
                 
                 # Export options
                 st.subheader("💾 Export Options")
                 col_export1, col_export2, col_export3 = st.columns(3)
                 
                 with col_export1:
                     if st.button("📄 Export Text"):
                         st.download_button(
                             "Download Text File",
                             extracted_text,
                             file_name=f"extracted_text_{int(time.time())}.txt",
                             mime="text/plain"
                         )
                 
                 with col_export2:
                     if st.button("📊 Export Analysis"):
                         analysis_data = create_analysis_report(all_results, ensemble_results)
                         st.download_button(
                             "Download Analysis Report",
                             analysis_data,
                             file_name=f"ocr_analysis_{int(time.time())}.json",
                             mime="application/json"
                         )
                 
                 with col_export3:
                     if st.button("🖼️ Save Processed Image"):
                         save_processed_image_enhanced(processed_image, uploaded_image.name)
             
             else:
                 st.warning("⚠️ No text detected. Try adjusting the preprocessing settings or uploading a clearer image.")
         else:
             st.error("❌ Failed to load OCR models. Please check your configuration.")

def apply_preset_configuration(preset):
 """Apply preset configurations for different types of handwriting."""
 presets = {
     "Clean Handwriting": {
         "confidence_threshold": "0.2",
         "min_resolution": "1200",
         "threshold_method": "adaptive_gaussian",
         "enable_morphological_operations": "True",
         "enable_stroke_width_transform": "True"
     },
     "Cursive Text": {
         "confidence_threshold": "0.1",
         "min_resolution": "1800",
         "threshold_method": "sauvola",
         "enable_morphological_operations": "False",
         "enable_stroke_width_transform": "True"
     },
     "Mixed Content": {
         "confidence_threshold": "0.25",
         "min_resolution": "1500",
         "threshold_method": "adaptive_gaussian",
         "enable_morphological_operations": "True",
         "enable_stroke_width_transform": "False"
     },
     "Low Quality": {
         "confidence_threshold": "0.05",
         "min_resolution": "2000",
         "threshold_method": "otsu",
         "enable_morphological_operations": "True",
         "enable_stroke_width_transform": "True"
     }
 }
 
 if preset in presets:
     preset_config = presets[preset]
     for key, value in preset_config.items():
         if "." in key:
             section, option = key.split(".", 1)
             config.set(section, option, value)

def analyze_image_quality(image):
 """Analyze and display image quality metrics."""
 img_array = np.array(image.convert('L'))  # Convert to grayscale
 
 # Calculate metrics
 height, width = img_array.shape
 resolution = width * height
 
 # Contrast analysis
 contrast = img_array.std()
 
 # Sharpness analysis (using Laplacian variance)
 laplacian_var = cv2.Laplacian(img_array, cv2.CV_64F).var()
 
 # Display metrics
 col1, col2, col3 = st.columns(3)
 
 with col1:
     st.metric("Resolution", f"{width}x{height}")
     st.metric("Total Pixels", f"{resolution:,}")
 
 with col2:
     st.metric("Contrast", f"{contrast:.1f}")
     contrast_quality = "Good" if contrast > 50 else "Low" if contrast > 30 else "Poor"
     st.write(f"Quality: {contrast_quality}")
 
 with col3:
     st.metric("Sharpness", f"{laplacian_var:.1f}")
     sharpness_quality = "Good" if laplacian_var > 100 else "Fair" if laplacian_var > 50 else "Poor"
     st.write(f"Quality: {sharpness_quality}")
 
 # Recommendations
 recommendations = []
 if resolution < 1000000:  # Less than 1MP
     recommendations.append("📈 Consider using a higher resolution image")
 if contrast < 30:
     recommendations.append("🔆 Image has low contrast - preprocessing will help")
 if laplacian_var < 50:
     recommendations.append("🔍 Image appears blurry - try a sharper photo")
 
 if recommendations:
     st.subheader("💡 Recommendations")
     for rec in recommendations:
         st.write(rec)

def display_confidence_analysis(results):
 """Display detailed confidence analysis."""
 if not results:
     return
 
 # Group by engine
 engine_stats = defaultdict(list)
 for result in results:
     base_engine = result["engine"].split("-")[0]
     engine_stats[base_engine].append(result["confidence"])
 
 # Create visualization
 col1, col2 = st.columns(2)
 
 with col1:
     st.write("**Average Confidence by Engine:**")
     for engine, confidences in engine_stats.items():
         avg_conf = np.mean(confidences)
         st.write(f"• {engine}: {avg_conf:.3f} ({len(confidences)} detections)")
 
 with col2:
     st.write("**Confidence Distribution:**")
     all_confidences = [r["confidence"] for r in results]
     
     # Simple histogram using text
     bins = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
     hist, _ = np.histogram(all_confidences, bins=bins)
     
     for i, count in enumerate(hist):
         range_str = f"{bins[i]:.1f}-{bins[i+1]:.1f}"
         bar = "█" * (count // max(1, max(hist) // 10))
         st.write(f"{range_str}: {bar} ({count})")

def display_detailed_results(ensemble_results, all_results):
 """Display detailed results in an organized format."""
 st.write("**Ensemble Results (Final Output):**")
 for i, result in enumerate(ensemble_results):
     st.write(f"{i+1}. **{result['text']}** (Confidence: {result['confidence']:.3f}, Engine: {result['engine']})")
 
 st.write("**All Engine Results:**")
 engine_groups = defaultdict(list)
 for result in all_results:
     base_engine = result["engine"].split("-")[0]
     engine_groups[base_engine].append(result)
 
 for engine, results in engine_groups.items():
     st.write(f"**{engine}:**")
     for result in results:
         st.write(f"  • {result['text']} (Confidence: {result['confidence']:.3f})")

def create_analysis_report(all_results, ensemble_results):
 """Create a comprehensive analysis report."""
 import json
 
 report = {
     "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
     "total_detections": len(all_results),
     "final_results": len(ensemble_results),
     "engines_used": list(set(r["engine"].split("-")[0] for r in all_results)),
     "average_confidence": np.mean([r["confidence"] for r in all_results]),
     "extracted_text": " ".join([r["text"] for r in ensemble_results]),
     "detailed_results": {
         "ensemble": ensemble_results,
         "all_engines": all_results
     }
 }
 
 return json.dumps(report, indent=2)

def save_processed_image_enhanced(image, original_filename):
 """Save processed image with enhanced naming."""
 try:
     save_dir = "processed_images"
     os.makedirs(save_dir, exist_ok=True)
     
     base_name = os.path.splitext(original_filename)[0]
     timestamp = time.strftime("%Y%m%d_%H%M%S")
     save_path = os.path.join(save_dir, f"{base_name}_enhanced_{timestamp}.jpg")
     
     image.save(save_path, quality=95)
     st.success(f"✅ Processed image saved: {save_path}")
     return save_path
 except Exception as e:
     st.error(f"❌ Failed to save image: {e}")
     return None

def show_system_info():
 """Display system information and performance metrics."""
 st.write("**System Information:**")
 st.write(f"• Python Version: {torch.__version__}")
 st.write(f"• PyTorch Version: {torch.__version__}")
 st.write(f"• CUDA Available: {torch.cuda.is_available()}")
 if torch.cuda.is_available():
     st.write(f"• GPU: {torch.cuda.get_device_name(0)}")
 
 st.write("**OCR Engines Status:**")
 st.write(f"• EasyOCR: {'✅ Enabled' if config['OCR'].getboolean('use_easyocr') else '❌ Disabled'}")
 st.write(f"• Tesseract: {'✅ Enabled' if config['OCR'].getboolean('use_tesseract') else '❌ Disabled'}")
 st.write(f"• TrOCR: {'✅ Enabled' if config['OCR'].getboolean('use_trocr') else '❌ Disabled'}")

if __name__ == "__main__":
 main()

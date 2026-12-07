"""
General Handwritten Text Extractor

This application extracts handwritten text from images using AI-powered OCR.
It uses advanced image preprocessing techniques to improve accuracy.

Author: Manus AI
Date: May 2025
"""

import warnings
warnings.filterwarnings("ignore")

import os
import tempfile
import configparser
import time
import numpy as np
import pandas as pd # Keep pandas for potential future use, though not strictly needed now
import streamlit as st
from PIL import Image, ImageOps, ImageEnhance
import cv2
import easyocr
# Remove fuzzywuzzy as it's no longer needed for matching
# from fuzzywuzzy import fuzz, process 

# Configuration
CONFIG_FILE = "config.ini"

def create_default_config():
    """Create a default configuration file if it doesn't exist."""
    config = configparser.ConfigParser()
    # Removed Paths section as database_path is no longer needed
    # Keep save_directory for processed images
    config["Paths"] = {
        "save_directory": "processed_images"
    }
    config["OCR"] = {
        "languages": "en",
        "gpu": "True",
        "confidence_threshold": "0.35" # Default lowered slightly for general text
    }
    config["Preprocessing"] = {
        "enable_normalization": "True",
        "enable_deskewing": "True",
        "enable_noise_removal": "True",
        "enable_thresholding": "True",
        "enable_contrast_enhancement": "True",
        "threshold_method": "adaptive"  # "otsu", "adaptive", or "binary"
    }
    # Removed TextMatching section
    
    with open(CONFIG_FILE, "w") as configfile:
        config.write(configfile)
    return config

def load_config():
    """Load configuration from file or create default if not exists."""
    if not os.path.exists(CONFIG_FILE):
        return create_default_config()
    
    config = configparser.ConfigParser()
    config.read(CONFIG_FILE)
    
    # Ensure all sections exist, add if missing from older config
    if not config.has_section("Paths"):
        config.add_section("Paths")
        config.set("Paths", "save_directory", "processed_images")
    if not config.has_section("OCR"):
        config.add_section("OCR")
        config.set("OCR", "languages", "en")
        config.set("OCR", "gpu", "True")
        config.set("OCR", "confidence_threshold", "0.35")
    if not config.has_section("Preprocessing"):
        config.add_section("Preprocessing")
        config.set("Preprocessing", "enable_normalization", "True")
        config.set("Preprocessing", "enable_deskewing", "True")
        config.set("Preprocessing", "enable_noise_removal", "True")
        config.set("Preprocessing", "enable_thresholding", "True")
        config.set("Preprocessing", "enable_contrast_enhancement", "True")
        config.set("Preprocessing", "threshold_method", "adaptive")
        
    # Remove TextMatching section if it exists from old config
    if config.has_section("TextMatching"):
        config.remove_section("TextMatching")
        
    return config

# Load configuration
config = load_config()

# Cache the OCR model to avoid reloading on every run
@st.cache_resource
def load_ocr_model():
    """Load and cache the OCR model."""
    languages = config["OCR"]["languages"].split(",")
    use_gpu = config["OCR"].getboolean("gpu", fallback=True)
    try:
        return easyocr.Reader(languages, gpu=use_gpu)
    except Exception as e:
        st.error(f"Failed to load OCR model: {e}. Ensure CUDA drivers are installed if using GPU.")
        st.stop()

# Image Preprocessing Functions (Keep all as they are useful for general OCR)
def normalize_image(image):
    """Normalize the image pixel values."""
    if not config["Preprocessing"].getboolean("enable_normalization", fallback=True):
        return image
    
    img_array = np.array(image)
    # Ensure image is in a format OpenCV understands (e.g., convert RGBA to RGB)
    if img_array.shape[-1] == 4:
        img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2RGB)
        
    normalized = cv2.normalize(img_array, None, 0, 255, cv2.NORM_MINMAX)
    return Image.fromarray(normalized)

def deskew_image(image):
    """Correct skew in the image."""
    if not config["Preprocessing"].getboolean("enable_deskewing", fallback=True):
        return image
    
    try:
        img_gray = ImageOps.grayscale(image)
        img_array = np.array(img_gray)
        
        # Threshold the image to get binary representation
        _, thresh = cv2.threshold(img_array, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Find contours
        coords = np.column_stack(np.where(thresh > 0))
        if len(coords) <= 10:  # Not enough points to determine skew
            return image
            
        angle = cv2.minAreaRect(coords)[-1]
        if angle < -45:
            angle = -(90 + angle)
        else:
            angle = -angle
            
        (h, w) = img_array.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        
        # Use the original image (not grayscale) for rotation to preserve color
        original_img_array = np.array(image)
        if original_img_array.shape[-1] == 4:
             original_img_array = cv2.cvtColor(original_img_array, cv2.COLOR_RGBA2RGB)
             
        rotated = cv2.warpAffine(original_img_array, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        return Image.fromarray(rotated)
    except Exception as e:
        # If deskewing fails, return original image
        # st.warning(f"Deskewing failed: {e}")
        return image

def enhance_resolution(image):
    """Enhance image resolution for better OCR."""
    # Basic check for minimum size, can be made more sophisticated
    min_size = 50 # Minimum width/height
    if image.width < min_size or image.height < min_size:
         factor = max(min_size / image.width, min_size / image.height, 1.0) # Ensure factor is at least 1
         new_size = (int(image.width * factor), int(image.height * factor))
         return image.resize(new_size, Image.LANCZOS)
    return image

def remove_noise(image):
    """Remove noise from the image."""
    if not config["Preprocessing"].getboolean("enable_noise_removal", fallback=True):
        return image
    
    img_array = np.array(image)
    if img_array.shape[-1] == 4:
        img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2RGB)
        
    if len(img_array.shape) == 3:  # Color image
        denoised = cv2.fastNlMeansDenoisingColored(img_array, None, 10, 10, 7, 15)
    else:  # Grayscale image
        denoised = cv2.fastNlMeansDenoising(img_array, None, 10, 7, 21)
    return Image.fromarray(denoised)

def enhance_contrast(image):
    """Enhance contrast in the image."""
    if not config["Preprocessing"].getboolean("enable_contrast_enhancement", fallback=True):
        return image
    
    enhancer = ImageEnhance.Contrast(image)
    return enhancer.enhance(1.5)  # Increase contrast by 50%

def apply_thresholding(image):
    """Apply thresholding to the image."""
    if not config["Preprocessing"].getboolean("enable_thresholding", fallback=True):
        # If thresholding is disabled, ensure image is RGB for EasyOCR
        img_array = np.array(image)
        if len(img_array.shape) == 2: # Grayscale
             img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)
        elif img_array.shape[-1] == 4: # RGBA
             img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2RGB)
        return Image.fromarray(img_array)
    
    # Convert to grayscale first
    try:
        gray_image = ImageOps.grayscale(image)
    except ValueError:
         # Handle cases where image might already be grayscale or has alpha
         img_array_temp = np.array(image)
         if len(img_array_temp.shape) == 3 and img_array_temp.shape[2] == 4:
             gray_image = Image.fromarray(cv2.cvtColor(img_array_temp, cv2.COLOR_RGBA2GRAY))
         elif len(img_array_temp.shape) == 2:
             gray_image = image # Already grayscale
         else:
             gray_image = ImageOps.grayscale(image) # Try again
             
    img_array = np.array(gray_image)
    
    threshold_method = config["Preprocessing"].get("threshold_method", "adaptive")
    
    try:
        if threshold_method == "otsu":
            _, binary = cv2.threshold(img_array, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        elif threshold_method == "adaptive":
            binary = cv2.adaptiveThreshold(img_array, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                          cv2.THRESH_BINARY, 11, 2)
        else: # Binary
            _, binary = cv2.threshold(img_array, 127, 255, cv2.THRESH_BINARY)
    except cv2.error as e:
         st.warning(f"Thresholding failed ({threshold_method}): {e}. Returning non-thresholded image.")
         # Convert original image to RGB if needed
         img_array_orig = np.array(image)
         if len(img_array_orig.shape) == 2:
             binary_rgb = cv2.cvtColor(img_array_orig, cv2.COLOR_GRAY2RGB)
         elif img_array_orig.shape[-1] == 4:
             binary_rgb = cv2.cvtColor(img_array_orig, cv2.COLOR_RGBA2RGB)
         else:
             binary_rgb = img_array_orig
         return Image.fromarray(binary_rgb)

    # Convert back to RGB for EasyOCR
    binary_rgb = cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB)
    return Image.fromarray(binary_rgb)

def preprocess_image(image):
    """Apply a series of preprocessing steps to improve OCR accuracy."""
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    steps = 6
    current_step = 0
    
    status_text.text("Normalizing image...")
    image = normalize_image(image)
    current_step += 1
    progress_bar.progress(current_step / steps)
    
    status_text.text("Enhancing resolution...")
    image = enhance_resolution(image)
    current_step += 1
    progress_bar.progress(current_step / steps)
    
    status_text.text("Enhancing contrast...")
    image = enhance_contrast(image)
    current_step += 1
    progress_bar.progress(current_step / steps)
    
    status_text.text("Removing noise...")
    image = remove_noise(image)
    current_step += 1
    progress_bar.progress(current_step / steps)
    
    status_text.text("Deskewing image...")
    image = deskew_image(image)
    current_step += 1
    progress_bar.progress(current_step / steps)
    
    status_text.text("Applying thresholding...")
    image = apply_thresholding(image)
    current_step += 1
    progress_bar.progress(current_step / steps)
    
    status_text.text("Preprocessing complete!")
    time.sleep(0.5)
    status_text.empty()
    progress_bar.empty()
    
    return image

def extract_text(image):
    """Extract text from the image using OCR."""
    try:
        with st.spinner("Extracting text using AI OCR..."):
            reader = load_ocr_model()
            # Convert image to format EasyOCR expects (ensure RGB)
            img_array = np.array(image)
            if len(img_array.shape) == 2:
                img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)
            elif img_array.shape[-1] == 4:
                img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2RGB)
                
            results = reader.readtext(img_array)
            
            confidence_threshold = float(config["OCR"].get("confidence_threshold", 0.35))
            filtered_results = [result for result in results if result[2] >= confidence_threshold]
            
            if not filtered_results:
                return "", []
            
            # Return combined text and detailed results
            texts = [result[1] for result in filtered_results]
            return " ".join(texts), filtered_results
            
    except Exception as e:
        st.error(f"OCR Error: {e}")
        return "", []

# Removed load_ad_database function
# Removed find_matching_ads function

def save_processed_image(image, filename):
    """Save the processed image to the specified directory."""
    save_dir = config["Paths"].get("save_directory", "processed_images")
    os.makedirs(save_dir, exist_ok=True)
    
    # Create a safe filename
    base, ext = os.path.splitext(filename)
    safe_filename = f"{base}_processed{ext if ext else '.png'}"
    save_path = os.path.join(save_dir, safe_filename)
    
    try:
        image.save(save_path)
        return save_path
    except Exception as e:
        st.error(f"Failed to save processed image: {e}")
        return None

def visualize_ocr_results(image, ocr_results):
    """Visualize OCR detection results on the image."""
    if not ocr_results:
        return image
    
    img_cv = np.array(image)
    if len(img_cv.shape) == 2:
        img_cv = cv2.cvtColor(img_cv, cv2.COLOR_GRAY2RGB)
    elif img_cv.shape[-1] == 4:
        img_cv = cv2.cvtColor(img_cv, cv2.COLOR_RGBA2RGB)
        
    for (bbox, text, prob) in ocr_results:
        try:
            (top_left, top_right, bottom_right, bottom_left) = bbox
            top_left = tuple(map(int, top_left))
            bottom_right = tuple(map(int, bottom_right))
            
            cv2.rectangle(img_cv, top_left, bottom_right, (0, 255, 0), 2)
            
            text_pos = (top_left[0], top_left[1] - 10)
            if text_pos[1] < 10: # Adjust if text goes off the top
                text_pos = (top_left[0], top_left[1] + 15)
                
            cv2.putText(img_cv, f"{text} ({prob:.2f})", text_pos, 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (36, 255, 12), 2)
        except Exception as e:
            # st.warning(f"Could not draw bounding box for: {text} - {e}")
            pass # Continue drawing other boxes
            
    return Image.fromarray(img_cv)

def main():
    """Main application function."""
    st.set_page_config(
        page_title="General Text Extractor",
        page_icon="✍️",
        layout="wide"
    )
    
    st.title("✍️ General Handwritten Text Extractor")
    st.subheader("Extract any handwritten text from images using AI OCR")
    
    # Initialize session state for processed images
    if "processed_images" not in st.session_state:
        st.session_state.processed_images = []
        
    # Sidebar for configuration
    with st.sidebar:
        st.header("Configuration")
        
        # OCR settings
        st.subheader("OCR Settings")
        confidence_threshold = st.slider(
            "Confidence Threshold", 
            min_value=0.0, 
            max_value=1.0, 
            value=float(config["OCR"].get("confidence_threshold", 0.35)),
            step=0.05
        )
        
        # Preprocessing settings
        st.subheader("Preprocessing")
        enable_normalization = st.checkbox("Enable Normalization", value=config["Preprocessing"].getboolean("enable_normalization", True))
        enable_deskewing = st.checkbox("Enable Deskewing", value=config["Preprocessing"].getboolean("enable_deskewing", True))
        enable_noise_removal = st.checkbox("Enable Noise Removal", value=config["Preprocessing"].getboolean("enable_noise_removal", True))
        enable_thresholding = st.checkbox("Enable Thresholding", value=config["Preprocessing"].getboolean("enable_thresholding", True))
        enable_contrast_enhancement = st.checkbox("Enable Contrast Enhancement", value=config["Preprocessing"].getboolean("enable_contrast_enhancement", True))
        threshold_method = st.selectbox(
            "Thresholding Method",
            options=["adaptive", "otsu", "binary"],
            index=["adaptive", "otsu", "binary"].index(config["Preprocessing"].get("threshold_method", "adaptive"))
        )
        
        # Removed Text Matching settings section
        
        # Save configuration button
        if st.button("Save Configuration"):
            # Update config object
            config["OCR"]["confidence_threshold"] = str(confidence_threshold)
            config["Preprocessing"]["enable_normalization"] = str(enable_normalization)
            config["Preprocessing"]["enable_deskewing"] = str(enable_deskewing)
            config["Preprocessing"]["enable_noise_removal"] = str(enable_noise_removal)
            config["Preprocessing"]["enable_thresholding"] = str(enable_thresholding)
            config["Preprocessing"]["enable_contrast_enhancement"] = str(enable_contrast_enhancement)
            config["Preprocessing"]["threshold_method"] = threshold_method
            
            # Remove TextMatching section if it exists
            if config.has_section("TextMatching"):
                 config.remove_section("TextMatching")
                 
            # Save to file
            try:
                with open(CONFIG_FILE, "w") as configfile:
                    config.write(configfile)
                st.success("Configuration saved successfully!")
            except Exception as e:
                st.error(f"Failed to save configuration: {e}")

    # Main area for image upload and results
    uploaded_image = st.file_uploader("Upload an image containing handwritten text", type=["png", "jpg", "jpeg", "bmp", "tiff"])

    if uploaded_image is not None:
        # Check if image has already been processed in this session
        if uploaded_image.name in st.session_state.processed_images:
            st.info(f"Image '{uploaded_image.name}' already processed in this session. Upload a new image or restart the session.")
            return
            
        st.subheader("Original Image")
        image = Image.open(uploaded_image).convert("RGB") # Ensure RGB
        st.image(image, caption="Original Uploaded Image", use_column_width=True)
        
        st.subheader("Preprocessing")
        processed_image = preprocess_image(image)
        st.image(processed_image, caption="Processed Image", use_column_width=True)
        
        st.subheader("Text Extraction")
        extracted_text, ocr_results = extract_text(processed_image)
        
        if not extracted_text:
            st.warning("No text detected in the image.")
        else:
            st.write("**Extracted Text:**")
            st.text_area("Detected Text", extracted_text, height=150)
            
            # Visualize OCR results on the *original* image for clarity
            st.subheader("OCR Detection Visualization")
            visualization = visualize_ocr_results(image, ocr_results)
            st.image(visualization, caption="OCR Detection Results on Original Image", use_column_width=True)
            
            # Save processed image
            save_path = save_processed_image(processed_image, uploaded_image.name)
            if save_path:
                st.success(f"Processed image saved to: {save_path}")
            
            # Add to processed images to prevent reprocessing
            st.session_state.processed_images.append(uploaded_image.name)

if __name__ == "__main__":
    main()


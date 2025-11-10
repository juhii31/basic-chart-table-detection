import os
import json
import re
import sys
from typing import List, Dict, Any, Tuple, Optional

import fitz  # PyMuPDF
import cv2
import numpy as np
import pytesseract
from PIL import Image
from collections import Counter


# ---------------------------------------------------
# Helpers
# ---------------------------------------------------

def convert_pix_to_np(pix: fitz.Pixmap) -> np.ndarray:
    """Convert PyMuPDF pixmap -> OpenCV BGR image."""
    mode = "RGB" if pix.n < 4 else "RGBA"
    img = Image.frombytes(mode, [pix.width, pix.height], pix.samples)
    if mode == "RGBA":
        img = img.convert("RGB")
    arr = np.array(img)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def bbox_area(bbox):
    x0, y0, x1, y1 = bbox
    return max(0, x1 - x0) * max(0, y1 - y0)


def iou(b1, b2):
    x0 = max(b1[0], b2[0])
    y0 = max(b1[1], b2[1])
    x1 = min(b1[2], b2[2])
    y1 = min(b1[3], b2[3])
    inter = bbox_area((x0, y0, x1, y1))
    if inter <= 0:
        return 0.0
    union = bbox_area(b1) + bbox_area(b2) - inter
    if union <= 0:
        return 0.0
    return inter / union


def merge_overlapping_boxes(boxes: List[List[int]], iou_threshold: float = 0.3) -> List[List[int]]:
    """Merge overlapping bounding boxes."""
    if not boxes:
        return []
    
    # Convert to [x0, y0, x1, y1] format
    boxes_xyxy = []
    for box in boxes:
        x, y, w, h = box
        boxes_xyxy.append([x, y, x + w, y + h])
    
    merged = []
    used = [False] * len(boxes_xyxy)
    
    for i, box1 in enumerate(boxes_xyxy):
        if used[i]:
            continue
        
        current_box = box1[:]
        used[i] = True
        
        # Try to merge with other boxes
        changed = True
        while changed:
            changed = False
            for j, box2 in enumerate(boxes_xyxy):
                if used[j] or i == j:
                    continue
                if iou(current_box, box2) > iou_threshold:
                    # Merge boxes
                    x0 = min(current_box[0], box2[0])
                    y0 = min(current_box[1], box2[1])
                    x1 = max(current_box[2], box2[2])
                    y1 = max(current_box[3], box2[3])
                    current_box = [x0, y0, x1, y1]
                    used[j] = True
                    changed = True
        
        # Convert back to [x, y, w, h]
        x, y, x1, y1 = current_box
        merged.append([x, y, x1 - x, y1 - y])
    
    return merged


# ---------------------------------------------------
# TABLE detection - Multiple Methods
# ---------------------------------------------------

def detect_tables_morphology(img_bgr: np.ndarray) -> List[List[int]]:
    """
    Method 1: Morphology-based detection for bordered tables.
    Returns table boxes in image coords as [x, y, w, h].
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    
    thr = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV,
        15, 10
    )
    
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40))
    
    h_lines = cv2.morphologyEx(thr, cv2.MORPH_OPEN, h_kernel, iterations=2)
    v_lines = cv2.morphologyEx(thr, cv2.MORPH_OPEN, v_kernel, iterations=2)
    
    table_mask = cv2.add(h_lines, v_lines)
    contours, _ = cv2.findContours(table_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    h_img, w_img = gray.shape
    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        area = w * h
        if area < 0.002 * w_img * h_img:
            continue
        if w < 60 or h < 40:
            continue
        boxes.append([x, y, w, h])
    
    return boxes


def detect_tables_ocr(img_bgr: np.ndarray) -> List[List[int]]:
    """
    Method 2: OCR-based detection for borderless tables.
    Uses Tesseract to detect aligned text blocks that form tables.
    """
    try:
        # Get OCR data with bounding boxes
        crop_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        ocr_data = pytesseract.image_to_data(crop_rgb, output_type=pytesseract.Output.DICT)
        
        h_img, w_img = img_bgr.shape[:2]
        text_boxes = []
        
        n_boxes = len(ocr_data['text'])
        for i in range(n_boxes):
            text = ocr_data['text'][i].strip()
            if text and int(ocr_data['conf'][i]) > 30:
                x = ocr_data['left'][i]
                y = ocr_data['top'][i]
                w = ocr_data['width'][i]
                h = ocr_data['height'][i]
                text_boxes.append((x, y, w, h, text))
        
        if len(text_boxes) < 3:
            return []
        
        # Group text boxes by vertical alignment (rows)
        rows = []
        current_row = [text_boxes[0]]
        y_threshold = 10
        
        for box in text_boxes[1:]:
            _, y, _, _, _ = box
            last_y = current_row[-1][1]
            if abs(y - last_y) < y_threshold:
                current_row.append(box)
            else:
                if len(current_row) >= 2:  # At least 2 columns
                    rows.append(current_row)
                current_row = [box]
        
        if len(current_row) >= 2:
            rows.append(current_row)
        
        # If we have multiple rows with multiple columns, it's likely a table
        if len(rows) >= 2:
            # Find bounding box of all rows
            all_x = []
            all_y = []
            all_x_end = []
            all_y_end = []
            
            for row in rows:
                for x, y, w, h, _ in row:
                    all_x.append(x)
                    all_y.append(y)
                    all_x_end.append(x + w)
                    all_y_end.append(y + h)
            
            x0 = min(all_x)
            y0 = min(all_y)
            x1 = max(all_x_end)
            y1 = max(all_y_end)
            
            # Filter by size
            area = (x1 - x0) * (y1 - y0)
            if area > 0.01 * w_img * h_img and (x1 - x0) > 60 and (y1 - y0) > 40:
                return [[x0, y0, x1 - x0, y1 - y0]]
        
        return []
    except Exception:
        return []


def detect_tables_grid_pattern(img_bgr: np.ndarray) -> List[List[int]]:
    """
    Method 3: Grid pattern detection for tables with partial borders.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    
    # Detect lines using Hough transform
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    
    # Detect horizontal lines
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1))
    horizontal_lines = cv2.morphologyEx(edges, cv2.MORPH_OPEN, horizontal_kernel)
    
    # Detect vertical lines
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 25))
    vertical_lines = cv2.morphologyEx(edges, cv2.MORPH_OPEN, vertical_kernel)
    
    # Combine
    grid = cv2.add(horizontal_lines, vertical_lines)
    
    # Find contours
    contours, _ = cv2.findContours(grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    h_img, w_img = gray.shape
    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        area = w * h
        if area < 0.002 * w_img * h_img:
            continue
        if w < 60 or h < 40:
            continue
        boxes.append([x, y, w, h])
    
    return boxes


def detect_tables_multiple_methods(img_bgr: np.ndarray) -> List[Dict[str, Any]]:
    """
    Combines all table detection methods and returns unified results.
    Returns list of dicts with bbox and confidence.
    """
    all_boxes = []
    
    # Method 1: Morphology
    boxes1 = detect_tables_morphology(img_bgr)
    for box in boxes1:
        all_boxes.append((box, 0.8))  # Higher confidence for morphology
    
    # Method 2: OCR
    boxes2 = detect_tables_ocr(img_bgr)
    for box in boxes2:
        all_boxes.append((box, 0.7))  # Medium confidence for OCR
    
    # Method 3: Grid pattern
    boxes3 = detect_tables_grid_pattern(img_bgr)
    for box in boxes3:
        all_boxes.append((box, 0.75))  # Medium-high confidence
    
    if not all_boxes:
        return []
    
    # Extract just boxes for merging
    boxes_only = [box for box, _ in all_boxes]
    merged_boxes = merge_overlapping_boxes(boxes_only, iou_threshold=0.3)
    
    # Create result with average confidence
    results = []
    for box in merged_boxes:
        # Find overlapping original boxes to compute average confidence
        x, y, w, h = box
        box_xyxy = [x, y, x + w, y + h]
        confidences = []
        for orig_box, conf in all_boxes:
            orig_xyxy = [orig_box[0], orig_box[1], orig_box[0] + orig_box[2], orig_box[1] + orig_box[3]]
            if iou(box_xyxy, orig_xyxy) > 0.1:
                confidences.append(conf)
        
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0.5
        results.append({
            "bbox": box,
            "confidence": round(avg_confidence, 2)
        })
    
    return results


# ---------------------------------------------------
# CHART detection - Multiple Methods
# ---------------------------------------------------

def detect_charts_edge_based(img_bgr: np.ndarray) -> List[List[int]]:
    """
    Method 1: Edge-based detection for charts.
    Improved to catch more chart types with lower thresholds.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    
    # Use multiple edge detection thresholds
    edges1 = cv2.Canny(gray, 50, 150)
    edges2 = cv2.Canny(gray, 30, 100)  # More sensitive
    
    # Combine edges
    edges = cv2.bitwise_or(edges1, edges2)
    
    # Dilate to connect nearby edges
    kernel = np.ones((3, 3), np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=1)
    
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h_img, w_img = gray.shape
    
    figure_boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        area = w * h
        # Lower threshold to catch smaller charts
        if area < 0.005 * w_img * h_img:
            continue
        aspect = w / float(h) if h > 0 else 0
        # More lenient aspect ratio
        if aspect < 0.15 or aspect > 6.0:
            continue
        # Minimum size check
        if w < 40 or h < 40:
            continue
        figure_boxes.append([x, y, w, h])
    
    return figure_boxes


def detect_charts_contour_based(img_bgr: np.ndarray) -> List[List[int]]:
    """
    Method 2: Contour-based detection for filled chart regions.
    Improved to catch more chart types.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h_img, w_img = gray.shape
    
    # Try multiple thresholding methods
    figure_boxes = []
    
    # Method 2a: OTSU threshold
    _, thresh1 = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh1 = cv2.bitwise_not(thresh1)
    contours1, _ = cv2.findContours(thresh1, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Method 2b: Adaptive threshold
    thresh2 = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, 
                                     cv2.THRESH_BINARY_INV, 11, 2)
    contours2, _ = cv2.findContours(thresh2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Combine contours
    all_contours = list(contours1) + list(contours2)
    
    for c in all_contours:
        x, y, w, h = cv2.boundingRect(c)
        area = w * h
        # Lower threshold
        if area < 0.005 * w_img * h_img:
            continue
        aspect = w / float(h) if h > 0 else 0
        # More lenient aspect ratio
        if aspect < 0.15 or aspect > 6.0:
            continue
        if w < 40 or h < 40:
            continue
        figure_boxes.append([x, y, w, h])
    
    return figure_boxes


def detect_charts_ocr(img_bgr: np.ndarray) -> List[List[int]]:
    """
    Method 3: OCR-based detection using Tesseract.
    Looks for chart-related keywords and numerical patterns.
    """
    try:
        crop_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        
        # Get detailed OCR data
        ocr_data = pytesseract.image_to_data(crop_rgb, output_type=pytesseract.Output.DICT)
        
        # Get full text
        text = pytesseract.image_to_string(crop_rgb)
        text_low = text.lower()
        
        chart_keywords = [
            "chart", "graph", "figure", "plot", "diagram",
            "axis", "axes", "x-axis", "y-axis",
            "bar", "line", "pie", "scatter", "histogram",
            "legend", "data", "series"
        ]
        
        has_chart_keyword = any(kw in text_low for kw in chart_keywords)
        
        # Check for numerical patterns (common in charts)
        numbers = re.findall(r'\d+\.?\d*', text)
        digit_ratio = len(''.join(numbers)) / max(1, len(text.replace(' ', '')))
        
        # Check for percentage signs
        has_percent = '%' in text
        
        # If we have chart indicators, try to find the region
        if has_chart_keyword or (digit_ratio > 0.1 and has_percent) or digit_ratio > 0.15:
            h_img, w_img = img_bgr.shape[:2]
            
            # Find bounding box of all text
            n_boxes = len(ocr_data['text'])
            if n_boxes == 0:
                return []
            
            x_coords = []
            y_coords = []
            x_end_coords = []
            y_end_coords = []
            
            for i in range(n_boxes):
                if int(ocr_data['conf'][i]) > 30:
                    x = ocr_data['left'][i]
                    y = ocr_data['top'][i]
                    w = ocr_data['width'][i]
                    h = ocr_data['height'][i]
                    x_coords.append(x)
                    y_coords.append(y)
                    x_end_coords.append(x + w)
                    y_end_coords.append(y + h)
            
            if x_coords:
                x0 = min(x_coords)
                y0 = min(y_coords)
                x1 = max(x_end_coords)
                y1 = max(y_end_coords)
                
                # Expand box slightly to include chart graphics
                margin = 20
                x0 = max(0, x0 - margin)
                y0 = max(0, y0 - margin)
                x1 = min(w_img, x1 + margin)
                y1 = min(h_img, y1 + margin)
                
                area = (x1 - x0) * (y1 - y0)
                if area > 0.01 * w_img * h_img:
                    return [[x0, y0, x1 - x0, y1 - y0]]
        
        return []
    except Exception:
        return []


def detect_charts_color_based(img_bgr: np.ndarray) -> List[List[int]]:
    """
    Method 4: Color-based detection for charts with distinct color regions.
    Improved to catch more chart types.
    """
    h_img, w_img = img_bgr.shape[:2]
    
    # Convert to HSV for better color analysis
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    
    # Find regions with distinct colors (not just white/gray)
    # Create mask for non-white/non-gray regions (more lenient)
    lower_white = np.array([0, 0, 180])  # Lower threshold
    upper_white = np.array([180, 50, 255])  # More lenient
    mask = cv2.inRange(hsv, lower_white, upper_white)
    mask = cv2.bitwise_not(mask)
    
    # Morphological operations to connect nearby regions
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    
    # Find contours of colored regions
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    figure_boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        area = w * h
        # Lower threshold
        if area < 0.005 * w_img * h_img:
            continue
        aspect = w / float(h) if h > 0 else 0
        # More lenient aspect ratio
        if aspect < 0.15 or aspect > 6.0:
            continue
        if w < 40 or h < 40:
            continue
        figure_boxes.append([x, y, w, h])
    
    return figure_boxes


def detect_charts_axis_grid(img_bgr: np.ndarray) -> List[List[int]]:
    """
    Method 5: Detect charts by looking for axis lines and grid patterns.
    Many charts have horizontal/vertical grid lines or axis lines.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h_img, w_img = gray.shape
    
    # Detect lines using Hough transform
    edges = cv2.Canny(gray, 50, 150)
    
    # Detect horizontal lines (for x-axis and grid)
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (w_img // 10, 1))
    horizontal_lines = cv2.morphologyEx(edges, cv2.MORPH_OPEN, horizontal_kernel)
    
    # Detect vertical lines (for y-axis and grid)
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, h_img // 10))
    vertical_lines = cv2.morphologyEx(edges, cv2.MORPH_OPEN, vertical_kernel)
    
    # Combine to find grid/axis patterns
    grid = cv2.add(horizontal_lines, vertical_lines)
    
    # Find regions with grid patterns
    contours, _ = cv2.findContours(grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    figure_boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        area = w * h
        if area < 0.005 * w_img * h_img:
            continue
        aspect = w / float(h) if h > 0 else 0
        if aspect < 0.15 or aspect > 6.0:
            continue
        if w < 40 or h < 40:
            continue
        figure_boxes.append([x, y, w, h])
    
    return figure_boxes


def detect_charts_multiple_methods(img_bgr: np.ndarray) -> List[Dict[str, Any]]:
    """
    Combines all chart detection methods and returns unified results.
    """
    all_boxes = []
    
    # Method 1: Edge-based
    boxes1 = detect_charts_edge_based(img_bgr)
    for box in boxes1:
        all_boxes.append((box, 0.7))
    
    # Method 2: Contour-based
    boxes2 = detect_charts_contour_based(img_bgr)
    for box in boxes2:
        all_boxes.append((box, 0.65))
    
    # Method 3: OCR-based
    boxes3 = detect_charts_ocr(img_bgr)
    for box in boxes3:
        all_boxes.append((box, 0.75))  # Higher confidence for OCR-based
    
    # Method 4: Color-based
    boxes4 = detect_charts_color_based(img_bgr)
    for box in boxes4:
        all_boxes.append((box, 0.6))
    
    # Method 5: Axis/Grid-based
    boxes5 = detect_charts_axis_grid(img_bgr)
    for box in boxes5:
        all_boxes.append((box, 0.7))  # Good confidence for axis-based detection
    
    if not all_boxes:
        return []
    
    # Extract just boxes for merging
    boxes_only = [box for box, _ in all_boxes]
    merged_boxes = merge_overlapping_boxes(boxes_only, iou_threshold=0.3)
    
    # Create result with average confidence
    results = []
    for box in merged_boxes:
        x, y, w, h = box
        box_xyxy = [x, y, x + w, y + h]
        confidences = []
        for orig_box, conf in all_boxes:
            orig_xyxy = [orig_box[0], orig_box[1], orig_box[0] + orig_box[2], orig_box[1] + orig_box[3]]
            if iou(box_xyxy, orig_xyxy) > 0.1:
                confidences.append(conf)
        
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0.5
        results.append({
            "bbox": box,
            "confidence": round(avg_confidence, 2)
        })
    
    return results


# ---------------------------------------------------
# CHART TYPE CLASSIFICATION
# ---------------------------------------------------

def classify_chart_type(img_bgr: np.ndarray, box: List[int]) -> str:
    """
    Classifies chart type: bar, line, pie, scatter, area, histogram, or "chart" (fallback).
    Uses visual features and OCR text analysis.
    """
    x, y, w, h = box
    crop = img_bgr[y:y + h, x:x + w]
    if crop.size == 0:
        return "chart"
    
    crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    
    # OCR text analysis
    try:
        text = pytesseract.image_to_string(crop_rgb)
        text_low = text.lower()
        
        # Check for explicit chart type mentions
        if any(kw in text_low for kw in ["bar chart", "bar graph", "bars"]):
            return "bar"
        if any(kw in text_low for kw in ["line chart", "line graph", "trend"]):
            return "line"
        if any(kw in text_low for kw in ["pie chart", "pie graph", "sector"]):
            return "pie"
        if any(kw in text_low for kw in ["scatter", "scatter plot", "correlation"]):
            return "scatter"
        if any(kw in text_low for kw in ["area chart", "area graph", "stacked"]):
            return "area"
        if any(kw in text_low for kw in ["histogram", "frequency", "distribution"]):
            return "histogram"
    except Exception:
        pass
    
    # Visual feature analysis
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    h_crop, w_crop = gray.shape
    
    # Detect horizontal lines (bar charts, histograms)
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (w_crop // 4, 1))
    horizontal_lines = cv2.morphologyEx(gray, cv2.MORPH_OPEN, horizontal_kernel)
    h_line_count = np.sum(horizontal_lines > 0) / (w_crop * h_crop)
    
    # Detect vertical lines (bar charts, histograms)
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, h_crop // 4))
    vertical_lines = cv2.morphologyEx(gray, cv2.MORPH_OPEN, vertical_kernel)
    v_line_count = np.sum(vertical_lines > 0) / (w_crop * h_crop)
    
    # Detect circles/arcs (pie charts)
    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT, 1, min(h_crop, w_crop) // 4,
        param1=50, param2=30, minRadius=min(h_crop, w_crop) // 8,
        maxRadius=min(h_crop, w_crop) // 2
    )
    has_circle = circles is not None and len(circles[0]) > 0
    
    # Detect connected lines (line charts)
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=min(h_crop, w_crop) // 10,
                            minLineLength=min(h_crop, w_crop) // 4, maxLineGap=10)
    has_connected_lines = lines is not None and len(lines) >= 3
    
    # Detect points (scatter plots)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    small_contours = [c for c in contours if cv2.contourArea(c) < (w_crop * h_crop) * 0.01]
    has_many_points = len(small_contours) > 10
    
    # Classification logic
    if has_circle:
        return "pie"
    
    if has_connected_lines and not has_many_points:
        # Check if filled (area chart)
        filled_ratio = np.sum(gray < 200) / (w_crop * h_crop)
        if filled_ratio > 0.3:
            return "area"
        return "line"
    
    if has_many_points and not has_connected_lines:
        return "scatter"
    
    if (h_line_count > 0.05 or v_line_count > 0.05) and not has_connected_lines:
        # Check if vertical bars (histogram) or horizontal bars
        if v_line_count > h_line_count * 1.5:
            return "histogram"
        return "bar"
    
    # Fallback: if we detected it as a chart but can't classify, return "chart"
    return "chart"


def is_chart_region(img_bgr: np.ndarray, box: List[int]) -> bool:
    """
    Determines if a region is likely a chart (not a table or other element).
    Uses multiple visual and text-based checks with lower thresholds.
    """
    x, y, w, h = box
    crop = img_bgr[y:y + h, x:x + w]
    if crop.size == 0:
        return False
    
    crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    
    # Visual analysis
    edges = cv2.Canny(gray, 50, 150)
    edge_density = np.sum(edges > 0) / (w * h)
    
    # Check for graphical patterns (lines, curves, shapes)
    # Detect lines using Hough transform
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=max(10, min(w, h) // 20),
                            minLineLength=max(10, min(w, h) // 10), maxLineGap=5)
    has_lines = lines is not None and len(lines) >= 2
    
    # Detect circles/arcs (for pie charts)
    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT, 1, min(h, w) // 4,
        param1=50, param2=30, minRadius=min(h, w) // 10,
        maxRadius=min(h, w) // 2
    )
    has_circles = circles is not None and len(circles[0]) > 0
    
    # Check for filled regions (bars, areas)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled_areas = sum(cv2.contourArea(c) for c in contours if cv2.contourArea(c) > (w * h) * 0.01)
    filled_ratio = filled_areas / (w * h) if (w * h) > 0 else 0
    
    # Check for color diversity (charts often have multiple colors)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    unique_colors = len(np.unique(hsv[:, :, 0].flatten()))
    has_color_diversity = unique_colors > 10
    
    # Visual indicators of charts
    visual_chart_indicators = 0
    if edge_density > 0.05:  # Lowered threshold
        visual_chart_indicators += 1
    if has_lines:
        visual_chart_indicators += 1
    if has_circles:
        visual_chart_indicators += 1
    if filled_ratio > 0.1:
        visual_chart_indicators += 1
    if has_color_diversity:
        visual_chart_indicators += 1
    
    # If we have multiple visual indicators, it's likely a chart
    if visual_chart_indicators >= 2:
        return True
    
    # OCR text analysis (as additional check)
    try:
        text = pytesseract.image_to_string(crop_rgb)
        text_low = text.lower()
        
        # Chart indicators
        chart_keywords = [
            "axis", "axes", "chart", "graph", "figure", "plot",
            "legend", "series", "data", "value", "x", "y"
        ]
        has_chart_keyword = any(k in text_low for k in chart_keywords)
        
        # Numerical patterns
        digit_count = sum(ch.isdigit() for ch in text)
        digit_ratio = digit_count / max(1, len(text))
        
        # Percentage signs
        has_percent = '%' in text
        
        # If we have chart keywords, it's likely a chart
        if has_chart_keyword:
            return True
        
        # If we have numbers/percentages with some visual content, likely a chart
        if (digit_ratio > 0.05 or has_percent) and edge_density > 0.03:
            return True
        
        # If high edge density with some text, could be a chart
        if edge_density > 0.08 and len(text.strip()) > 0:
            return True
        
    except Exception:
        pass
    
    # Final fallback: if edge density is high enough, consider it a chart
    # This catches charts without text labels
    if edge_density > 0.06:
        return True
    
    return False


# ---------------------------------------------------
# MAIN: PDF -> JSON for ALL pages
# ---------------------------------------------------

def process_pdf_tables_charts(pdf_path: str, zoom: float = 2.0) -> Dict[str, Any]:
    """
    For one PDF, process ALL pages and return:
    {
      "file": "name.pdf",
      "pages": [
        {
          "page_number": 1,
          "width": ...,
          "height": ...,
          "tables": [ { "bbox": [x0,y0,x1,y1], "confidence": 0.8 }, ... ],
          "charts": [ { "bbox": [x0,y0,x1,y1], "type": "bar", "confidence": 0.7 }, ... ]
        },
        ...
      ]
    }
    """
    doc = fitz.open(pdf_path)
    result: Dict[str, Any] = {
        "file": os.path.basename(pdf_path),
        "pages": []
    }
    
    for page_index in range(len(doc)):
        page = doc[page_index]
        width, height = page.rect.width, page.rect.height
        
        # Render page
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        img_bgr = convert_pix_to_np(pix)
        
        # ----- Tables -----
        table_results = detect_tables_multiple_methods(img_bgr)
        tables_pdf = []
        for table_info in table_results:
            x, y, w, h = table_info["bbox"]
            x0 = x / zoom
            y0 = y / zoom
            x1 = (x + w) / zoom
            y1 = (y + h) / zoom
            tables_pdf.append({
                "bbox": [x0, y0, x1, y1],
                "confidence": table_info["confidence"]
            })
        
        # ----- Charts -----
        chart_results = detect_charts_multiple_methods(img_bgr)
        charts_pdf = []
        table_bboxes_only = [t["bbox"] for t in tables_pdf]
        
        for chart_info in chart_results:
            x, y, w, h = chart_info["bbox"]
            x0 = x / zoom
            y0 = y / zoom
            x1 = (x + w) / zoom
            y1 = (y + h) / zoom
            fig_box_pdf = [x0, y0, x1, y1]
            
            # Skip only if overlaps table significantly (reduced threshold to avoid false filtering)
            # Only skip if there's substantial overlap (>50%) to avoid filtering out charts near tables
            max_overlap = max((iou(fig_box_pdf, tb) for tb in table_bboxes_only), default=0.0)
            if max_overlap > 0.5:  # Increased from 0.3 to 0.5
                continue
            
            # Verify it's actually a chart
            if is_chart_region(img_bgr, [x, y, w, h]):
                # Classify chart type
                chart_type = classify_chart_type(img_bgr, [x, y, w, h])
                
                charts_pdf.append({
                    "bbox": fig_box_pdf,
                    "type": chart_type,
                    "confidence": chart_info["confidence"]
                })
        
        result["pages"].append({
            "page_number": page_index + 1,
            "width": width,
            "height": height,
            "tables": tables_pdf,
            "charts": charts_pdf
        })
    
    doc.close()
    return result


# ---------------------------------------------------
# CLI entry
# ---------------------------------------------------

if __name__ == "__main__":
    # Check if PDF path provided as command line argument
    if len(sys.argv) > 1:
        pdf_path = sys.argv[1].strip().strip('"').strip("'")
    else:
        pdf_path = input("Paste PDF path here: ").strip().strip('"').strip("'")
    
    if not pdf_path or not os.path.exists(pdf_path):
        print("ERROR: PDF path not found. Check and try again.")
        print(f"Path provided: {pdf_path}")
        raise SystemExit(1)
    
    print(f"Processing PDF: {os.path.basename(pdf_path)}")
    print("This may take a moment...")
    
    try:
        data = process_pdf_tables_charts(pdf_path, zoom=2.0)
        
        out_path = os.path.splitext(pdf_path)[0] + "_tables_charts.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        print(f"\n✓ JSON for ALL pages saved to: {out_path}")
        print(f"✓ Total pages processed: {len(data['pages'])}")
        
        # Print summary
        total_tables = sum(len(page["tables"]) for page in data["pages"])
        total_charts = sum(len(page["charts"]) for page in data["pages"])
        print(f"✓ Total tables detected: {total_tables}")
        print(f"✓ Total charts detected: {total_charts}")
        
        # Print chart type breakdown
        chart_types = Counter()
        for page in data["pages"]:
            for chart in page["charts"]:
                chart_types[chart.get("type", "chart")] += 1
        
        if chart_types:
            print("\nChart type breakdown:")
            for chart_type, count in chart_types.items():
                print(f"  - {chart_type}: {count}")
        else:
            print("\nNo charts detected. If you expected charts, they may need different detection parameters.")
        
        print("\n✓ Processing complete!")
        
    except Exception as e:
        print(f"\n✗ ERROR: {str(e)}")
        import traceback
        traceback.print_exc()
        raise SystemExit(1)
    
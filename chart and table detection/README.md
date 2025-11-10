# Chart and Table Detection Tool

A comprehensive PDF analysis tool that detects tables and charts from PDF documents using multiple detection methods and Tesseract OCR. The tool automatically classifies chart types and provides confidence scores for all detections.

## Features

### Table Detection (3 Methods)
- **Morphology-based detection**: Detects bordered tables using horizontal and vertical line detection
- **OCR-based detection**: Identifies borderless tables by analyzing text alignment patterns using Tesseract OCR
- **Grid pattern detection**: Finds tables with partial borders using Hough line transforms

### Chart Detection (5 Methods)
- **Edge-based detection**: Detects charts using Canny edge detection with multiple thresholds
- **Contour-based detection**: Identifies filled chart regions using OTSU and adaptive thresholding
- **OCR-based detection**: Uses Tesseract OCR to find chart-related keywords and numerical patterns
- **Color-based detection**: Detects charts with distinct color regions using HSV color analysis
- **Axis/Grid-based detection**: Identifies charts by detecting axis lines and grid patterns

### Chart Type Classification
- Automatically classifies charts as: `bar`, `line`, `pie`, `scatter`, `area`, `histogram`
- Falls back to `"chart"` if type cannot be determined
- Uses visual features (Hough transforms, edge detection, shape analysis) and OCR text analysis
- Handles charts without text labels

### Output Features
- JSON output with bounding boxes in PDF coordinates
- Confidence scores (0.0 to 1.0) for each detection
- Chart type classification for all detected charts
- Processes all pages in the PDF automatically
- Summary statistics and chart type breakdown

## Installation

### 1. Install Python Dependencies

```bash
pip install -r requirements.txt
```

Required packages:
- `PyMuPDF` (fitz) - PDF processing
- `opencv-python` - Image processing and computer vision
- `numpy` - Numerical operations
- `pytesseract` - Tesseract OCR wrapper
- `Pillow` - Image handling

### 2. Install Tesseract OCR

**Windows:**
- Download installer from [GitHub](https://github.com/UB-Mannheim/tesseract/wiki)
- Or use Chocolatey: `choco install tesseract`
- Make sure Tesseract is added to your PATH

**Linux (Ubuntu/Debian):**
```bash
sudo apt-get update
sudo apt-get install tesseract-ocr
```

**macOS:**
```bash
brew install tesseract
```

**Verify Installation:**
```bash
tesseract --version
```

## Usage

### Method 1: Command Line Argument (Recommended)

```bash
python test.py "path/to/your/file.pdf"
```

Example:
```bash
python test.py "C:\Users\Documents\report.pdf"
```

### Method 2: Interactive Mode

```bash
python test.py
```

When prompted, paste the full path to your PDF file.

### Output

The tool will:
1. Process all pages in the PDF
2. Detect tables and charts using multiple methods
3. Classify chart types when possible
4. Save results to a JSON file (same name as PDF with `_tables_charts.json` suffix)
5. Display summary statistics

Example output:
```
Processing PDF: report.pdf
This may take a moment...

✓ JSON for ALL pages saved to: report_tables_charts.json
✓ Total pages processed: 11
✓ Total tables detected: 8
✓ Total charts detected: 5

Chart type breakdown:
  - bar: 2
  - line: 1
  - chart: 2

✓ Processing complete!
```

## Output Format

The JSON output contains detailed information for each page:

```json
{
  "file": "example.pdf",
  "pages": [
    {
      "page_number": 1,
      "width": 612.0,
      "height": 792.0,
      "tables": [
        {
          "bbox": [141.0, 210.5, 358.5, 329.0],
          "confidence": 0.8
        }
      ],
      "charts": [
        {
          "bbox": [100.0, 400.0, 300.0, 600.0],
          "type": "bar",
          "confidence": 0.75
        },
        {
          "bbox": [350.0, 400.0, 550.0, 600.0],
          "type": "chart",
          "confidence": 0.65
        }
      ]
    }
  ]
}
```

### Field Descriptions

- **file**: Name of the processed PDF file
- **page_number**: Page number (1-indexed)
- **width/height**: Page dimensions in PDF points
- **tables**: Array of detected tables
  - **bbox**: Bounding box `[x0, y0, x1, y1]` in PDF coordinates
  - **confidence**: Detection confidence score (0.0 to 1.0)
- **charts**: Array of detected charts
  - **bbox**: Bounding box `[x0, y0, x1, y1]` in PDF coordinates
  - **type**: Chart type classification (see below)
  - **confidence**: Detection confidence score (0.0 to 1.0)

## Chart Types

The tool can identify the following chart types:

| Type | Description |
|------|-------------|
| **bar** | Bar charts (vertical or horizontal bars) |
| **line** | Line charts and trend graphs |
| **pie** | Pie charts and circular diagrams |
| **scatter** | Scatter plots and correlation graphs |
| **area** | Area charts and stacked area graphs |
| **histogram** | Histograms and frequency distributions |
| **chart** | Generic chart (when specific type cannot be determined) |

## How It Works

### Detection Process

1. **PDF Rendering**: Each page is rendered at 2x zoom for better detection accuracy
2. **Multi-Method Detection**: All detection methods run in parallel
3. **Result Merging**: Overlapping detections are merged using IoU (Intersection over Union)
4. **Verification**: Charts are verified using visual features and OCR analysis
5. **Classification**: Chart types are classified using visual patterns and text analysis
6. **Coordinate Conversion**: Results are converted back to PDF coordinates

### Detection Methods Details

**Table Detection:**
- Combines results from morphology, OCR, and grid pattern methods
- Filters out small regions and noise
- Merges overlapping detections

**Chart Detection:**
- Uses 5 different methods to catch various chart styles
- Verifies detections using multiple visual indicators
- Avoids false positives by checking for chart-specific features

**Chart Classification:**
- Analyzes visual patterns (lines, circles, bars, points)
- Extracts text using OCR for keyword matching
- Falls back to "chart" if classification is uncertain

## Troubleshooting

### No Charts Detected

If charts are not being detected:

1. **Check PDF Quality**: Low-resolution or scanned PDFs may need higher zoom
   - Edit `zoom=2.0` in `process_pdf_tables_charts()` to increase (e.g., `zoom=3.0`)

2. **Verify Tesseract**: Make sure Tesseract OCR is properly installed
   ```bash
   tesseract --version
   ```

3. **Check PDF Format**: Some PDFs with embedded images may need different processing

### False Positives

If too many false positives are detected:

- The tool uses multiple verification steps to minimize false positives
- Confidence scores help identify reliable detections
- Charts with confidence < 0.5 are less reliable

### Performance

- Processing time depends on PDF size and number of pages
- Large PDFs may take several minutes
- OCR processing is the most time-consuming step

### Common Errors

**"TesseractNotFoundError"**
- Solution: Install Tesseract OCR and ensure it's in your PATH

**"PDF not found"**
- Solution: Check the file path and use quotes if path contains spaces

**"Import errors"**
- Solution: Install all dependencies: `pip install -r requirements.txt`

## Technical Details

### Coordinate System
- Bounding boxes use PDF coordinate system (points)
- Origin (0,0) is at bottom-left corner
- Coordinates: `[x0, y0, x1, y1]` where (x0,y0) is bottom-left, (x1,y1) is top-right

### Confidence Scores
- Range: 0.0 to 1.0
- Based on number of detection methods that found the element
- Higher scores indicate more reliable detections

### Detection Thresholds
- Minimum area: 0.5% of page area
- Minimum dimensions: 40x40 pixels
- Aspect ratio: 0.15 to 6.0
- Table overlap threshold: 50% (charts overlapping tables by >50% are filtered)

## Examples

### Example 1: Basic Usage
```bash
python test.py "report.pdf"
```

### Example 2: Processing Multiple Files
```bash
for file in *.pdf; do
    python test.py "$file"
done
```

### Example 3: Python API Usage
```python
from test import process_pdf_tables_charts
import json

# Process PDF
result = process_pdf_tables_charts("document.pdf", zoom=2.0)

# Access results
for page in result["pages"]:
    print(f"Page {page['page_number']}:")
    print(f"  Tables: {len(page['tables'])}")
    print(f"  Charts: {len(page['charts'])}")
    for chart in page["charts"]:
        print(f"    - {chart['type']} (confidence: {chart['confidence']})")

# Save to file
with open("results.json", "w") as f:
    json.dump(result, f, indent=2)
```

## License

This tool is provided as-is for chart and table detection from PDF documents.

## Contributing

To improve detection accuracy:
1. Adjust thresholds in detection functions
2. Add new detection methods
3. Improve chart classification logic
4. Test with various PDF types

## Support

For issues or questions:
- Check the troubleshooting section
- Verify all dependencies are installed
- Ensure Tesseract OCR is properly configured
- Check PDF file is not corrupted

---

**Note**: This tool works best with PDFs containing clear, well-defined tables and charts. Scanned documents or low-quality PDFs may require preprocessing or parameter tuning.

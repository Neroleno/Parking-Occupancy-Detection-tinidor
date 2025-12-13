# Parking Occupancy Detection System

A computer vision-based system that automatically detects and monitors parking space occupancy in real-time using video feeds. The system uses advanced image processing techniques to identify available and occupied parking spaces.

## Table of Contents
- [Overview](#overview)
- [System Architecture](#system-architecture)
- [Detection Algorithm](#detection-algorithm)
- [Installation](#installation)
- [Usage Guide](#usage-guide)
- [Project Structure](#project-structure)
- [Requirements](#requirements)

## Overview

This parking occupancy detection system processes video feeds from parking lot cameras and provides:
- **Real-time occupancy detection** for each parking space
- **Occupancy scoring** with confidence levels (0.0 = empty, 1.0 = occupied)
- **Visual feedback** with color-coded spaces (green = free, red = occupied)
- **Perspective calibration** to adjust for camera angles
- **Interactive space selection** for accurate parking space mapping

## System Architecture

The system operates in three sequential stages:

### Stage 1: Space Picker (`space_picker.py`)
Manually defines parking space boundaries by clicking on a reference image.

### Stage 2: Perspective Calibration (`calibrate_perspective.py`)
Automatically calculates the perspective transformation between the reference image and video frames to account for camera angles.

### Stage 3: Main Detection (`main.py`)
Processes video frames to detect and classify parking space occupancy in real-time.

## Detection Algorithm

### Occupancy Detection Method

The system uses a **multi-feature machine learning approach** combining six different detection methods:

#### 1. **Dark Pixel Detection (25% weight)**
   - Converts image to HSV color space
   - Counts pixels with brightness (V-channel) < 130
   - Cars typically appear darker than empty spaces
   - **Ratio calculation**: `dark_pixels / total_pixels`

#### 2. **Edge Detection via Sobel Gradients (20% weight)**
   - Applies Sobel operators (horizontal and vertical gradients)
   - Calculates gradient magnitude
   - Cars have textured surfaces with more edges than empty spaces
   - **Threshold**: Edge magnitude > 40

#### 3. **Intensity Variance (20% weight)**
   - Measures standard deviation of grayscale values
   - Cars have more varied pixel intensities
   - Normalized by dividing by baseline variance (40)

#### 4. **Local Contrast Analysis (15% weight)**
   - Calculates local standard deviation within parking space
   - Higher contrast indicates presence of car texture
   - Uses morphological opening filter for local mean calculation

#### 5. **Saturation Analysis (15% weight)**
   - Analyzes HSV saturation values
   - Cars typically have lower saturation than marked spaces
   - Counts pixels with saturation < 60

#### 6. **Histogram Analysis (5% weight)**
   - Calculates standard deviation of intensity histogram
   - Cars have more concentrated intensity distributions
   - Normalized by baseline variation (50)

### Occupancy Score Formula

```
Occupancy Score = (0.25 × darkness_ratio) +
                  (0.20 × edge_ratio) +
                  (0.20 × variance_score) +
                  (0.15 × contrast_score) +
                  (0.15 × saturation_ratio) +
                  (0.05 × histogram_score)
```

**Occupancy Threshold**: 0.35
- Score < 0.35 → **FREE** (Green)
- Score ≥ 0.35 → **OCCUPIED** (Red)

## Installation

### Prerequisites
- Python 3.7+
- pip (Python package manager)

### Step 1: Clone or Download the Project

```bash
cd path/to/Parking-Occupancy-Detection-
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

This will install:
- **numpy** - Numerical computing
- **opencv-python** - Computer vision library
- **matplotlib** - Plotting and visualization
- **seaborn** - Statistical data visualization
- **pandas** - Data analysis
- **jupyter** - Interactive notebooks
- **ipykernel** - Jupyter kernel support

### Step 3: Prepare Your Data

1. **Reference Image** (`sample_vid/test.png`)
   - Static image of the parking lot with clearly visible space markings
   - Used for manual space definition and perspective calibration

2. **Video File** (`sample_vid/carPark.mp4`)
   - Video feed from the parking lot camera
   - Contains frames showing parking spaces with varying occupancy

## Usage Guide

The system must be run in the following order:

### Step 1: Run Space Picker

```bash
python space_picker.py
```

**Purpose**: Define parking space boundaries on the reference image

**Controls**:
- **Left-click**: Add a new parking space at the clicked position
- **Right-click**: Remove a parking space (click inside the space box)
- **Mouse hover**: Highlight spaces (yellow border indicates hovered space)
- **Close window**: Exit the program (spaces are auto-saved)

**Output**: 
- Creates `CarParkPos` file with saved parking space positions
- Display shows:
  - Number of defined spaces
  - Space dimensions (default: 107×48 pixels)
  - Interactive preview with numbered spaces

**Tips**:
- Click at the top-left corner of each parking space
- Use the dimension preview to ensure consistent space sizing
- Spaces are automatically saved after each modification

---

### Step 2: Run Calibration

```bash
python calibrate_perspective.py
```

**Purpose**: Adjust parking space positions to match the video perspective

**Process**:
1. Loads the reference image (`sample_vid/test.png`)
2. Loads the first frame of the video (`sample_vid/carPark.mp4`)
3. Automatically detects matching features (using ORB algorithm)
4. Calculates perspective transformation (homography matrix)
5. Transforms all parking space positions to match video perspective

**Algorithm**:
- **Feature Detection**: ORB (Oriented FAST and Rotated BRIEF)
  - Detects 500 features in reference image and video frame
- **Feature Matching**: Brute Force Matcher with Hamming distance
- **Homography Calculation**: RANSAC algorithm for robust estimation
- **Transformation**: Applies homography matrix to all space positions

**Output**:
- Creates `CarParkPos_Calibrated` file with perspective-corrected positions
- Console output shows calibration status and feature matching details

**Note**: If automatic calibration fails due to insufficient features, the system will use manual calibration or fall back to original positions.

---

### Step 3: Run Main Detection

```bash
python main.py
```

**Purpose**: Process video and detect parking space occupancy in real-time

**Process**:
1. Loads calibrated positions (or original if calibration failed)
2. Reads video frames sequentially
3. For each frame:
   - Extracts region of interest (ROI) for each parking space
   - Calculates occupancy score using 6-feature algorithm
   - Displays color-coded spaces (green/red)
   - Shows occupancy confidence scores

**Display Output**:
- **Green rectangles**: Free parking spaces with occupancy score
- **Red rectangles**: Occupied parking spaces with occupancy score
- **Statistics box** (top-left corner):
  - `Free: X/Total` - Number of available spaces
  - `Occupied: Y` - Number of occupied spaces
- **Score labels**: Decimal values (0.00-1.00) for each space

**Controls**:
- **'q' key**: Quit the program
- **'s' key**: Save current frame as `parking_detection_screenshot.png`
- **Auto-loop**: Video automatically loops when reaching the end

**Example Output**:
```
Free: 8/15
Occupied: 7
```

---

## Project Structure

```
Parking-Occupancy-Detection-/
├── space_picker.py              # Interactive space definition tool
├── calibrate_perspective.py      # Perspective transformation calibration
├── main.py                       # Main occupancy detection engine
├── auto_space_picker.py          # Automatic space detection (alternative)
├── requirements.txt              # Python dependencies
├── README.md                     # This file
├── CarParkPos                    # Saved parking space positions (auto-generated)
├── CarParkPos_Calibrated         # Calibrated positions (auto-generated)
└── sample_vid/
    ├── test.png                  # Reference image for space picking
    ├── carPark.mp4               # Video for occupancy detection
    └── (other video samples)
```

## Requirements

- **Python 3.7+**
- **OpenCV 4.0+** - Core vision processing
- **NumPy** - Numerical operations
- **Matplotlib** - Visualization
- **Pandas** - Data handling
- **Seaborn** - Advanced visualization
- **Jupyter** - Interactive notebooks

See [requirements.txt](requirements.txt) for specific package versions.

---

## Workflow Summary

```
Reference Image + Video
        ↓
    [1] Space Picker
        ↓ (creates CarParkPos)
    [2] Calibration
        ↓ (creates CarParkPos_Calibrated)
    [3] Main Detection
        ↓
   Real-time Occupancy Detection
```

## Troubleshooting

| Issue | Solution |
|-------|----------|
| "Could not load image" | Ensure `sample_vid/test.png` exists in correct location |
| "Could not open video" | Verify `sample_vid/carPark.mp4` path and format |
| Calibration fails | Use original positions from space_picker, or re-run space_picker |
| Inaccurate detection | Adjust `occupancy_threshold` in main.py (default: 0.35) |
| Poor space picking | Ensure reference image clearly shows parking space markings |

---

**Author**: Computer Vision Project  
**Last Updated**: December 2025
# PAI - Medical Image Processing and Analysis

Medical image processing and analysis system for hepatic steatosis (fatty liver) detection through ROI (Regions of Interest) analysis and machine learning classification.

## Authors
- Arthur Patrocínio Neves
- Diogo Henrique de Souza Costa
- Group 14

## Project Description

This project implements a GUI application for hepatic ultrasound medical image analysis, featuring:
- Patient image visualization and navigation
- Manual ROI selection for liver and kidney regions
- Hepatorenal Index (HI) calculation
- Texture descriptor extraction (GLCM and Tamura)
- Automatic patient classification (healthy vs. steatosis) using XGBoost

## Main Features

### 1. Image Management
- **File loading**: Supports .mat files and PNG/JPG images
- **Patient navigation**: Sidebar list with all available patients
- **Image navigation**: Buttons to advance/go back between images of the same patient
- **Interactive zoom**: Zoom in/out with clickable focal point

### 2. Image Analysis
- **Histograms**: Visualization of intensity histograms (excluding background pixels)
- **ROI selection**: Tool to select 28x28 pixel ROIs from liver and kidney
- **HI calculation**: Hepatorenal Index (ratio between average liver and kidney intensities)
- **ROI adjustment**: Automatic liver ROI normalization based on HI

### 3. Texture Descriptors

#### GLCM (Gray-Level Co-occurrence Matrix)
- **Homogeneity**: Measure of local texture uniformity
- **Entropy**: Measure of randomness/complexity of texture
- Calculated for multiple distances (1, 2, 4, 8 pixels) and angles (0°, 45°, 90°, 135°)

#### Tamura
- **Coarseness**: Texture granularity
- **Contrast**: Local contrast
- **Directionality**: Pattern directionality
- **Line-likeness**: Similarity to lines
- **Regularity**: Pattern regularity
- **Roughness**: Surface roughness

### 4. Machine Learning Classification

#### Shallow Classifier (XGBoost)
- Stratified cross-validation (55 folds)
- Class balancing using `scale_pos_weight`
- Calculated metrics:
  - **Accuracy**: Overall hit rate
  - **Sensitivity**: Steatosis detection rate
  - **Specificity**: Healthy case detection rate
- Combined confusion matrix visualization

## Requirements

### Python Dependencies
```
tkinter
PIL (Pillow)
opencv-python (cv2)
matplotlib
scipy
numpy
scikit-image
pandas
scikit-learn
xgboost
seaborn
imbalanced-learn
```

### Installation
```bash
pip install pillow opencv-python matplotlib scipy numpy scikit-image pandas scikit-learn xgboost seaborn imbalanced-learn
```

## Directory Structure

```
PAI-master/
├── main.py                      # Main application code
├── roi_data.csv                 # ROI data (coordinates and HI)
├── roi_descriptors_data.csv     # Extracted texture descriptors
├── backup.csv                   # Data backup
├── main.spec                    # PyInstaller specification
├── icon/                        # Application icons
├── build/                       # Build files
└── pacientes/                   # Patient data directory
    ├── Paciente_01/
    │   └── ROI_01_X.png        # Saved ROIs
    ├── Paciente_02/
    └── ...
```

## How to Use

### 1. Run the Application
```bash
python main.py
```

### 2. Load Data
1. Click **"Carregar Arquivo"** (Load File)
2. Select a .mat file or PNG/JPG image
3. Patients will appear in the sidebar list

### 3. View Images
1. Select a patient from the list
2. Use **"Próxima Imagem"** (Next Image) / **"Imagem Anterior"** (Previous Image) to navigate
3. Click on the image to set zoom point
4. Use **"Zoom +"** / **"Zoom -"** to adjust visualization

### 4. Histogram Analysis
1. Select an image
2. Click **"Mostrar Histograma"** (Show Histogram)

### 5. Select ROIs
1. Click **"Selecionar ROI"** (Select ROI)
2. Click on the **liver** area (28x28 pixel ROI)
3. Click on the **kidney** area (28x28 pixel ROI)
4. The adjusted ROI will be automatically saved in the patient's directory
5. Descriptors are calculated and saved to `roi_descriptors_data.csv`

### 6. View Saved ROIs
1. Click **"Ver ROIs Salvas"** (View Saved ROIs)
2. Select a patient
3. View ROIs with options to:
   - Zoom in/out
   - View histogram
   - Show GLCM and descriptors

### 7. Run Classifier
1. Ensure you have enough extracted ROIs
2. Click **"Executar Classificador Raso"** (Run Shallow Classifier)
3. Wait for processing (may take a few minutes)
4. View results:
   - Bar chart with average metrics
   - Combined confusion matrix

## Patient Classification

The system automatically classifies patients into two categories:
- **Healthy**: Patients 01-16
- **Esteatose** (Steatosis): Patients 17-55

This classification is used as ground truth for model training and validation.

## CSV File Format

### roi_data.csv
```csv
Nome do Arquivo,Classe,HI,roi_liver_coords,roi_kidney_coords
ROI_01_0.png,Healthy,1.23,(100, 150),(200, 250)
```

### roi_descriptors_data.csv
```csv
Nome do Arquivo,Classe,HI,Homogeneity,Entropy,Coarseness,Contrast,Directionality,Line-likeness,Regularity,Roughness
ROI_01_0.png,Healthy,1.23,"0.85, 0.82, ...","4.5, 4.2, ...",123.45,45.67,12.34,5.67,0.89,0.0081
```

## Classification Algorithm

### XGBoost with Balancing
1. **Preprocessing**:
   - Class conversion to binary (0=Healthy, 1=Steatosis)
   - Descriptor array normalization (mean of values)
   - Conversion to numeric values

2. **Cross-Validation**:
   - Stratified with 55 folds
   - Maintains class proportion in each fold
   - Fixed random state (77) for reproducibility

3. **Balancing**:
   - `scale_pos_weight = count_healthy / count_steatosis`
   - Compensates for class imbalance

4. **Metrics**:
   - Average accuracy across all folds
   - Sensitivity (recall for positive class)
   - Specificity (recall for negative class)

## Technical Notes

### Hepatorenal Index (HI)
HI is calculated as the ratio between average liver and kidney intensity:
```
HI = liver_mean / kidney_mean
```
Higher values indicate greater probability of steatosis.

### ROI Adjustment
After calculating HI, liver ROI pixels are adjusted:
```
adjusted_pixel = original_pixel × HI
```
Values are clamped to the [0, 255] range.

### GLCM
- Co-occurrence matrix calculated in 4 directions
- 4 different distances (1, 2, 4, 8 pixels)
- Total of 16 values for each descriptor (4 angles × 4 distances)

## Known Limitations

- Deep classifier (EfficientNet) is commented out in the code
- Zoom in saved ROIs uses global factor (not independent per ROI)
- Interface does not support ROI editing/deletion after saving
- CSV is not validated for duplicate entries

## Future Work

- [ ] Implement deep classifier (EfficientNet/ResNet50)
- [ ] Add support for ROI deletion
- [ ] Implement automatic ROI selection
- [ ] Add more texture descriptors (LBP, HOG)
- [ ] Interface for feature importance visualization
- [ ] PDF report export

## License

This project was developed for academic purposes.

## Contact

For questions or suggestions, please contact the authors from Group 14.

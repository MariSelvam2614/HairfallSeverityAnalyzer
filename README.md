# Hair Fall Severity Analyzer

The **Hair Fall Severity Analyzer** is an AI-powered web application designed to help users understand their hair health. By leveraging Deep Learning, the application classifies hair conditions from uploaded images into severity levels (Mild, Moderate, or Severe) and provides tailored clinical, dietary, and lifestyle recommendations.

---

## 🚀 Key Features

- **AI-Based Detection**: Uses a trained TensorFlow/Keras model to distinguish between healthy and thinning hair.
- **Severity Classification**:
  - **Mild**: Early signs of thinning; focus on preventive care.
  - **Moderate**: Visible hair fall; emphasis on strengthening treatments.
  - **Severe**: Significant thinning; professional clinical advice recommended.
- **Personalized Recommendations**: Dynamic advice engine providing:
  - **Dietary Guidance**: Vitamin and protein-rich food lists.
  - **Scalp Care**: Oil, shampoo, and massage tips.
  - **Clinical Options**: Guidance on Minoxidil, Biotin, and Dermatologist consultations.
- **Modern UI/UX**: Responsive and premium web interface for a seamless user experience.

---

## 🛠️ Technology Stack

- **Backend**: Python, Flask
- **Machine Learning**: TensorFlow 2.x, Keras, NumPy
- **Image Processing**: OpenCV, Pillow (PIL)
- **Frontend**: HTML5, Vanilla CSS, JavaScript
- **Model**: Custom-trained CNN architecture saved in `.h5` format.

---

## 📂 Project Structure

```text
├── app.py                  # Main Flask application entry point
├── recommendations.py      # Database of severity-based advice
├── train_model.py          # Script for training/fine-tuning the model
├── model/
│   ├── hair_fall_model.h5  # Trained neural network model
│   └── class_indices.json  # Class label mappings
├── templates/              # HTML files for the web UI
├── static/                 # CSS, JavaScript, and recommendation images
├── uploads/                # Directory for temporary image processing
└── requirements.txt        # Project dependencies
```

---

## ⚙️ Installation & Setup

Follow these steps to get the project running locally:

### 1. Clone the Project
```bash
git clone https://github.com/MariSelvam2614/HairfallSeverityAnalyzer.git
cd HairfallSeverityAnalyzer
```

### 2. Set Up a Virtual Environment (Recommended)
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Application
```bash
python app.py
```
The application will be available at `http://127.0.0.1:5000`.

---

## 📖 Usage

1. **Upload**: Select a clear image of the scalp/hair area.
2. **Analyze**: Click the "Analyze" button to trigger the AI prediction.
3. **Review**: Check your severity level and explore the detailed recommendations provided for your specific condition.

---

## ⚖️ Disclaimer

*This application is for informational purposes only. The AI predictions are not a substitute for professional medical diagnosis. Always consult with a certified dermatologist for severe hair loss concerns.*

---

## 🤝 Contributing

Contributions are welcome! Feel free to open issues or submit pull requests to improve the model accuracy or add new features.

---

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

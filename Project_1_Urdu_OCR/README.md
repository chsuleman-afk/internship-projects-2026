📰 Urdu OCR Text Extraction with EasyOCR + Groq AI
A Google Colab notebook that extracts Urdu and English text from images (such as news tickers) using EasyOCR, then automatically corrects and enhances the extracted text using the Groq API (LLaMA 3.3 70B).

🚀 Features

Extracts Urdu + English text from any image
Tests 4 preprocessing versions automatically and selects the best result
Uses EasyOCR for reliable multilingual OCR
Uses Groq (LLaMA 3.3 70B) to fix OCR errors, broken words, and spelling mistakes
Preserves English words in Latin script — does not transliterate them into Urdu
Saves both raw and enhanced text to a downloadable .txt file


🛠️ Tech Stack
ToolPurposeEasyOCROCR engine for Urdu + English text extractionGroq APILLaMA 3.3 70B for text correction and enhancementOpenCVImage preprocessing (grayscale, denoising, CLAHE)Google ColabRuntime environment with free GPU

📋 How It Works
Image Input
    ↓
Preprocessing  →  4 versions tested: Original, Grayscale, Denoised, CLAHE
    ↓
EasyOCR  →  All versions tested, best result selected by confidence score
    ↓
Groq AI  →  Fixes errors, reconstructs broken Urdu words
    ↓
Output: Raw Text + Enhanced Text  →  saved to extracted_text.txt

▶️ How to Run
Step 1 — Open in Google Colab
Upload the .ipynb file to colab.research.google.com.

⚡ Use GPU for faster OCR:
Runtime → Change runtime type → T4 GPU

Step 2 — Get a Free Groq API Key

Go to https://console.groq.com
Sign up and create an API key (free)
In Cell 6, replace the placeholder:

pythonGROQ_API_KEY = "your_groq_api_key_here"
Step 3 — Add Your Image
Option A — Google Drive:
In Cell 3, replace the file ID with your own:
pythonfile_id = 'your_google_drive_file_id_here'
Option B — Upload from computer:
In Cell 3, uncomment the upload lines:
pythonfrom google.colab import files
uploaded = files.upload()
output_path = list(uploaded.keys())[0]
Step 4 — Run All Cells
Runtime → Run all

📁 Project Structure
ocr_urdu_text_extraction_final.ipynb   ← Main notebook
README.md                               ← This file

📊 Preprocessing Versions
VersionMethodBest For1_originalNo preprocessingClean, high-quality images2_grayscaleConvert to grayscaleColoured backgrounds3_denoisedGrayscale + noise removalNoisy or low-quality images4_claheDenoised + contrast boostLow contrast or dark images
The notebook automatically picks the version with the highest OCR confidence score.

📝 Sample Output
Tested on a Geo News / Play News ticker image:
📤 Sending OCR text to Groq for enhancement...

============================================================
📄 RAW OCR TEXT:
------------------------------------------------------------
جيو ہیذلاشنز Play News کراچی ءلانڈھی ی فیکڑییںگی آگ بجچانےکی کو ششیں
============================================================
✨ ENHANCED TEXT (Groq):
------------------------------------------------------------
جيو ہیڈلاشنز Play News کراچی اور لانڈھی کی فیکٹریوں میں آگ بجھانے کی کوششیں
============================================================

Note: Groq successfully reconstructed broken Urdu words like فیکڑییں → فیکٹریوں and بجچانے → بجھانے, and kept "Play News" in English.

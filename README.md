# Image Captioning from Scratch (CNN + GRU + Bahdanau Attention)

End-to-end image captioning system implemented **from scratch** using
InceptionV3 feature maps, GRU decoding, and Bahdanau attention.

Includes beam search with length normalization and an interactive Gradio demo UI.

**Design philosophy:**  
This project intentionally avoids pretrained captioning models to demonstrate
deep understanding of sequence modeling, attention mechanisms, and end-to-end neural network design.

## Quickstart
```bash
pip install -r requirements.txt
python src/infer.py --mode gradio

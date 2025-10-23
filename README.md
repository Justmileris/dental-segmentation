# Dental Transcription Segmentation

A machine learning solution for segmenting dental transcripts into predefined template sections using fine-tuned BERT models. Template sections:
- Chief Complaint
- Medical History
- Clinical Findings
- Treatment Plan
- Patient Education


# Method
BERT. Fine-tuned LLM encoder on artificially generated data

A video about core idea of method BERT: https://www.youtube.com/watch?v=GDN649X_acE

Also implemented BERT + rule-based approach



### Why BERT ?

- State-of-the-art method for text classification in 2025
- Local, independent solution
- Potentially higher accuracy than public state-of-the-art LLM APIs.
- Models range from small to big. Small could be deployed on device/browser, big - on server
- Any competitor can call APIs for speech-to-text-transformation and segmentation, but not everyone can get access to industry’s data, train own models, and build own solutions



# Data
Training data was artificially generated with LLMs. Prompt example:

    Generate 50 sentences from different conversations of the dentist talking to the patient about Chief Complaint. Use random temperature from 0 to 0,3.
    Keep structure: “Generated sentence”,0

Generated 750 sentences with LLMs:
- GPT-5 Thinking
- Claude Sonnet 4.5 Thinking
- Grok 4

Generated 25 sentences by using Python script which calls 5 models running locally:
- gemma3:1b
- tinyllama:1.1b
- qwen2.5:1.5b
- mistral:7b
- deepseek-r1:1.5b



# Structure
- Imports, settings
- Data load
- Exploratory Data Analysis (EDA)
- Method 1. BERT
- Method 2. BERT + rule-based



# Dependencies
- python = 3.11
- pytorch = 2.7
- transformers = 4.57
- numpy = 1.26
- scikit-learn
- pandas
- spacy
- tensorboard = 2.17



# How to install
Create a virtual environment using the provided environment.yml file.



# How to run

### Locally

To run a "Jupyter Notebook" - make sure it is installed in Python environment.
Activate Python environment and run:
```
jupyter notebook
```
- src.ipynb - most of the logic
- src_2_inference.ipynb - fine-tuned model BERT load and inference
- src_3_export.ipynb - export fine-tuned BERT model to ONNX format

### On Google Colab
- Upload folder “data” to Google drive
- Open Google Colab https://colab.research.google.com/
- In Google Colab import notebook from the GitHub (GitHub -> paste notebook url)
- Make a notebook copy and save to Google drive (File -> New notebook in Drive)
- Update folder “data” path in notebook



# Code examples
Inference with a fine-tuned model

```Python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import torch.nn.functional as F

model_name = "results/2025_10_22___08_27_20_/checkpoint-816/"
device = torch.device("cpu")
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=5).to(device)
model.eval()

def predict_section(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probs = F.softmax(logits, dim=-1)
    predicted_class = torch.argmax(logits, dim=1).item()
    print(predicted_class)

text = "This is an example text."
predict_section(text)
```



# Test
To test ONNX model import and processing with Node.js (Node>=16 should be installed) navigate to the app folder, update script.js file sample text:
```JavaScript
const inputText = "This is a text example.";
```
and run in terminal:
```
node script.js
```


# License
All rights reserved.

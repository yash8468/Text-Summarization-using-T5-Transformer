# Text Summarizer using T5 Transformer

## Project Overview

This project is a Text Summarizer developed using the T5 (Text-to-Text Transfer Transformer) model from Hugging Face. The model was fine-tuned on the SAMSum dataset to generate concise summaries from long input text.

The application provides a simple web interface where users can enter text and generate a summary instantly.

---

## Features

* Fine-tuned T5-small model for text summarization
* Text preprocessing
* Text tokenization using T5Tokenizer
* FastAPI backend
* HTML, CSS and JavaScript frontend
* Generates summaries in real time

---

## Technologies Used

* Python
* Hugging Face Transformers
* PyTorch
* FastAPI
* HTML
* CSS
* JavaScript
* Jinja2

---

## Dataset

* Dataset: SAMSum
* Source: Hugging Face
* Purpose: Fine-tuning the model for dialogue summarization

---

## Project Structure

```
TextSummarizer/

│── app.py
│── index.html
│── text_summarizer.ipynb
│── requirements.txt
│── README.md
│── .gitignore
└── screenshots/
```
---

## Model Training

The T5-small model was fine-tuned on the SAMSum dataset.

Training process:

* Data preprocessing
* Tokenization using T5Tokenizer
* Fine-tuning the T5 model
* Saving the fine-tuned model
* Loading the saved model in the FastAPI application

---
## How to Run

1. Clone the repository.

2. Install the required packages.

   pip install -r requirements.txt

3. Run text_summarizer.ipynb to fine-tune the model.

4. The notebook will create the saved_summary_model folder.

5. Start the FastAPI server.

uvicorn app:app --reload

6. Open your browser and visit:

http://127.0.0.1:8000
Open your browser and visit:

```
http://127.0.0.1:8000

```

---
## Application Screenshots

### Home Page

![Home](screenshots/home.png)

---

### Input Text

![Input](screenshots/input.png)

---

### Generated Summary

![Output](screenshots/output.png)

---

## Future Improvements

* Train the model on the complete SAMSum dataset
* Improve summary quality using larger T5 models
* Add PDF and Word document summarization
* Deploy the application on a cloud platform
* Add support for file upload

---
## Author
**Yash Avhad**
---
## Note

The trained model (`saved_summary_model`) is not included in this repository due to its size. Run `text_summarizer.ipynb` to fine-tune the model and generate the folder before starting the FastAPI application.

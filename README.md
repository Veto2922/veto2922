### Hi there 👋

# Data Science Portfolio

## GEN AI Projects

- [RAG Projects](#rag-projects)
- [LLMs & Transformers From Scratch](#llms--transformers-from-scratch)
- [AI Agents & Chatbots](#ai-agents--chatbots)
- [Multimodal, Speech & Audio](#multimodal-speech--audio)
- [LLM Evaluation](#llm-evaluation)
- [Deployment & Serverless](#deployment--serverless)

---

### RAG Projects

#### [General RAG System v1](https://github.com/RAG-projects-org/general-Rag-system-v1)
A modular, production-ready Retrieval-Augmented Generation backend built with **FastAPI**, **Celery**, **RabbitMQ**, **Redis**, **PostgreSQL (pgvector)** and **Qdrant**.
* Multi-tenant project workspaces with asynchronous, idempotent document processing and indexing pipelines.
* Pluggable LLM and embedding providers (Google Gemini, OpenAI, Cohere) and switchable vector backends (Qdrant / pgvector).
* English and Arabic prompt templates, full-stack observability (Loguru, Loki, Prometheus, Grafana, Langfuse, Flower) and Docker Compose / GitHub Actions deployment.

#### [Corrective RAG](https://github.com/Veto2922/Corrective-RAG)
* An advanced RAG pipeline that grades retrieved documents, filters out irrelevant ones, and falls back to web search when the retrieved context is not enough before generating the final answer.

#### [RAG Powered Arabic AI Assistant](https://github.com/Veto2922/RAG-Powered-Arabic-AI-Assistant)
* An AI-powered QA assistant that leverages Retrieval-Augmented Generation (RAG) to provide accurate and contextually relevant answers to customer questions in Arabic. The assistant retrieves relevant information from the SANAD dataset, combines it with generative AI capabilities, and delivers precise and detailed responses across various domains like technology, politics, sports, and more.

#### [Chat with multiple PDFs](https://github.com/Veto2922/Chat-with-pdfs/tree/main)
* You can upload any number of PDFs and ask questions about them.

#### [Chat with PDFs containing images and tables](https://github.com/Veto2922/chat-with-pdf-containing-images-and-tables)
* Question answering over PDF documents that include images and tables, not just plain text.

#### [Mini RAG System](https://github.com/Veto2922/RAG-system)
* A mini Retrieval-Augmented Generation (RAG) system built as a hands-on introduction to the RAG pipeline.

---

### LLMs & Transformers From Scratch

#### [Bilingual GPT From Scratch (Arabic & English)](https://github.com/Veto2922/Bilingual_GPT_from_scratch)
A clean, production-grade, from-scratch implementation of an autoregressive bilingual (Arabic & English) GPT model in PyTorch, written without relying on high-level frameworks such as Hugging Face `transformers`.
* Custom BPE tokenizer with Arabic-specialized normalization, and a two-tier data cleaning pipeline.
* Pre-LayerNorm decoder-only Transformer with KV caching, weight tying and GPT-2 scaled residual initialization.
* Zero-RAM memory-mapped `uint16` dataset packing, cosine warmup LR scheduling, selective AdamW weight decay, and prompt-loss masking for instruction tuning.

#### [Build and Fine-tune GPT From Scratch](https://github.com/Veto2922/build-and-finetune-gpt-from-scratch)
A step-by-step educational implementation of GPT in PyTorch through a series of notebooks.
* Arabic data cleaning (Sahih al-Bukhari), custom Unigram tokenizer, and every GPT component built by hand (embeddings, multi-head attention, layer norm, feed-forward, transformer blocks).
* Training loops, decoding strategies, loading OpenAI's pretrained GPT-2 weights, classification fine-tuning (SMS spam) and instruction fine-tuning.

#### [Arabic-English Translation Transformer](https://github.com/Veto2922/transformer-arabic-english-translation/tree/main)
Engineered and implemented a 72M-parameter Transformer model from scratch in PyTorch for Arabic-to-English machine translation. This end-to-end project involved designing a custom data pipeline with specialized preprocessing for Arabic's morphological complexity, building all core architectural components (e.g., multi-head attention, positional encodings), and integrating modern training optimizations.

##### Achievements:
* Architectural Implementation and Modernization: Successfully built a complete Transformer architecture by manually implementing all foundational components in PyTorch, including embeddings, attention mechanisms, and the encoder-decoder stack. Enhanced the vanilla architecture with modern techniques such as learned positional embeddings, pre-layer normalization, label smoothing, and mixed-precision (FP16) training to improve stability and accelerate convergence.
* End-to-End MLOps Pipeline: Developed a comprehensive workflow from data ingestion to deployment, including creating a custom data loader, training custom SentencePiece tokenizers, and validating the model with greedy and beam search decoding (achieving a BLEU score of 0.237 after three epochs).

---

### AI Agents & Chatbots

#### [AI Career Agent](https://github.com/Veto2922/Abdelrahman_AI_Career_Agent) ([Live Demo](https://huggingface.co/spaces/Abdelrahman2922/Abdelrahman_AI_Career_Agent))
* An interactive agent that acts as a 24/7 personal recruiter and interactive CV, answering conversational questions about experience, skills, projects and certifications.
* Built with **LangGraph** using vectorless, tree-based retrieval to stay grounded in the ingested CV, with a decoupled **FastAPI** backend and **Gradio** frontend. Supports Arabic and English.

#### [Deep Search Agent (Arabic Research Agent)](https://github.com/Veto2922/Deep_search_agent)
* A supervisor-agent system built with **FastAPI**, **LangChain** and **SQLModel** that orchestrates a research agent and an email agent (read inbox, draft and send emails), with conversation memory in PostgreSQL and Docker-based deployment.

#### [Egyptian Tourism Guide - Multimodal AI Assistant](https://github.com/Veto2922/Egyptian-Tourism-Guide-Multimodal-Agent-/tree/main)
* A sophisticated multimodal AI assistant designed to help tourists explore the wonders of Egypt through a rich, interactive interface.
* This agent leverages cutting-edge generative AI to understand text, voice, and images, providing comprehensive guidance on attractions, cuisine, transportation, and more.

#### [Multi-Model WhatsApp Agent](https://github.com/Veto2922/Multi_Model_WhatsApp_Agent)
* A multi-model AI agent that works over WhatsApp.

#### [Sales Chatbot](https://github.com/Veto2922/Sales-chatbot)
* A simple sales chatbot using the Google Gemini API and Gradio for the user interface.

---

### Multimodal, Speech & Audio

#### [Synthetic Speech Data Pipeline for STT](https://github.com/Veto2922/Synthetic-Speech-Data-Pipeline-For-STT) ([Live Demo](https://huggingface.co/spaces/Abdelrahman2922/stt_data_generator) | [Dataset](https://huggingface.co/datasets/Abdelrahman2922/Egyptian-Arabic-synthetic-stt))
* An end-to-end, modular and resumable pipeline that generates high-quality **Egyptian Arabic** speech datasets for Speech-to-Text training.
* Simulates real-world acoustic conditions such as emotions, multiple speakers, background noise, code-switching and informal dialect variations to improve STT robustness.

#### [AI-Powered Meeting Minutes Generator from YouTube or Audio/Video Files](https://github.com/Veto2922/Meeting-Minutes-Generator)
* Generate professional meeting minutes from YouTube videos or local audio/video files.

#### [Chat with an Image](https://github.com/Veto2922/Chat-with-an-image)
* Ask questions about an image using a multimodal model.

---

### LLM Evaluation

#### [Evaluating Language Models for Harmful Prompt Detection](https://github.com/Veto2922/Evaluating-Language-Models-for-Harmful-Prompt-Detection)
* Compares Gemini Pro, Gemini Flash and AI21 Jurassic-2 Ultra on detecting harmful prompts using accuracy, precision, recall and F1 score on a stratified sample.

---

### Deployment & Serverless

#### [Serverless with Beam Cloud](https://github.com/Veto2922/serverless_with_beam_cloud)
* Serverless deployment setup on Beam Cloud, wired to Supabase and S3-compatible storage through Beam secrets.

---

## Data Science Projects

### [Web Application Firewall based on ML and NLP](https://github.com/Veto2922/Web-Application-Firewall-based-on-ML-and-NLP)
* The Web Application Firewall (WAF) project is aimed at developing a robust and comprehensive solution to safeguard web applications against a wide range of security threats. The project incorporates machine learning techniques for threat detection, real-time monitoring, and response mechanisms to protect web applications from common attacks such as Cross-Site Scripting (XSS), SQL Injection (SQLI), Command Injection (CMDI), and Path Traversal (PATHT).
* **Project Paper:** [Project Paper Link](https://drive.google.com/file/d/1xhJiBsxgZ-nALevpSkK9f_Lcj4FGQE2c/view)
* **Project Video:** [Project Video Link](https://drive.google.com/file/d/1-UlhEx3tYo8vXR7kRDoakTFnEed10TML/view)
* **Project Website:** [Project Website Link](https://waf-app.onrender.com/login?next=%2F)

---

### [Strength Training Tracker (Using Accelerometer and Gyroscope data)](https://github.com/Veto2922/Fitness-tracker-based-on-ML-2)
* This project is the improved version of [Dave Ebbelaar's master's degree project](https://secure-res.craft.do/v2/DkCrM8qa8MpqYUv1hZTca1NmEQN8BUD3jgq4E4hUHHYsSECHyPEAMTuaPRwgmvY9KMGbjTiSXxGeD7e4SJpRu6vjQCpDRVbKBT3ywX4ZgDEdyoWBQqxvdJYxVxyQcMqvptguFPNpAqP4UWV7Ub9hpX9iyYUdXqXhQy4foenh4nasYefmgkpSP3MFzrPaz2Ma6jwhTCgzJSMEvfdNeAywK2Mz1JNqaAk8jUwyVp8zpBNxcQzDiwmvvnWdapkVkZmwRTkNbF3iKM5qbMWgnpQa2fhcEzXebG7qq3tC6etT9mErJRZSBrhEXkvDCRhLnsMD9vPzLALSyuBuX9DR6vfKUUs7qEPXArtHkU52wtg2oWfJShZeHcigvgQhbfgXY1o8QAV8W35YeqQYeVZ8SHwZt9TsfkhUEHReUVBYH7hKKdYEjtsJnkkCZ4ncoC9PSdQsSr8BTb9MbvyZTQfEgvBP2HqmtcM45ZLkj/Mini%20Master%20Project%20-%20Exploring%20the%20Possibilities%20of%20Context%20Aware%20Applications%20for%20Strength%20Training.pdf), and this is a summary of our additions to the project with my team:
  * Achieved performance (99.07% accuracy, 0.64% miscount rate) compared to (98.51% accuracy, 5% miscount rate).
  * Developed a machine learning-powered fitness tracker application (request latency about 1 second).
  * Implemented MLOps practices for scalability and maintainability (MLflow, unit testing, CI/CD, Docker image).
* **Project article:** [Project Paper Link](https://medium.com/@monaanafe3/smart-strength-training-tracker-ef6fc68c5fda)
* **Project Website:** [Project Website Link](https://aem-fitness-app.onrender.com/)

---

### [Tech Skills Map](https://github.com/Veto2922/Tech_Skills_Map-End-to-End-data-science-project-)
* This application helps you find the most suitable job based on your technological skills. Additionally, it suggests skills to develop further in your chosen field.
* Project steps: Feature selection, data cleaning, feature engineering, EDA, data preprocessing, modeling, prediction pipeline, deployment.
* **Project article**: [Medium](https://medium.com/@abdelrahman.m2922/skillsmap-end-to-end-data-science-project-5be5b3062f74)
* **Project website**: [Streamlit](https://techskillsmap.streamlit.app/)

---

### [Analyzing News Impact on Stock Prices and Sentiment Classification](https://github.com/Veto2922/News-Impact-on-Stock-Prices-)
* Explores the impact of news sentiment on stock prices through web scraping, stock data collection, sentiment analysis, EDA, and the evaluation of machine learning and deep learning models.
* **Project article**: [Medium](https://medium.com/@abdelrahman.m2922/analyzing-news-impact-on-stock-prices-and-sentiment-classification-19b29d5fc670)

---

### [Hybrid-based Book Recommendation System](https://github.com/Veto2922/hybrid-based-book-recommender-systems)
* The Hybrid-based Book Recommendation System encompasses an end-to-end development process, incorporating data exploration, cleaning, and the implementation of both content-based and collaborative filtering recommendation systems using Python.
* **Project article**: [Medium](https://medium.com/@abdelrahman.m2922/book-recommendation-system-fa510e2d5a24)

---

### [Movie Recommendation System](https://github.com/Veto2922/Movie-Recommender-System-content-based-)
* This project is dedicated to constructing an advanced movie recommendation system by leveraging popularity and content-based filtering. The model integrates diverse data features, such as genres, cast, crew, overview, release year, runtime, keywords, vote average, and director information, obtained from a comprehensive dataset of several thousand films. The recommendation system employs advanced techniques like cosine similarity and Euclidean distance to enhance the accuracy and personalization of movie suggestions.
* Project steps: Feature selection, data cleaning, feature engineering, data preprocessing, similarity matrix, prediction app, deployment.
* **Project website**: [Streamlit](https://movie-recommender-sys2.streamlit.app/)

---

# Skill Based Projects

## Data Analysis and Visualization

* __[Airbnb-Listing-EDA](https://github.com/Veto2922/Airbnb-Listing-EDA)__: This project involves performing an exploratory data analysis (EDA) on Airbnb listing data for a particular city. The analysis focuses on factors such as price, availability, location, and property type to identify trends and patterns in the demand for Airbnb listings in the city. The project includes data cleaning, visualization, and statistical analysis.

* __[Electronics store sales EDA](https://github.com/Veto2922/My-data-analysis-projects/tree/main/project1_Finance%20Problem)__: In this data analysis project, I took on the challenge of exploring 12 months' worth of sales data for an electronics store. The dataset included a vast array of purchase information, including product types, costs, purchase addresses, and more.

* __[Startup expansion](https://github.com/Veto2922/My-data-analysis-projects/tree/main/project3_startup-expansion)__: In this project, I worked with a comprehensive dataset that provided valuable insights into the dynamics of startup growth, covering key aspects such as location, marketing spending, and revenue, and I made a dashboard and report to ensure that the project's insights were easily digestible.

* __[Tracking Maji Ndogo's water funds (Power BI)](https://github.com/Veto2922/EXPLORE-Al-Integrated-project-Transparency-in-tracking-Maji-Ndogo-s-water-funds)__: Our mission is to communicate with transparency: Where did the money go? We will track the total budget against project completion, monitor teams' performance, and compare budgeted versus actual costs to flag potential corruption, promoting transparency and accountability in addressing Maji Ndogo's water crisis.

* __[Stack Overflow Survey Analysis](https://github.com/Veto2922/Stack-Overflow-survey-Analysis)__

* __[Automated Exploratory Data Analysis](https://github.com/Veto2922/Automated-Exploratory-Data-Analysis)__: An automated EDA tool in Python that pre-processes and visualizes data based on column types.

---

## Machine Learning

* __[FastML With EDA python package (My own package)](https://github.com/Veto2922/Fast-Machine-Learning-With-EDA-python-package/tree/main/FastML_With_EDA)__: FastML_With_EDA is a versatile Python package designed to simplify the machine learning pipeline, from exploratory data analysis (EDA) and preprocessing to automated machine learning (AutoML) model training and evaluation. Whether you're a beginner or an experienced data scientist, FastML provides the tools you need to streamline your workflow and make data-driven decisions.
  * I also created a [web app](https://github.com/Veto2922/streamlit_app_for_FastML_With_EDA_python_package/tree/main) as a GUI for this package.

* __[Student Performance Indicator](https://github.com/Veto2922/Student-Performance-Indicator)__

### Regression
* [House Price Prediction](https://github.com/Veto2922/House-Price-Prediction-for-Sync-intern)
* [Ames House Prices Prediction (Linear Regression)](https://github.com/Veto2922/-Ames-House-Prices-Prediction-Regression-): Train a linear regression model with grid-searched parameters and evaluate it on a test set.

---

### Classification
* __[Heart disease prediction (Logistic Regression)](https://github.com/Veto2922/Heart-disease-prediction-Logistic-Regression-Project-)__: Create a classification model that can predict whether or not a person has the presence of heart disease based on physical features of that person (age, sex, cholesterol, etc...).

* __[Detecting a Rock or a Mine (KNN)](https://github.com/Veto2922/Detecting-a-Rock-or-a-Mine-KNN-Project-)__: Create a machine learning model capable of detecting the difference between a rock or a mine based on the response of the 60 separate sonar frequencies.

* __[Fraud in Wine (SVM)](https://github.com/Veto2922/Fraud-in-Wine-SVM-project-)__: Develop a machine learning model that attempts to predict if a wine is "Legit" or "Fraud" based on various chemical features.

* __[Customer Churn (Tree Methods Focus)](https://github.com/Veto2922/Supervised-Learning-Capstone-Project---Tree-Methods-Focus/tree/main)__: Create a model to predict whether or not a customer will churn using Decision Tree, Random Forest, AdaBoost and Gradient Boosting.

* __[Text Classification (NLP, Naive Bayes)](https://github.com/Veto2922/Text-Classification-Assessment-NLP-project-)__: Classifying text reviews of films as positive or negative.

---

### Clustering
* __[Customer Segmentation for E-commerce (K-Means, PCA)](https://github.com/Veto2922/Project-Customer-Segmentation-for-E-commerce)__: This project focuses on customer segmentation using K-means clustering and PCA (Principal Component Analysis). The goal is to identify distinct groups of customers based on their purchasing behavior in an e-commerce dataset. Customer segmentation enables personalized marketing strategies and recommendations.

* __[Detecting outliers using DBSCAN](https://www.kaggle.com/code/abdalrahminmohammed/clustering-using-dbscan-with-tasks)__

* __[PCA Manual Implementation](https://github.com/Veto2922/PCA-Manual-Implementation)__: Principal Component Analysis (PCA) is a dimensionality reduction technique commonly used in machine learning and data analysis. This project provides step-by-step instructions for implementing PCA.

---

## Recommendation System

* __[Rank and Knowledge base](https://github.com/Veto2922/Recommendation-system-course/tree/main/Task%201%20Rank-Based%2BKnowledge-Based%20Recommendations)__
* [Content based](https://github.com/Veto2922/Movie-Recommender-System-content-based-)
* [Hybrid-based Book Recommendation System](https://github.com/Veto2922/hybrid-based-book-recommender-systems)

---

## Time Series Analysis and Forecasting

* [Monthly Retail Sales Forecasting](https://github.com/Veto2922/Advance-Monthly-Retail-Sales-Forecasting): This project involves forecasting the monthly sales for clothing and clothing accessory stores using LSTM (Long Short-Term Memory) neural networks. The dataset consists of monthly sales data (in millions of dollars, not seasonally adjusted) retrieved from the FRED, Federal Reserve Bank of St. Louis.

* [Time series forecasting using LSTM](https://github.com/Veto2922/TIme-series-forecasting-using-LSTM/tree/main)

---

## Deep Learning

### ANN

* __[TensorFlow and Keras regression](https://colab.research.google.com/drive/1iuFkq_R-8jfBVDSdLUDOOnySf16mG5D1?usp=sharing)__: This project analyzes housing data using Pandas, NumPy, and TensorFlow & Keras. It explores data distribution, geographical properties, and performs feature engineering. A neural network model is built, trained, and evaluated for predicting house prices, achieving insights and predictions.

* __[TensorFlow and Keras classification](https://colab.research.google.com/drive/169CJUosBsreu5rS-qFrAj39mTyu7nvP2?usp=sharing)__: The project conducts t-tests on each feature to assess its significance in predicting a binary target variable (breast cancer diagnosis). It then selects features with p-values below a significance level (0.05). The data is split into training and testing sets, scaled, and used to train a neural network model. It also addresses overfitting by implementing early stopping and dropout techniques.

* __[LendingClub Loan Default Prediction](https://drive.google.com/file/d/1f6csdAqDWvsNOUlk-RGMlGmyg7nelgJ5/view?usp=sharing)__: This project aims to build a deep learning model to predict whether a borrower will repay their loan based on historical loan data from LendingClub. LendingClub is a peer-to-peer lending platform that facilitates loan origination by connecting borrowers with investors. The dataset includes various features such as loan amount, interest rate, borrower employment details, and credit history. The main target variable for prediction is loan_status, which indicates if a loan was "Fully Paid" or "Charged Off" (defaulted).

---

### CNN & Computer Vision

* __[Image Classification with CNN and Transfer learning](https://github.com/Veto2922/Cats-and-Dogs-image-classification-using-CNN/tree/main)__: This project utilizes a Convolutional Neural Network (CNN) with TensorFlow and Keras to classify cat and dog images. It demonstrates transfer learning with the VGG16 model, improving model performance and reducing training time. Additionally, it offers insights into interpreting model decisions, aiding in understanding how the CNN makes predictions based on learned features from the images.

* __[Malaria Cell Image Classification](https://github.com/Veto2922/Malaria-Cell-Image-Classification)__: This project aims to classify cell images as either parasitized or uninfected using a Convolutional Neural Network (CNN). The dataset consists of cell images with labels indicating whether the cells are parasitized by the malaria parasite or not. The goal is to build and train a CNN model that can accurately classify the cell images.

* __[MotionGoal - AI Football Analysis (Computer Vision)](https://github.com/Veto2922/MotionGoal-AI-Football-Analysis-CV-system-)__: Focuses on motion tracking, player speed, and real-world metrics like distance and perspective, using AI for actionable insights in football.

* __[Real-time Mask Detection using MobileNet](https://github.com/Veto2922/Real-time-Mask-Detection-using-MobilNet-for-SYNC-INTERN)__: Real-time face mask detection using MobileNet and a Caffe face detector with OpenCV on a live camera feed.

* __[Sign Language Classification](https://github.com/Veto2922/Sign-Language-Classificat)__: Sign language recognition on the Sign Language MNIST dataset using deep learning.

---

### RNN and LSTMs

* [Monthly Retail Sales Forecasting](https://github.com/Veto2922/Advance-Monthly-Retail-Sales-Forecasting)
* [Time series forecasting using LSTM](https://github.com/Veto2922/TIme-series-forecasting-using-LSTM/tree/main)

---

### SOMs
* __[Self Organizing Map for Fraud Detection](https://github.com/Veto2922/Self-Organizing-Map-for-Fraud-Detection/tree/main)__: Implementation of a Self-Organizing Map (SOM) for detecting fraud in credit card applications. The SOM is trained on a dataset of credit card applications to learn patterns and identify potential outliers that may indicate fraudulent activities.

---

### AutoEncoder

* __[AutoEncoders for Dimensionality Reduction](https://colab.research.google.com/drive/1wwygcu8BoizapvfIOBLuJTEO-3qcPYnX?usp=sharing)__

* __[AutoEncoder for Movie Recommendations](https://github.com/Veto2922/AutoEncoder-for-Movie-Recommendations/tree/main)__: This project implements a Stacked AutoEncoder (SAE) for movie recommendations using PyTorch. The SAE is trained on the MovieLens 100k dataset to learn the underlying patterns in user-movie interactions and predict ratings for unrated movies.

---

### Generative Adversarial Networks (GANs)

* __[Simple GAN](https://colab.research.google.com/drive/1Hi8zGpI5OWCHNXumr65ue8Ne3shPeNmS?usp=sharing)__
* __[DCGAN](https://colab.research.google.com/drive/18FE2XLWu530LT6SfRXAiHt88ZSwX2zV8?usp=sharing)__

---

## Natural Language Processing (NLP)

* __[Text classification using TF-IDF](https://colab.research.google.com/drive/10JI8nvJL5kZ84d2gRi3VwwDMY2WL4ZlS?usp=sharing)__: The goal of this project is to develop a machine learning model that can accurately classify tweets as either related to real disasters or not.

* __[Text Classification with GloVe and LSTM](https://colab.research.google.com/drive/1W6kHzMh7jX5y6JZV731teVVRKyyMpg_u?usp=sharing)__: This project employs LSTM neural networks for text classification on disaster-related messages. It preprocesses and tokenizes text data, utilizes pre-trained word embeddings, and trains the model with Keras. Finally, it evaluates the model's performance, generates predictions, and creates a submission file for a Kaggle competition.

* __[Text Generation with GRU](https://colab.research.google.com/drive/1mixPpl1DGjgSGhu2sYTx4Jyd4p1NHrjs?usp=sharing)__: This code employs TensorFlow and Keras to build a text generation model. It preprocesses Shakespearean text data, creating sequences for training. The model architecture includes an Embedding layer and a GRU layer. After training, the model can generate text based on given starting seeds.

* __[Seq2seq Translation model with LSTM implementation](https://colab.research.google.com/drive/1Ffg3WFRfRFoo-CNLidxCDbtO4jFEwcp0?usp=sharing)__

* __[Seq2seq Translation model with LSTM + Attention implementation](https://colab.research.google.com/drive/1B7tMIEDccE4WGBhwci-yIqXADdu_pXav?usp=sharing)__

* __[Transformers Implementation From scratch](https://colab.research.google.com/drive/1YqtJiJrpaPWtKueitdSCLb1v7tLYhqPZ?usp=sharing)__

* __[Text Classification With BERT huggingface](https://www.kaggle.com/code/abdalrahminmohammed/bert-fine-tuning-with-huggingface)__:
  * Leaderboard score: 0.99872 (first on the leaderboard).
  * Loaded the pre-trained `distilbert-base-uncased` model for sequence classification.
  * Set up training arguments and fine-tuned the model using a `Trainer` object.
  * Trained the model on the tokenized datasets and evaluated it using accuracy and F1 score metrics.
  * Predicted on the validation set in batches and calculated evaluation metrics (confusion matrix, classification report, F1 score).
  * Achieved high accuracy and F1 score on the validation set, indicating a well-performing model.

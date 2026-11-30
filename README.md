# 🏨 Smart Conversational AI Hotel Recommendation System
🔗 **Live Interactive App:** https://smart-conversational-ai-hotel-recommendation.streamlit.app
An interactive hybrid hotel and room recommendation web application built with **Python** and **Streamlit**.

## ✨ Key Features
- **Bilingual NLP Constraint Extraction:** Understands natural language queries in **English and Arabic** to extract destination city, room type, budget, guest count, and desired amenities.
- **Hybrid Recommendation Engine:**
  - **Content-Based Filtering:** Uses `CountVectorizer` and **Cosine Similarity** across room amenities, meal plans, and room types.
  - **Collaborative Filtering:** Uses standardized hotel quality metrics with **K-Nearest Neighbors (KNN)**.
  - **Dynamic Pricing & Discounts:** Integrates median nightly rates, currency formatting, and promotional discount badges.
- **Interactive Controls:** Real-time sidebar filters and adjustable hybrid scoring weights.

## 🚀 How to Run Locally
1. Clone the repository (requires Git LFS for the large pricing dataset):
   ```bash
   git clone [https://github.com/KhaledAlkairi/Smart-Conversational-AI-Hotel-Recommendation.git](https://github.com/KhaledAlkairi/Smart-Conversational-AI-Hotel-Recommendation.git)
   cd Smart-Conversational-AI-Hotel-Recommendation
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Launch the web interface:
   ```bash
   streamlit run app.py
   ```

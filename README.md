# 📰 سیستم دسته‌بندی اخبار فارسی با NLP و یادگیری ماشین

![Python](https://img.shields.io/badge/Python-3.10-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-Framework-green)
![ScikitLearn](https://img.shields.io/badge/ML-ScikitLearn-yellow)
![TensorFlow](https://img.shields.io/badge/DeepLearning-Keras%2FLSTM-red?logo=TensorFlow)



این پروژه یک مدل NLP است که متن خبر فارسی را دریافت کرده و آن را در یکی از **۱۱ موضوع مختلف** دسته‌بندی می‌کند.
همچنین مدل میزان **اعتماد (Confidence Score)** را نمایش می‌دهد.
این سیستم قابلیت اجرا از طریق API را دارد و برای **دیپلوی (Deploy)** آماده است.

---

## ⭐ ویژگی‌ها

- 🔤 پشتیبانی کامل از زبان فارسی
- 🧠 پیش‌پردازش کامل شامل: Normalization، Tokenization، Lemmatization، Stopwords Removal
- 🚀 پیاده‌سازی API با FastAPI
- 🎯 نمایش دسته پیشنهادی + **۳ دسته برتر**
- 💾 ذخیره مدل با Joblib
- 🌐 قابلیت Deployment روی:
  - Railway
  - Render
  - HuggingFace Spaces
  - Docker

---

## 🧠 دسته‌های قابل پیش‌بینی

```python
[
 'آموزشي',
 'اجتماعي',
 'اقتصادي',
 'بهداشتي',
 'تاريخي',
 'سياسي',
 'علمي',
 'فرهنگي',
 'فقهوحقوق',
 'مذهبي',
 'ورزشي'
]
```

---

## 📊 مدل و معماری

| بخش | تکنولوژی |
|------|----------|
| 🤖 مدل یادگیری | [LinearSVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html) |
| 📊 بردارسازی متن | [TF-IDF Transformer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html) |
| 🔤 پردازش زبان فارسی | [Hazm](https://github.com/roshan-research/hazm) |
| ⚡ API Framework | [FastAPI](https://fastapi.tiangolo.com/) |
| 💾 ذخیره‌سازی مدل | [Joblib](https://joblib.readthedocs.io/en/latest/) |

---



### 🔹 Input JSON

```json
{
  "text": "Title: واکنش بازار ارز به تصمیمات جدید اقتصادی دولت\nBody: در پی اعلام بسته جدید سیاست‌های اقتصادی دولت، نرخ ارز در بازار تهران با نوسانات قابل توجهی همراه شد به‌طوری‌که دلار در ساعات ابتدایی معاملات با رشد محسوس مواجه شد اما در ادامه روز با کاهش نسبی به تعادل رسید. کارشناسان اقتصادی معتقدند که دلیل اصلی این نوسانات عدم شفافیت در جزئیات تصمیمات دولتی و انتظار فعالان بازار برای مشخص شدن تکلیف سیاست‌های حمایتی است. در همین حال برخی تحلیلگران هشدار داده‌اند که اگر سیاست‌ها به‌درستی اجرا نشوند، احتمال افزایش دوباره قیمت‌ها در روزهای آینده وجود دارد."
}
```


### 🔹 Output JSON

```json
{
    "model": "LinearSVC",
    "prediction": "اقتصادي",
    "class_id": 2,
    "confidence": 0.6362846463178622,
    "input_text": "Title: واکنش بازار ارز به تصمیمات جدید اقتصادی دولت\nBody: در پی اعلام بسته جدید سیاست‌های اقتصادی دولت، نرخ ارز در بازار تهران با نوسانات قابل توجهی همراه شد به‌طوری‌که دلار در ساعات ابتدایی معاملات با رشد محسوس مواجه شد اما در ادامه روز با کاهش نسبی به تعادل رسید. کارشناسان اقتصادی معتقدند که دلیل اصلی این نوسانات عدم شفافیت در جزئیات تصمیمات دولتی و انتظار فعالان بازار برای مشخص شدن تکلیف سیاست‌های حمایتی است. در همین حال برخی تحلیلگران هشدار داده‌اند که اگر سیاست‌ها به‌درستی اجرا نشوند، احتمال افزایش دوباره قیمت‌ها در روزهای آینده وجود دارد."
}
```

## 🚀 اجرای پروژه

### ۱) نصب وابستگی‌ها

```sh
pip install -r requirements.txt
```

### ۲) اجرای سرور

پس از نصب وابستگی‌ها، برای اجرای سرویس FastAPI دستور زیر را اجرا کنید:

```sh
uvicorn app.main:app --reload
```

### ۳) مشاهده Swagger UI

پس از اجرای سرور، می‌توانید مستندات خودکار API را از لینک زیر مشاهده کنید:
```sh
http://127.0.0.1:8000/docs
```

## 📁 ساختار پروژه

```tree
Persian-News-Classifier/
│
├─ models/
│   ├─ logisticregression_labelencoder.pkl
│   ├─ logisticregression_model.pkl
│   └─ logisticregression_vectorizer.pkl
│   ├─ multinomialnb_labelencoder.pkl
│   ├─ multinomialnb_model.pkl
│   └─ multinomialnb_vectorizer.pkl
│   ├─ svc_labelencoder.pkl
│   ├─ svc_model.pkl
│   └─ svc_vectorizer.pkl
│
├─ app.py
│
│
├─ notebooks/
│   └─ persian_news_classification.ipynb
│
│
├─ requirements.txt
├─ README.md
```

## 🛠 استفاده از مدل بدون API

```python
from joblib import load

model = load("models/svc_model.pkl")
vectorizer = load("models/svc_vectorizer.pkl")
label_encoder = load("models/svc_labelencoder.pkl")

text = "قیمت خودرو دوباره افزایش یافت."
X = vectorizer.transform([text])

prediction = model.predict(X)[0]
label = label_encoder.inverse_transform([prediction])[0]

print("Predicted Category:", label)
```





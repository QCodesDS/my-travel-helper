import nbformat as nbf

nb = nbf.v4.new_notebook()
nb.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.10.0"},
}

cells = []

def md(src): return nbf.v4.new_markdown_cell(src)
def code(src): return nbf.v4.new_code_cell(src)

# ── 1. Tiêu đề ─────────────────────────────────────────────────────────────
cells.append(md("""# ✈️ MyTravelHelper — Notebook Trình bày Quy trình

**Môn học:** Ứng dụng thực tế với Hugging Face  
**Mục tiêu:** Tìm hiểu Hugging Face và vận dụng xây dựng chức năng phân tích thông minh cho ứng dụng du lịch.

---
"""))

# ── 2. Mục tiêu ────────────────────────────────────────────────────────────
cells.append(md("""## 1. Mục tiêu & Phân tích yêu cầu

### 1.1 Mục tiêu
Xây dựng ứng dụng **MyTravelHelper** có khả năng:
- Phân tích cảm xúc của review du lịch (tích cực / tiêu cực)
- Phân loại ý định của người dùng (đặt phòng, tìm nhà hàng, hỏi đường, v.v.)
- Trích xuất thực thể quan trọng (địa điểm, tổ chức, người)
- Phát hiện chủ đề chính trong review (ẩm thực, lưu trú, dịch vụ, v.v.)

### 1.2 Phân tích yêu cầu
| Yêu cầu | Giải pháp |
|---|---|
| Giao diện trực quan | Streamlit |
| AI phân tích ngôn ngữ | Hugging Face Inference API |
| Không cần training model | Dùng pretrained models qua Inference Providers |
| Dễ mở rộng | Kiến trúc module hóa theo từng chức năng |
"""))

# ── 3. Kiến trúc ───────────────────────────────────────────────────────────
cells.append(md("""## 2. Kiến trúc tổng quát (Pipeline)

```
User Input (text)
       │
       ▼
┌─────────────────────────────────────────────┐
│              Streamlit Frontend              │
│   - Text input / batch input                │
│   - Feature toggles (sidebar)               │
│   - Result visualization (Plotly)           │
└──────────────┬──────────────────────────────┘
               │  HTTP POST (JSON)
               ▼
┌─────────────────────────────────────────────┐
│      Hugging Face Inference Providers        │
│                                             │
│  ┌───────────────┐  ┌───────────────────┐  │
│  │ Sentiment     │  │ Zero-shot Intent  │  │
│  │ Analysis      │  │ Classification    │  │
│  │ (DistilBERT)  │  │ (BART-MNLI)       │  │
│  └───────────────┘  └───────────────────┘  │
│  ┌───────────────┐  ┌───────────────────┐  │
│  │ NER           │  │ Topic Detection   │  │
│  │ (BERT-CoNLL)  │  │ (BART-MNLI)       │  │
│  └───────────────┘  └───────────────────┘  │
└─────────────────────────────────────────────┘
               │  JSON Response
               ▼
┌─────────────────────────────────────────────┐
│           Result Processing & UI            │
│   - Parse labels & scores                   │
│   - Render cards, charts, badges            │
└─────────────────────────────────────────────┘
```
"""))

# ── 4. Inference Providers ─────────────────────────────────────────────────
cells.append(md("""## 3. Hugging Face Inference Providers

### 3.1 Inference Providers là gì?
Hugging Face Inference Providers cho phép gọi model ML qua **REST API** mà không cần:
- Tải model về máy
- Cài đặt GPU/môi trường phức tạp
- Training từ đầu

Chỉ cần: **API Token + Model ID + HTTP POST**

### 3.2 Cách thiết lập
```
1. Đăng ký tài khoản tại https://huggingface.co
2. Vào Settings → Access Tokens → New Token (role: Read)
3. Copy token (dạng hf_xxxxxxxx)
4. Lưu vào file .env: HF_TOKEN=hf_xxxxxxxx
```

### 3.3 Endpoint chung
```
POST https://api-inference.huggingface.co/models/{model_id}
Headers: Authorization: Bearer {HF_TOKEN}
Body: {"inputs": "your text here"}
```
"""))

# ── 5. Cài đặt & import ────────────────────────────────────────────────────
cells.append(md("## 4. Thiết lập môi trường"))
cells.append(code("""# Cài đặt thư viện cần thiết
# Chạy trong terminal: pip install -r requirements.txt

# Kiểm tra phiên bản
import requests
import json
import os
from dotenv import load_dotenv

print("✅ requests:", requests.__version__)
print("✅ Môi trường sẵn sàng")
"""))

cells.append(code("""# Load API Token từ .env
load_dotenv()

HF_TOKEN = os.getenv("HF_TOKEN", "")
if HF_TOKEN:
    print(f"✅ Token loaded: {HF_TOKEN[:8]}...")
else:
    # Nhập thủ công nếu chưa có .env
    HF_TOKEN = input("Nhập HF Token của bạn: ").strip()
    print("✅ Token đã nhập")
"""))

# ── 6. Hàm helper ─────────────────────────────────────────────────────────
cells.append(md("## 5. Hàm gọi Hugging Face Inference API"))
cells.append(code("""def hf_inference(model: str, payload: dict, token: str) -> dict | None:
    \"\"\"
    Gọi Hugging Face Inference API.
    
    Args:
        model: Model ID trên HuggingFace (vd: 'facebook/bart-large-mnli')
        payload: Dictionary chứa input (thường {'inputs': text})
        token: HF API Token
    
    Returns:
        Kết quả JSON từ API hoặc None nếu lỗi
    \"\"\"
    url = f"https://api-inference.huggingface.co/models/{model}"
    headers = {"Authorization": f"Bearer {token}"}
    
    response = requests.post(url, headers=headers, json=payload, timeout=30)
    response.raise_for_status()
    return response.json()

print("✅ Hàm hf_inference đã sẵn sàng")
"""))

# ── 7. Giới thiệu models ───────────────────────────────────────────────────
cells.append(md("""## 6. Giới thiệu các Model sử dụng

| Chức năng | Model | Loại | Ghi chú |
|---|---|---|---|
| Sentiment Analysis | `distilbert/distilbert-base-uncased-finetuned-sst-2-english` | Text Classification | Nhẹ, nhanh, chính xác cao cho sentiment |
| Intent Classification | `facebook/bart-large-mnli` | Zero-shot Classification | Không cần fine-tune, linh hoạt với nhãn tùy chỉnh |
| Named Entity Recognition | `dbmdz/bert-large-cased-finetuned-conll03-english` | Token Classification | Nhận dạng LOC, ORG, PER, MISC |
| Topic Detection | `facebook/bart-large-mnli` | Zero-shot Classification | Multi-label, phát hiện nhiều chủ đề cùng lúc |
"""))

# ── 8. Sentiment ───────────────────────────────────────────────────────────
cells.append(md("## 7. Chức năng 1: Phân tích cảm xúc (Sentiment Analysis)"))
cells.append(code("""def analyze_sentiment(text: str, token: str) -> dict:
    \"\"\"
    Phân tích cảm xúc của review du lịch.
    Model: distilbert-base-uncased-finetuned-sst-2-english
    Trả về: POSITIVE / NEGATIVE kèm confidence score
    \"\"\"
    model = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
    result = hf_inference(model, {"inputs": text}, token)
    
    scores = result[0]  # list [{label, score}, ...]
    best = max(scores, key=lambda x: x["score"])
    return {"label": best["label"], "score": best["score"], "all": scores}


# ── Test ──
sample_positive = "The hotel was absolutely wonderful! Staff were incredibly friendly."
sample_negative = "The food was terrible and the room was dirty. Very disappointed."

print("=== Test Sentiment Analysis ===")
for text in [sample_positive, sample_negative]:
    result = analyze_sentiment(text, HF_TOKEN)
    emoji = "😄" if result["label"] == "POSITIVE" else "😞"
    print(f"\\nText: {text[:60]}...")
    print(f"  → {emoji} {result['label']} ({result['score']:.1%})")
"""))

# ── 9. Intent ──────────────────────────────────────────────────────────────
cells.append(md("## 8. Chức năng 2: Phân loại ý định (Intent Classification)"))
cells.append(code("""def analyze_intent(text: str, token: str) -> dict:
    \"\"\"
    Phân loại ý định người dùng trong ngữ cảnh du lịch.
    Sử dụng Zero-shot Classification với BART-MNLI.
    Không cần fine-tune — chỉ cần định nghĩa candidate_labels.
    \"\"\"
    model = "facebook/bart-large-mnli"
    candidate_labels = [
        "book hotel",
        "find restaurant",
        "get travel directions",
        "check weather",
        "find tourist attractions",
        "book flight",
        "ask travel advice",
        "complain about service",
    ]
    payload = {
        "inputs": text,
        "parameters": {"candidate_labels": candidate_labels},
    }
    result = hf_inference(model, payload, token)
    return {
        "labels": result["labels"],
        "scores": result["scores"],
        "top": result["labels"][0],
        "top_score": result["scores"][0],
    }


# ── Test ──
test_intents = [
    "I need to book a room near the Eiffel Tower for this weekend",
    "Can you recommend good local restaurants in Hanoi?",
    "How do I get from the airport to the city center?",
]

print("=== Test Intent Classification ===")
for text in test_intents:
    result = analyze_intent(text, HF_TOKEN)
    print(f"\\nText: {text}")
    print(f"  → 🎯 {result['top'].upper()} ({result['top_score']:.1%})")
    print(f"  Top 3: {list(zip(result['labels'][:3], [f'{s:.0%}' for s in result['scores'][:3]]))}")
"""))

# ── 10. NER ────────────────────────────────────────────────────────────────
cells.append(md("## 9. Chức năng 3: Trích xuất thực thể (Named Entity Recognition)"))
cells.append(code("""def extract_entities(text: str, token: str) -> list:
    \"\"\"
    Nhận dạng và trích xuất các thực thể từ văn bản du lịch.
    Phân loại: LOC (địa điểm), ORG (tổ chức), PER (người), MISC (khác)
    Xử lý subword tokenization (##token) để ghép từ đầy đủ.
    \"\"\"
    model = "dbmdz/bert-large-cased-finetuned-conll03-english"
    result = hf_inference(model, {"inputs": text}, token)
    
    entities = []
    current = None
    for token_info in result:
        word   = token_info.get("word", "")
        entity = token_info.get("entity", "")
        score  = token_info.get("score", 0)
        
        if entity == "O" or score < 0.7:
            current = None
            continue
        
        if entity.startswith("B-"):
            if current:
                entities.append(current)
            current = {"word": word, "type": entity[2:], "score": score}
        elif entity.startswith("I-") and current:
            if word.startswith("##"):
                current["word"] += word[2:]
            else:
                current["word"] += " " + word
            current["score"] = (current["score"] + score) / 2
        else:
            current = None
    if current:
        entities.append(current)
    return entities


# ── Test ──
test_ner = "Rome is an incredible city. We visited the Colosseum and Vatican. Our guide Maria was fantastic. Booking through TripAdvisor was easy."

print("=== Test Named Entity Recognition ===")
print(f"Text: {test_ner}\\n")
entities = extract_entities(test_ner, HF_TOKEN)
type_names = {"LOC": "📍 Địa điểm", "ORG": "🏢 Tổ chức", "PER": "👤 Người", "MISC": "🔷 Khác"}
for ent in entities:
    tname = type_names.get(ent["type"], ent["type"])
    print(f"  {tname}: {ent['word']} ({ent['score']:.0%})")
"""))

# ── 11. Topic ──────────────────────────────────────────────────────────────
cells.append(md("## 10. Chức năng 4: Phát hiện chủ đề (Topic Detection)"))
cells.append(code("""def detect_topics(text: str, token: str) -> dict:
    \"\"\"
    Phát hiện các chủ đề chính trong review du lịch.
    Dùng Zero-shot với multi_label=True để phát hiện nhiều chủ đề đồng thời.
    \"\"\"
    model = "facebook/bart-large-mnli"
    candidate_labels = [
        "accommodation and hotel",
        "food and dining",
        "transportation",
        "tourist attractions and sightseeing",
        "customer service",
        "price and value",
        "safety and security",
        "local culture and experience",
        "weather and environment",
        "entertainment and nightlife",
    ]
    payload = {
        "inputs": text,
        "parameters": {
            "candidate_labels": candidate_labels,
            "multi_label": True,  # ← Cho phép nhiều chủ đề
        },
    }
    result = hf_inference(model, payload, token)
    pairs = list(zip(result["labels"], result["scores"]))
    top = [(l, s) for l, s in pairs if s > 0.15][:5]
    return {"topics": top, "all_labels": result["labels"], "all_scores": result["scores"]}


# ── Test ──
test_review = "Rome is incredible but our tour guide was disappointing. The Colosseum was breathtaking, transportation was chaotic and expensive. Food was amazing though!"

print("=== Test Topic Detection ===")
print(f"Review: {test_review}\\n")
result = detect_topics(test_review, HF_TOKEN)
print("Các chủ đề phát hiện được (score > 15%):")
for label, score in result["topics"]:
    bar = "█" * int(score * 20)
    print(f"  {label:<35} {bar} {score:.0%}")
"""))

# ── 12. Demo tổng hợp ──────────────────────────────────────────────────────
cells.append(md("## 11. Demo tổng hợp: Phân tích một review đầy đủ"))
cells.append(code("""def full_analysis(text: str, token: str):
    \"\"\"Chạy toàn bộ pipeline phân tích trên một đoạn văn bản.\"\"\"
    print("=" * 60)
    print(f"📝 Input: {text}")
    print("=" * 60)
    
    # 1. Sentiment
    sent = analyze_sentiment(text, token)
    emoji = "😄" if sent["label"] == "POSITIVE" else "😞"
    print(f"\\n😊 SENTIMENT: {emoji} {sent['label']} ({sent['score']:.1%})")
    
    # 2. Intent
    intent = analyze_intent(text, token)
    print(f"\\n🎯 INTENT: {intent['top'].upper()} ({intent['top_score']:.1%})")
    
    # 3. NER
    entities = extract_entities(text, token)
    if entities:
        print(f"\\n📍 ENTITIES:")
        for e in entities:
            print(f"    [{e['type']}] {e['word']} ({e['score']:.0%})")
    
    # 4. Topics
    topics = detect_topics(text, token)
    print(f"\\n🗂️  TOPICS:")
    for label, score in topics["topics"][:3]:
        print(f"    • {label} ({score:.0%})")
    
    print("\\n" + "=" * 60)


# ── Chạy thử ──
test_text = "We stayed at the Marriott in Paris. The room was beautiful with an Eiffel Tower view. The concierge Jean was very helpful. Highly recommend booking directly on their website!"

full_analysis(test_text, HF_TOKEN)
"""))

# ── 13. Chạy app ───────────────────────────────────────────────────────────
cells.append(md("""## 12. Chạy ứng dụng Streamlit

```bash
# Trong terminal, tại thư mục MyTravelHelper/
streamlit run app.py
```

Ứng dụng sẽ mở tại `http://localhost:8501`

### Các tính năng chính của app:
- **Tab "Phân tích đơn lẻ"**: Nhập 1 đoạn text, chọn các chức năng, xem kết quả dạng card + biểu đồ
- **Tab "Phân tích nhiều review"**: Nhập nhiều review, xem tổng kết cảm xúc
- **Sidebar**: Nhập token, bật/tắt từng chức năng phân tích

### Chức năng mở rộng (phần nâng cao):
1. **Sentiment multi-aspect**: Phân tích cảm xúc theo từng khía cạnh (khách sạn, đồ ăn, dịch vụ)  
2. **Intent + Entity extraction**: Nhận diện ý định và trích xuất thực thể liên quan  
3. **Topic detection từ review**: Phát hiện và visualize chủ đề bằng radar chart

---
*Notebook này trình bày toàn bộ quy trình xây dựng MyTravelHelper sử dụng Hugging Face Inference Providers.*
"""))

nb.cells = cells

# Ghi file
with open("/home/claude/MyTravelHelper/notebook.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print("✅ notebook.ipynb đã được tạo thành công!")
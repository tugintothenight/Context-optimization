# Tối ưu context cho chatbot hỏi đáp tài liệu
## 1. Các kỹ thuật áp dụng:
- Rerank
- Nén ngữ cảnh
- Cấu trúc hoá ngữ cảnh
- Nén trí nhớ hội thoại
- ~~GraphRAG~~: truy vấn chính xác nhưng tốn nhiều token hơn RAG thường do phải tìm tất cả các node sau node có liên quan đến truy vấn
## 2. Kết quả
- File thử nghiệm: `Cortex.pdf` : pdf về Hydra DB
- Câu hỏi thử nghiệm:
    + kiến trúc trí nhớ Hydra DB là gì
    + Nó có những nhược điểm hay rủi ro nào?
    + Dựa vào cuộc trò chuyện nãy giờ, hãy tóm tắt lại mục đích và rủi ro của dự án này
- Kết quả thực nghiệm: 
    |câu hỏi| input RAG tối ưu | input rag thường|% tiết kiệm|
    |-|-|-|-|
    |1|76|453|83,22%|
    |2|1014|2128|52,35%|
    |3|1732|3408|49,18%|
- Tổng kết sau chuỗi 3 hội thoại:
![alt text](image.png)

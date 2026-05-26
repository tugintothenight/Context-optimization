import os
import sys
from dotenv import load_dotenv

load_dotenv()

def log_safe(message: str):
    sys.stderr.write(message + "\n")
    sys.stderr.flush()

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from flashrank import Ranker, RerankRequest

class CustomStandardRAG:
    def __init__(self, pdf_path="cortex.pdf", working_dir="./faiss_db"):
        self.pdf_path = pdf_path
        self.working_dir = working_dir
        self.vector_store = None
        self._initialize_engine()

    def _initialize_engine(self):
        log_safe("[RAG] Đang khởi động ...")
        try:
            # 1. KHỞI TẠO EMBEDDING 
            api_key = os.getenv("OPENROUTER_API_KEY")
            
            self.embeddings = OpenAIEmbeddings(
                model="qwen/qwen3-embedding-8b",
                api_key=api_key, 
                base_url="https://openrouter.ai/api/v1" 
            )

            # 2. KIỂM TRA DATABASE
            if os.path.exists(self.working_dir) and os.listdir(self.working_dir):
                log_safe(f"[RAG] Tải Database cũ từ '{self.working_dir}'...")
                self.vector_store = FAISS.load_local(
                    self.working_dir, 
                    self.embeddings,
                    allow_dangerous_deserialization=True # FAISS bắt buộc bật cái này khi load từ ổ cứng local
                )
                log_safe("[RAG] Nạp thành công!")
            else:
                log_safe(f"[RAG] Chưa có Index. Đang băm file '{self.pdf_path}'...")
                
                # A. Đọc PDF
                loader = PyPDFLoader(self.pdf_path)
                documents = loader.load()
                
                # B. Chunking 
                text_splitter = RecursiveCharacterTextSplitter(
                    chunk_size=500,
                    chunk_overlap=100,
                    separators=["\n\n", "\n", ".", " ", ""]
                )
                chunks = text_splitter.split_documents(documents)
                log_safe(f"[RAG] Đã cắt file thành {len(chunks)} mảnh dữ liệu nhỏ.")

                # C. embedding và nạp vào FAISS
                log_safe("[RAG] Embedding...")
                self.vector_store = FAISS.from_documents(chunks, self.embeddings)
                
                # D. Lưu xuống ổ cứng
                self.vector_store.save_local(self.working_dir)
                log_safe(f"[RAG] Đã lưu Database tại '{self.working_dir}'")

        except Exception as e:
            log_safe(f"[RAG] Lỗi khởi tạo: {e}")

    def ranking(self, query: str, candidates: list, top_n: int = 5) -> list:
        """Rerank lại các đoạn văn theo mức độ liên quan với câu hỏi"""
        try:
            ranker = Ranker()
            rerank_request = RerankRequest(
                query=query,
                passages=candidates
            )
            reranked = ranker.rerank(rerank_request)[:top_n] # Lấy top N đoạn liên quan nhất
            return reranked
        except Exception as e:
            log_safe(f"[RAG] Lỗi Rerank: {e}")
            return candidates # Trường hợp lỗi thì trả về thứ tự cũ không thay đổi

    def search(self, query: str, top_k: int = 10) -> str:
        """Truy xuất tài liệu: Tìm K đoạn văn liên quan nhất và ghép lại thành Context"""
        if not self.vector_store:
            return "Lỗi: Vector Database chưa sẵn sàng."
            
        try:
            # 1. Quét FAISS lấy Top K đoạn thô (Trả về List[Document])
            raw_docs = self.vector_store.similarity_search(query, k=top_k)
            candidates = []
            for i, doc in enumerate(raw_docs):
                candidates.append({
                    "id": i,
                    "text": doc.page_content,
                })
                
            reranked_results = self.ranking(query, candidates)
            context = "\n\n---\n\n".join([item["text"] for item in reranked_results])
            return context
            
        except Exception as e:
            return f"Lỗi truy xuất RAG: {e}"

# Khởi tạo lõi để file compare.py có thể import
normal_rag = CustomStandardRAG()
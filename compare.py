import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import time
import json
import asyncio
import websockets
import tiktoken
import dotenv
dotenv.load_dotenv()
OPENFANG_WS_URL = os.getenv("OPENFANG_WS_URL")
TEST_QUERY = "tìm nội dung liên quan đến hydra db"
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from memory_core.rag import normal_rag as faiss_rag 

COMPRESSOR_AI = ChatOpenAI(
    model="openrouter/free", 
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
    temperature=0.1 
)

TEST_QUERIES = [
    "kiến trúc trí nhớ Hydra DB là gì",
    "Nó có những nhược điểm hay rủi ro nào?",
    "Dựa vào cuộc trò chuyện nãy giờ, hãy tóm tắt lại mục đích và rủi ro của dự án này."
]

def count_tokens(text: str) -> int:
    try: return len(tiktoken.get_encoding("cl100k_base").encode(str(text)))
    except Exception: return 0

async def ask_openfang(prompt: str) -> str:
    final_response = ""
    try:
        async with websockets.connect(OPENFANG_WS_URL, ping_interval=None) as ws:
            await ws.send(json.dumps({"action": "send_message", "content": prompt}))
            while True:
                response_str = await ws.recv()
                data = json.loads(response_str)
                if data.get("type") == "text_delta":
                    final_response += data.get("content", "")
                elif data.get("type") in ["response", "silent_complete"]:
                    break
        return final_response
    except Exception as e: return f"Lỗi WS: {e}"

def semantic_compress_docs(query: str, raw_docs: str) -> str:
    """NÉN TÀI LIỆU (Rerank -> Compress -> Structured Context)"""
    prompt = (
        f"Bạn là màng lọc dữ liệu. Nhiệm vụ của bạn là đọc TÀI LIỆU THÔ bên dưới, "
        f"và TRÍCH XUẤT những thông tin thực sự liên quan đến CÂU HỎI. "
        f"Trình bày lại dưới dạng gạch đầu dòng (Structured Context) thật ngắn gọn. "
        f"Bỏ qua mọi thông tin rác.\n\n"
        f"[CÂU HỎI]: {query}\n\n[TÀI LIỆU THÔ]:\n{raw_docs}"
    )
    return COMPRESSOR_AI.invoke([HumanMessage(content=prompt)]).content

def compress_memory(history_list: list) -> str:
    """NÉN LỊCH SỬ (Compress Memory)"""
    if len(history_list) <= 2:
        return "\n".join(history_list) # Ít quá thì không cần nén
    
    raw_history = "\n".join(history_list[:-2]) # Lấy các câu cũ ra nén, giữ lại 2 câu mới nhất
    prompt = f"Tóm tắt thật ngắn gọn các ý chính của cuộc trò chuyện sau trong 2-3 câu:\n{raw_history}"
    summary = COMPRESSOR_AI.invoke([HumanMessage(content=prompt)]).content
    
    # Trả về: Bản tóm tắt cũ + 2 câu chat mới nhất
    return f"[Tóm tắt cuộc trò chuyện trước đó]: {summary}\n" + "\n".join(history_list[-2:])

# CHẠY BENCHMARK
async def run_arena():
    print("So sánh trước và sau khi tối ưu RAG")
    # ----- 1. RAG TỐI ƯU -----
    print("\n\n" + "="*50)
    print("- RAG TỐI ƯU")
    print("="*50)
    optimized_history = []
    optimized_total_in = 0
    
    for i, query in enumerate(TEST_QUERIES, 1):
        print(f"\n-- Lượt {i}: user: {query}")

        raw_docs = faiss_rag.search(query)
        start_compress = time.time()
        structured_docs = semantic_compress_docs(query, raw_docs)
        compress_time = time.time() - start_compress
        compressed_history = compress_memory(optimized_history) if optimized_history else "Chưa có"
        full_prompt = f"[LỊCH SỬ ĐÃ NÉN]:\n{compressed_history}\n\n[TÀI LIỆU TINH GỌN]:\n{structured_docs}\n\n[CÂU HỎI]: {query}"
        in_tokens = count_tokens(full_prompt)
        optimized_total_in += in_tokens

        print("--- AI đang trả lời...")
        start_time = time.time()
        answer = await ask_openfang(full_prompt)
        print("--- kết quả trả lời: ", answer)
        print(f"--- Thời gian nén: {compress_time:.2f}s | Trả lời: {time.time() - start_time:.2f}s | Token nạp vào: {in_tokens}")

        optimized_history.append(f"user: {query}")
        optimized_history.append(f"AI: {answer}")
        time.sleep(3)

    # ----- 2. RAG KHÔNG TỐI ƯU -----
    print("="*50)
    print("- RAG KHÔNG TỐI ƯU---")
    unoptimized_history = []
    unoptimized_total_in = 0
    
    for i, query in enumerate(TEST_QUERIES, 1):
        print(f"\n-- Lượt {i}: user: {query}")
        raw_docs = faiss_rag.search(query)
        history_text = "\n".join(unoptimized_history) if unoptimized_history else "Chưa có"
        full_prompt = f"[LỊCH SỬ]:\n{history_text}\n\n[TÀI LIỆU]:\n{raw_docs}\n\n[CÂU HỎI]: {query}"
        in_tokens = count_tokens(full_prompt)
        unoptimized_total_in += in_tokens
        
        print("--- AI đang trả lời...")
        start_time = time.time()
        answer = await ask_openfang(full_prompt)
        print("--- kết quả trả lời: ", answer)
        print(f"--- Thời gian: {time.time() - start_time:.2f}s | Token nạp vào: {in_tokens}")

        unoptimized_history.append(f"user: {query}")
        unoptimized_history.append(f"AI: {answer}")
        time.sleep(3)

    # TỔNG KẾT
    print("\n" + "_"*20)
    print(" BẢNG tổng kết chi phí Token ".center(40, "_"))
    print(f"-- RAG Không tối ưu: Tiêu thụ tổng cộng {unoptimized_total_in} Tokens đầu vào.")
    print(f"-- RAG Tối ưu:       Tiêu thụ tổng cộng {optimized_total_in} Tokens đầu vào.")
    
    saved_percent = ((unoptimized_total_in - optimized_total_in) / unoptimized_total_in) * 100
    print(f"RAG Tối ưu đã tiết kiệm được {saved_percent:.2f}% chi phí Token cho hệ thống")

if __name__ == "__main__":
    asyncio.run(run_arena())
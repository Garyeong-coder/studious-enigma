# langchain + GEMINI RAG 예시
# 필요한 패키지 설치
# pip install langchain-google-genai langchain-core langchain langchain-community

from langchain.memory import ChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, AIMessage
import google.generativeai as genai
from dotenv import load_dotenv
import os

# === API 키 설정 ===
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")  # 환경 변수에서 API 키를 가져오기
genai.configure(api_key=api_key)
GEMINI_API_KEY = api_key  # 실제 API 키로 변경

# === Gemini 모델 설정 ===
chat = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=GEMINI_API_KEY,
    temperature=0.3,
    convert_system_message_to_human=True
)

# === 프롬프트 템플릿 설정 ===
question_answering_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """당신은 도시 정책 전문가입니다. 주어진 문서들을 바탕으로 정확하고 상세한 답변을 제공하세요.

제공된 Context:
{context}

답변 시 다음을 고려하세요:
1. 구체적인 정책명과 시행 연도를 명시하세요
2. 수치나 목표가 있다면 정확히 인용하세요
3. 여러 정책이 있다면 체계적으로 정리하세요
4. 출처 문서의 정보만 사용하세요"""
    ),
    MessagesPlaceholder(variable_name="messages"),
])

# === 문서 체인 생성 ===
document_chain = create_stuff_documents_chain(chat, question_answering_prompt)

# === 샘플 문서 데이터 (서울시 온실가스 저감 정책) ===
sample_docs = [
    Document(
        page_content="""
        서울시는 '2050 온실가스 넷제로' 달성을 목표로 다양한 정책을 추진하고 있다.
        주요 정책으로는 건물 부문에서 '건물 온실가스 총량제한제'를 2023년부터 시행하여
        대형건물의 온실가스 배출량을 20% 감축하도록 했다.
        또한 '그린 리모델링' 사업을 통해 노후 건물의 에너지 효율을 개선하고 있다.
        """,
        metadata={"source": "서울시 기후변화 대응 종합계획", "year": "2023"}
    ),
    Document(
        page_content="""
        교통 부문에서는 전기버스 확대 정책을 추진하여 2025년까지 시내버스의 50%를
        전기버스로 전환할 계획이다. 현재 1,200대의 전기버스가 운행 중이며,
        2025년까지 4,000대로 확대할 예정이다.
        또한 자전거 이용 활성화를 위해 '따릉이' 서비스를 확대하고 자전거 도로를 늘리고 있다.
        """,
        metadata={"source": "서울시 교통정책 백서", "year": "2024"}
    ),
    Document(
        page_content="""
        신재생에너지 확대를 위해 '태양광 시민펀드'와 '미니 태양광 보급사업'을 운영하고 있다.
        2024년 기준 서울시 내 태양광 발전용량은 300MW에 달하며,
        2030년까지 800MW로 확대할 계획이다.
        또한 시민참여를 통한 '1가구 1발전소' 운동도 활발히 진행되고 있다.
        """,
        metadata={"source": "서울시 에너지정책 현황", "year": "2024"}
    ),
    Document(
        page_content="""
        폐기물 감량을 위해 '일회용품 없는 서울' 정책을 추진하여
        공공기관과 대형마트에서 일회용품 사용을 금지했다.
        또한 음식물쓰레기 줄이기 캠페인과 재활용품 분리배출 확대를 통해
        2022년 대비 생활폐기물을 15% 감축했다.
        """,
        metadata={"source": "서울시 폐기물 관리계획", "year": "2023"}
    )
]

# === 기본 예시 (원본 코드와 동일) ===
print("=== 기본 RAG with Memory 예시 ===")

# 채팅 메시지 저장할 메모리 객체 생성
chat_history = ChatMessageHistory()

# 사용자 질문을 메모리에 저장
chat_history.add_user_message("서울시의 온실가스 저감 정책에 대해 알려줘.")

# 문서 검색하고 답변 생성
answer = document_chain.invoke({
    "messages": chat_history.messages,
    "context": sample_docs,
})

# 생성된 답변 메모리에 저장
chat_history.add_ai_message(answer)

print("질문:", chat_history.messages[0].content)
print("\n답변:")
print(answer)

# === 대화 이어가기 예시 ===
print("\n" + "="*60)
print("=== 대화 이어가기 예시 ===")

# 두 번째 질문 추가
chat_history.add_user_message("그 중에서 교통 부문 정책을 더 자세히 설명해줘.")

# 이전 대화 맥락을 포함한 답변 생성
answer2 = document_chain.invoke({
    "messages": chat_history.messages,
    "context": sample_docs,
})

chat_history.add_ai_message(answer2)

print("두 번째 질문:", chat_history.messages[2].content)
print("\n답변:")
print(answer2)

# === 향상된 메모리 관리 클래스 ===
class EnhancedChatMemory:
    """향상된 채팅 메모리 관리 클래스"""

    def __init__(self, max_messages=20):
        self.history = ChatMessageHistory()
        self.max_messages = max_messages

    def add_interaction(self, user_question: str, ai_answer: str):
        """사용자 질문과 AI 답변을 한 번에 추가"""
        self.history.add_user_message(user_question)
        self.history.add_ai_message(ai_answer)
        self._trim_history()

    def _trim_history(self):
        """메시지 개수 제한으로 메모리 관리"""
        while len(self.history.messages) > self.max_messages:
            self.history.messages.pop(0)

    def get_messages(self):
        """현재 메시지들 반환"""
        return self.history.messages

    def clear(self):
        """메모리 초기화"""
        self.history.clear()

    def get_conversation_summary(self):
        """대화 요약 반환"""
        if not self.history.messages:
            return "대화 없음"

        user_questions = []
        for msg in self.history.messages:
            if isinstance(msg, HumanMessage):
                user_questions.append(msg.content[:50] + "...")

        return f"총 {len(user_questions)}개의 질문: " + " | ".join(user_questions)

# === 향상된 메모리 사용 예시 ===
print("\n" + "="*60)
print("=== 향상된 메모리 관리 예시 ===")

enhanced_memory = EnhancedChatMemory(max_messages=10)

# 여러 질문-답변 시뮬레이션
qa_pairs = [
    "서울시 건물 부문 온실가스 정책은?",
    "전기버스 현황은 어떻게 되나요?",
    "태양광 발전 계획에 대해 알려주세요.",
    "폐기물 감량 정책의 성과는?"
]

for i, question in enumerate(qa_pairs, 1):
    print(f"\n--- {i}번째 대화 ---")

    # 임시 메모리에 질문 추가
    temp_history = ChatMessageHistory()
    for msg in enhanced_memory.get_messages():
        temp_history.messages.append(msg)
    temp_history.add_user_message(question)

    # 답변 생성
    answer = document_chain.invoke({
        "messages": temp_history.messages,
        "context": sample_docs,
    })

    # 향상된 메모리에 저장
    enhanced_memory.add_interaction(question, answer)

    print(f"질문: {question}")
    print(f"답변: {answer[:150]}...")

# 대화 요약 출력
print(f"\n📊 대화 요약: {enhanced_memory.get_conversation_summary()}")

# === 메모리와 함께하는 스트리밍 RAG ===
def create_streaming_rag_with_memory():
    """메모리 기능이 있는 스트리밍 RAG 체인"""

    streaming_chat = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        google_api_key=GEMINI_API_KEY,
        temperature=0.3,
        convert_system_message_to_human=True,
        streaming=True
    )

    return create_stuff_documents_chain(streaming_chat, question_answering_prompt)

# === 대화형 RAG 시스템 ===
def interactive_rag_system():
    """대화형 RAG 시스템 시뮬레이션"""

    print("\n" + "="*60)
    print("=== 대화형 RAG 시스템 시뮬레이션 ===")

    memory = EnhancedChatMemory()

    # 시뮬레이션 대화
    conversations = [
        "서울시 온실가스 정책 중 가장 효과적인 것은?",
        "2025년까지의 구체적인 목표가 있나요?",
        "시민들이 참여할 수 있는 방법은?",
        "다른 도시와 비교했을 때 서울시 정책의 특징은?"
    ]

    for i, question in enumerate(conversations, 1):
        print(f"\n🗣️ 사용자: {question}")

        # 현재까지의 대화 맥락 포함
        temp_history = ChatMessageHistory()
        for msg in memory.get_messages():
            temp_history.messages.append(msg)
        temp_history.add_user_message(question)

        # 답변 생성
        try:
            answer = document_chain.invoke({
                "messages": temp_history.messages,
                "context": sample_docs,
            })

            memory.add_interaction(question, answer)
            print(f"🤖 AI: {answer}")

        except Exception as e:
            print(f"❌ 오류 발생: {e}")

        # 진행 상황 표시
        print(f"\n📈 현재 대화 수: {len(memory.get_messages())//2}")

# === 메모리 분석 및 통계 ===
def analyze_conversation_history(memory: EnhancedChatMemory):
    """대화 히스토리 분석"""

    messages = memory.get_messages()
    user_messages = [msg for msg in messages if isinstance(msg, HumanMessage)]
    ai_messages = [msg for msg in messages if isinstance(msg, AIMessage)]

    print("\n📊 대화 분석:")
    print(f"   총 메시지 수: {len(messages)}")
    print(f"   사용자 질문 수: {len(user_messages)}")
    print(f"   AI 답변 수: {len(ai_messages)}")
    print(f"   평균 질문 길이: {sum(len(msg.content) for msg in user_messages) / len(user_messages):.1f}자" if user_messages else "N/A")
    print(f"   평균 답변 길이: {sum(len(msg.content) for msg in ai_messages) / len(ai_messages):.1f}자" if ai_messages else "N/A")

# === 실행 및 테스트 ===
if __name__ == "__main__":
    # 대화형 시스템 실행
    interactive_rag_system()

    # 메모리 분석
    analyze_conversation_history(enhanced_memory)

    print("\n✅ LangChain Memory + Gemini RAG 시스템이 완료되었습니다!")
    print("\n🔧 주요 기능:")
    print("   ✓ 대화 맥락 유지")
    print("   ✓ 메모리 자동 관리")
    print("   ✓ 향상된 프롬프트")
    print("   ✓ 대화 분석 도구")
    print("   ✓ 스트리밍 지원")
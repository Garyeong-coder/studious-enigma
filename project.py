import google.generativeai as genai
from dotenv import load_dotenv
import os
import streamlit as st

# 환경 설정
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    st.error("GOOGLE_API_KEY가 필요합니다!")
    st.stop()

genai.configure(api_key=api_key)

# 모델 설정 (캐시 사용으로 리소스 효율화)
@st.cache_resource
def get_model():
    """Gemini 2.5 Flash 모델을 가져옵니다."""
    return genai.GenerativeModel('gemini-1.5-flash')

model = get_model()

def generate_feedback(writing_type, student_text):
    """학생의 글에 대한 피드백을 생성합니다."""
    try:
        # AI에게 역할을 부여하고, 글의 종류에 맞는 피드백을 요청하는 프롬프트
        prompt = f"""
        당신은 초등학생과 중학생을 위한 친절하고 이해하기 쉬운 글쓰기 선생님입니다.
        학생이 제출한 '{writing_type}' 종류의 글을 분석하고, 긍정적인 칭찬 한두 가지와 함께 개선할 점 한 가지를 구체적인 예시를 들어 설명해주세요.
        답변은 항상 부드럽고 격려하는 말투를 사용해야 합니다.

        ---
        학생의 글:
        {student_text}
        ---
        """

        response = model.generate_content(
            prompt,
            generation_config={
                "temperature": 0.3,
                "max_output_tokens": 500, # 피드백 길이를 충분히 확보
            }
        )
        return response.text
    except Exception as e:
        print(f"오류 발생: {e}")
        return "피드백을 생성하는 중에 오류가 발생했어요. 다시 시도해 주세요."

# --- Streamlit 앱 UI 설정 ---
st.title("✍️ 학생 글 분석 챗봇")
st.write("글의 종류를 선택하고 글을 입력하면, AI가 피드백을 제공합니다.")

# 사이드바
with st.sidebar:
    st.header("📝 활용 가능한 글 종류")
    writing_type = st.radio("분석할 글의 종류를 선택하세요:", ('편지글', '주장하는 글', '일기'))

    if st.button("대화 초기화"):
        st.session_state.messages = []
        st.rerun()

# 세션 상태 초기화
if "messages" not in st.session_state:
    st.session_state.messages = []

# 이전 대화 내용 표시
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# 사용자 입력 처리
if prompt := st.chat_input("여기에 글을 입력하세요..."):
    # 사용자 메시지 저장 및 표시
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    # AI 피드백 생성 및 표시
    with st.chat_message("assistant"):
        with st.spinner("AI 선생님이 글을 읽고 있어요..."):
            feedback = generate_feedback(writing_type, prompt)
            st.write(feedback)
            # AI 응답 저장
            st.session_state.messages.append({"role": "assistant", "content": feedback})

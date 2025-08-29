import google.generativeai as genai
from datetime import datetime
import pytz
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

# 매우 간단한 모델 설정
@st.cache_resource
def get_simple_model():
    return genai.GenerativeModel('gemini-2.5-flash')

model = get_simple_model()

def get_current_time(timezone='Asia/Seoul'):
    """시간 조회"""
    try:
        tz = pytz.timezone(timezone)
        return datetime.now(tz).strftime("%Y-%m-%d %H:%M:%S %Z")
    except:
        return "시간 조회 실패"

def ultra_safe_generate(prompt):
    """매우 안전한 텍스트 생성"""
    try:
        # 매우 간단하고 안전한 설정
        response = model.generate_content(
            prompt,
            generation_config={
                "temperature": 0.1,
                "max_output_tokens": 200,
            }
        )

        # 다양한 방법으로 텍스트 추출 시도
        try:
            return response.text
        except:
            # response.text 실패 시 대안
            if hasattr(response, 'candidates') and response.candidates:
                candidate = response.candidates[0]
                if hasattr(candidate, 'content') and candidate.content:
                    if hasattr(candidate.content, 'parts') and candidate.content.parts:
                        for part in candidate.content.parts:
                            if hasattr(part, 'text'):
                                return part.text

            # 완전히 실패한 경우
            return "죄송합니다. 응답을 생성할 수 없습니다."

    except Exception as e:
        return f"오류: {str(e)}"

# Streamlit 앱
st.title("🤖 Ultra Safe 챗봇")
st.write("가장 기본적인 기능만 제공하는 안전한 챗봇")

# 세션 상태
if "messages" not in st.session_state:
    st.session_state.messages = []

# 메시지 표시
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# 사용자 입력
if prompt := st.chat_input("메시지 입력"):
    # 사용자 메시지 추가
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    # AI 응답
    with st.chat_message("assistant"):
        # 시간 관련 질문인지 확인
        if any(word in prompt.lower() for word in ['시간', '시각', 'time']):
            time_info = get_current_time()
            simple_response = f"현재 서울 시간은 {time_info}입니다."
        else:
            # 매우 간단한 응답 생성
            simple_response = ultra_safe_generate(f"다음에 대해 간단히 답변: {prompt}")

        st.write(simple_response)
        st.session_state.messages.append({"role": "assistant", "content": simple_response})

# 사이드바
with st.sidebar:
    st.header("🛠️ 기능")
    st.write("- 기본 대화")
    st.write("- 시간 조회")
    st.write("- 안전한 응답")

    if st.button("초기화"):
        st.session_state.messages = []
        st.rerun()

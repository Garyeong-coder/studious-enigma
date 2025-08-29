import google.generativeai as genai
from dotenv import load_dotenv
import os
import streamlit as st
import json

# --- 초기 설정 ---
# 환경 변수 및 API 키 설정
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    st.error("GOOGLE_API_KEY가 필요합니다!")
    st.stop()
genai.configure(api_key=api_key)

# 모델 로드 (캐시 사용)
@st.cache_resource
def get_model():
    """Gemini 1.5 Flash 모델을 가져옵니다."""
    return genai.GenerativeModel('gemini-1.5-flash-latest')
model = get_model()

# --- 핵심 기능 함수 ---

def evaluate_writing(user_input, writing_type):
    """자체 루브릭을 기준으로 글을 평가하고 점수와 피드백을 반환합니다."""
    prompt = f"""
    당신은 초등학생과 중학생을 위한 공정한 글쓰기 심사위원입니다.
    학생이 제출한 '{writing_type}' 글을 아래의 루브릭에 따라 채점하고, 점수에 맞는 피드백을 제공해주세요.

    <루브릭>
    1. 주제의 명확성 (30점): 글의 중심 생각이나 이야기가 명확하게 드러나는가?
    2. 내용의 풍부함 (40점): 구체적인 예시, 묘사, 느낌이 잘 표현되어 글이 생생한가?
    3. 글의 구조 (30점): 서론-본론-결론 혹은 시작-중간-끝의 흐름이 자연스러운가?

    <처리 지침>
    1. 루브릭에 따라 글을 채점하여 총점을 계산합니다.
    2. 총점이 80점 이상이면, 피드백은 "정말 훌륭해요! 이 글은 완성된 것 같아요."와 같이 더 이상 수정할 필요가 없다는 최종 칭찬과 격려의 메시지를 담아주세요.
    3. 총점이 80점 미만이면, 칭찬할 부분과 함께 개선할 점 한 가지를 구체적인 예시를 들어 친절하게 설명해주세요.
    4. 반드시 아래와 같은 JSON 형식으로만 응답해야 합니다. 다른 설명은 절대 추가하지 마세요.

    {{
      "score": <계산된 총점>,
      "feedback": "<점수에 따른 피드백 내용>"
    }}

    <학생의 글>
    {user_input}
    """
    try:
        response = model.generate_content(
            prompt,
            generation_config={
                "temperature": 0.3,
                "max_output_tokens": 800,
                "response_mime_type": "application/json",
            }
        )
        result = json.loads(response.text)
        return result['score'], result['feedback']
    except Exception as e:
        print(f"오류 발생: {e}")
        return 0, "피드백을 생성하는 중에 오류가 발생했어요. 다시 시도해 주세요."

def generate_chat_response(user_input):
    """사용자의 질문에 대해 자유롭게 대화하는 응답을 생성합니다."""
    prompt = f"""
    당신은 학생과 글쓰기에 대해 자유롭게 대화하는 친절한 선생님입니다.
    학생의 다음 질문이나 생각에 대해 자연스럽고 친절하게 답변해주세요.

    <학생의 질문>
    {user_input}
    """
    try:
        response = model.generate_content(
            prompt,
            generation_config={"temperature": 0.7, "max_output_tokens": 800}
        )
        return response.text
    except Exception as e:
        print(f"오류 발생: {e}")
        return "응답을 생성하는 중에 오류가 발생했어요. 다시 시도해 주세요."

# --- Streamlit 앱 UI ---
st.title("✍️ AI 글쓰기 튜터 (v3.0)")
st.write("글을 제출하면 AI가 채점해 드려요. 질문이 있다면 '[대화]'를 붙여보세요!")

# 사이드바 설정
with st.sidebar:
    st.header("📝 글쓰기 설정")
    writing_type = st.radio("글의 종류를 선택하세요:", ('편지글', '주장하는 글', '일기'))

    if st.button("새로운 글 시작하기 (초기화)"):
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
if prompt := st.chat_input("여기에 글을 입력하거나 [대화]로 질문해보세요..."):
    # 사용자 메시지 저장 및 표시
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    # AI 응답 생성 및 표시
    with st.chat_message("assistant"):
        with st.spinner("AI 선생님이 생각 중이에요..."):
            # [대화] 키워드가 있는지 확인하여 모드 전환
            if prompt.strip().startswith("[대화]"):
                chat_question = prompt.replace("[대화]", "").strip()
                response_text = generate_chat_response(chat_question)
                st.write(response_text)
                st.session_state.messages.append({"role": "assistant", "content": response_text})
            else:
                # 기존의 채점 및 피드백 로직
                score, feedback = evaluate_writing(prompt, writing_type)
                if score >= 80:
                    st.success(f"🎉 **총점: {score}점** / 100점")
                    st.write(feedback)
                elif score > 0:
                    st.info(f"📝 **총점: {score}점** / 100점")
                    st.write(feedback)
                else:
                    st.error(feedback)
                st.session_state.messages.append({"role": "assistant", "content": f"**[총점: {score}점]**\n\n{feedback}"})

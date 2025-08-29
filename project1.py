import google.generativeai as genai
from dotenv import load_dotenv
import os
import streamlit as st

# 환경 설정
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    st.error("GOOGLE_API_KEY가 필요합니다! .env 파일에 키를 설정해주세요.")
    st.stop()

genai.configure(api_key=api_key)

# 모델 설정 (캐시 사용으로 리소스 효율화)
@st.cache_resource
def get_model():
    """Gemini 1.5 Flash 모델을 가져옵니다."""
    return genai.GenerativeModel('gemini-1.5-flash')

model = get_model()

def generate_initial_feedback(writing_type, student_text):
    """학생이 처음 제출한 글에 대한 피드백을 생성합니다."""
    try:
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
                "max_output_tokens": 1024,
            }
        )
        return response.text
    except Exception as e:
        st.error(f"오류 발생: {e}")
        return "피드백을 생성하는 중에 오류가 발생했어요. 다시 시도해 주세요."

def generate_follow_up_response(chat_history, user_question):
    """학생의 후속 질문에 답변하고 수정된 글을 분석합니다."""
    try:
        # 모델에게 전달할 대화 기록을 문자열로 변환
        history_str = "\n".join([f'{"학생" if msg["role"] == "user" else "선생님"}: {msg["content"]}' for msg in chat_history])

        prompt = f"""
        당신은 학생과 글쓰기에 대한 대화를 나누고 있는 친절한 글쓰기 선생님입니다.
        아래 대화 내용을 바탕으로 학생의 질문에 자연스럽게 답변해주세요.

        1. 학생이 앞에 '대화'라는 말을 붙이고 묻는다면 글쓰기와 관련된 질문이니 알맞은 답변을 해주세요.
        2. 수정된 부분을 **이렇게 바뀌었네요** 와 같이 **볼드체**를 사용하여 눈에 띄게 표시해주세요.
        3. 추가로 개선할 점이 있다면 한 가지만 더 부드럽게 제안해주세요.

        ---
        [이전 대화 내용]
        {history_str}
        ---

        [학생의 새로운 질문]
        {user_question}
        """
        response = model.generate_content(
            prompt,
            generation_config={
                "temperature": 0.5, # 조금 더 창의적인 답변을 위해 온도 조절
                "max_output_tokens": 1024,
            }
        )
        return response.text
    except Exception as e:
        st.error(f"오류 발생: {e}")
        return "답변을 생성하는 중에 오류가 발생했어요. 다시 시도해 주세요."


# --- Streamlit 앱 UI 설정 ---
st.title("✍️ AI 글쓰기 선생님")
st.write("글의 종류를 선택하고 글을 입력하면, AI 선생님이 피드백을 제공합니다.")

# 사이드바
with st.sidebar:
    st.header("📝 글 종류 선택")
    writing_type = st.radio("분석할 글의 종류를 선택하세요:", ('편지글', '주장하는 글', '일기'), key="writing_type_selection")

    if st.button("새로운 글 시작하기"):
        # 세션 상태의 모든 관련 변수 초기화
        st.session_state.messages = []
        st.session_state.feedback_provided = False
        st.rerun()

# 세션 상태 초기화
if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.feedback_provided = False # 첫 피드백이 제공되었는지 확인하는 상태

# 이전 대화 내용 표시
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# 사용자 입력 처리
if prompt := st.chat_input("여기에 글을 입력하거나 질문해보세요..."):
    # 사용자 메시지 저장 및 표시
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    # AI 응답 생성 및 표시
    with st.chat_message("assistant"):
        with st.spinner("AI 선생님이 생각 중이에요..."):
            # 아직 첫 피드백이 제공되지 않았다면, 초기 피드백 생성
            if not st.session_state.feedback_provided:
                feedback = generate_initial_feedback(writing_type, prompt)
                st.write(feedback)
                st.session_state.messages.append({"role": "assistant", "content": feedback})
                # 첫 피드백이 제공되었음을 상태에 기록
                st.session_state.feedback_provided = True
            # 첫 피드백이 이미 제공되었다면, 후속 질문으로 처리
            else:
                # 현재 질문을 제외한 이전 대화 기록을 전달
                follow_up_response = generate_follow_up_response(st.session_state.messages[:-1], prompt)
                st.write(follow_up_response)
                st.session_state.messages.append({"role": "assistant", "content": follow_up_response})
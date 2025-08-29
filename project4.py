import google.generativeai as genai
from dotenv import load_dotenv
import os
import streamlit as st
import json
import time
import sys

# --- 초기 설정 ---
# 환경 변수 및 API 키 설정
try:
    load_dotenv()
except Exception as e:
    # .env 파일이 없어도 계속 진행
    pass

# API 키 설정 - 여러 방식으로 시도
api_key = None

# 방법 1: 환경변수에서 가져오기
api_key = os.getenv("GOOGLE_API_KEY")

# 방법 2: Streamlit secrets에서 가져오기
if not api_key:
    try:
        if hasattr(st, 'secrets') and 'GOOGLE_API_KEY' in st.secrets:
            api_key = st.secrets["GOOGLE_API_KEY"]
    except Exception as e:
        pass

# API 키가 없으면 에러 처리
if not api_key:
    st.error("🔑 Google API Key가 필요합니다!")
    st.info("""
    **API Key 설정 방법:**
    
    **방법 1: .env 파일 사용 (권장)**
    1. 프로젝트 폴더에 `.env` 파일 생성
    2. 파일에 다음과 같이 작성: `GOOGLE_API_KEY=your_actual_api_key_here`
    
    **방법 2: Streamlit Secrets 사용**
    1. `.streamlit/secrets.toml` 파일 생성
    2. 파일에 다음과 같이 작성: `GOOGLE_API_KEY = "your_actual_api_key_here"`
    
    **API Key 발급 방법:**
    - Google AI Studio (https://makersuite.google.com/app/apikey)에서 발급
    """)
    st.stop()

# API 키 설정
try:
    genai.configure(api_key=api_key)
except Exception as e:
    st.error(f"❌ API 키 설정 중 오류가 발생했습니다: {e}")
    st.info("API 키가 올바른지 확인해주세요.")
    st.stop()

# 모델 로드 (캐시 사용)
@st.cache_resource
def get_model():
    """Gemini 1.5 Flash 모델을 가져옵니다."""
    try:
        return genai.GenerativeModel('gemini-1.5-flash-latest')
    except Exception as e:
        st.error(f"❌ 모델을 불러오는 중 오류가 발생했습니다: {e}")
        return None

model = get_model()
if not model:
    st.error("모델을 로드할 수 없습니다. 페이지를 새로고침해주세요.")
    st.stop()

# --- 핵심 기능 함수 ---

def classify_writing_type(user_input, writing_options):
    """학생이 쓴 글의 종류를 판단합니다."""
    prompt = f"""
다음은 학생이 쓴 글입니다. 이 글의 종류가 아래 <보기> 중 무엇에 가장 가깝다고 생각하는지 하나만 골라 정확히 그 명칭으로만 답해주세요.
다른 설명은 절대 추가하지 말고, <보기>에 있는 단어 중 하나로만 답해야 합니다.

<보기>
{', '.join(writing_options)}

<학생의 글>
{user_input}
"""
    try:
        response = model.generate_content(
            prompt,
            generation_config=genai.GenerationConfig(temperature=0.1)
        )
        return response.text.strip()
    except Exception:
        return None

def evaluate_writing(user_input, grade, subject, writing_type):
    """[평가] 모드: 루브릭을 기준으로 글을 채점하고 피드백을 반환합니다."""
    if not user_input or len(user_input.strip()) < 10:
        return 0, "글이 너무 짧아요. 10자 이상 작성 후 '평가 받기'를 다시 시도해 주세요."

    # 학년별, 글 종류별 루브릭 및 프롬프트 설정
    rubric = ""
    structure_term = "글의 구조 (시작-중간-끝)"
    if grade == '3-4학년군':
        rubric = """
<평가 기준>
1. 주제가 잘 드러났나요? (30점): 글에서 무엇을 말하려는지 분명한가요?
2. 생각이나 이야기가 잘 이어졌나요? (40점): 글의 시작, 중간, 끝이 자연스럽고 이야기가 끊기지 않고 잘 이어졌나요?
3. 자세히 쓰려고 노력했나요? (30점): 자신의 생각이나 상황을 자세히 쓰려고 했는지, 느낌이나 행동이 표현되었나요?
"""
    elif grade == '5-6학년군':
        if writing_type in ['주장하는 글', '설명하는 글']:
            structure_term = "글의 구조 (서론-본론-결론)"
        rubric = f"""
<평가 기준>
1. 주제의 명확성 (30점): 글의 중심 생각이나 이야기가 명확하게 드러나는가?
2. 내용의 풍부함 (40점): 구체적인 예시, 묘사, 느낌이 잘 표현되어 글이 생생한가?
3. {structure_term} (30점): 흐름이 자연스러운가?
"""
    else: # 1-2학년군
        rubric = """
<평가 기준>
1. 하고 싶은 말이 잘 나타났나요? (30점)
2. 이야기가 잘 이어지나요? (40점)
3. 재미있게 표현했나요? (30점)
"""

    prompt = f"""
당신은 '{grade}' 학생의 글쓰기 실력을 향상시키는 '글쓰기 데몬 헌터스'의 일원입니다. 🗡️
친절하고 쉬운 말투를 사용하되, 학생이 글쓰기 몬스터를 사냥하는 용사가 된 것처럼 동기를 부여해주세요.
학생이 제출한 '{writing_type}' 글을 아래의 <평가 기준>에 따라 날카롭게 분석하고, 학생의 학년과 선택한 '{subject}' 과목에 맞는 맞춤형 피드백을 제공해주세요.

{rubric}

<처리 지침>
1. <평가 기준>에 따라 글을 채점하여 총점을 계산합니다. 점수는 10점 단위가 아닌, 87점, 92점처럼 세분화하여 매겨주세요.
2. 총점이 85점 이상이면, "완벽한 공격이었어! 이 글은 더 이상 손댈 필요가 없는 강력한 무기가 되었군. ⚔️" 과 같이 최종 칭찬과 격려의 메시지를 담아주세요.
3. 총점이 85점 미만이면, 칭찬할 부분과 함께 개선할 점 한 가지를 구체적인 예시를 들어 친절하게 설명해주세요. 특히 '{subject}' 과목의 특성을 고려한 조언을 포함하면 더욱 좋습니다.
4. 답변은 '{grade}' 학생의 눈높이에 맞춰 아주 쉽고 이해하기 쉬운 단어를 사용해야 합니다. 특히 '3-4학년군'에게는 더 쉽게 설명해주세요.
5. 반드시 아래와 같은 JSON 형식으로만 응답해야 합니다. 다른 설명은 절대 추가하지 마세요.

{{
  "score": <계산된 총점>,
  "feedback": "<점수에 따른 맞춤형 피드백 내용>"
}}

<학생의 글>
{user_input}
"""

    max_retries = 3
    for attempt in range(max_retries):
        try:
            response = model.generate_content(
                prompt,
                generation_config=genai.GenerationConfig(
                    temperature=0.4,
                    max_output_tokens=800,
                )
            )
            
            response_text = response.text.strip()
            
            if response_text.startswith('```json'):
                response_text = response_text[7:-3].strip()
            elif response_text.startswith('```'):
                response_text = response_text[3:-3].strip()
            
            result = json.loads(response_text)
            
            if 'score' not in result or 'feedback' not in result:
                raise ValueError("필수 필드 누락")

            score = int(result['score'])
            feedback = str(result['feedback'])
            
            score = max(0, min(100, score)) # 점수 범위 보정
            
            return score, feedback
            
        except (json.JSONDecodeError, ValueError, Exception) as e:
            print(f"평가 오류 (시도 {attempt + 1}/{max_retries}): {e}")
            if attempt < max_retries - 1:
                time.sleep(1)
            else:
                return 30, "죄송해요, 용사님. 평가 중 알 수 없는 몬스터의 방해가 있었어요. 잠시 후 다시 시도해주세요."

def have_conversation(user_input, grade, subject, writing_type, chat_history):
    """[대화] 모드: 이전 대화 내용을 바탕으로 자유로운 대화를 진행합니다."""
    history_str = ""
    recent_messages = chat_history[-8:]
    
    for msg in recent_messages:
        role = "용사님" if msg["role"] == "user" else "데몬 헌터"
        content = msg["content"]
        
        if len(content) > 100:
            content = content[:97] + "..."
        
        if "score" in msg:
            history_str += f"{role}: (공격력: {msg['score']}) {content}\n"
        else:
            history_str += f"{role}: {content}\n"

    prompt = f"""
당신은 '{grade}' 학생을 훈련시키는 친절하고 열정적인 '글쓰기 데몬 헌터스'의 일원입니다. 🛡️
학생(용사님)과 글쓰기에 대한 자유로운 대화를 나눠주세요.
'{subject}' 과목과 '{writing_type}' 글쓰기에 대한 대화의 맥락을 유지해주세요.

용사님의 질문에 답하고, 글쓰기 실력을 향상시키는 데 도움이 되는 격려와 조언을 해주세요.
답변은 2-3문장의 짧고 친근한 대화체로, '{grade}' 학생이 이해하기 쉬운 언어로 말해주세요.

<최근 대화 내용>
{history_str}

용사님의 새로운 질문: {user_input}

데몬 헌터의 답변:
"""

    try:
        response = model.generate_content(
            prompt, 
            generation_config=genai.GenerationConfig(
                temperature=0.7, 
                max_output_tokens=500
            )
        )
        return response.text.strip()
    except Exception as e:
        print(f"대화 생성 오류: {e}")
        return "죄송해요, 용사님. 통신 중에 몬스터의 방해가 있었나 봐요. 다시 질문해 주세요! 😊"

def display_score_gauge(score):
    """점수를 에너지 게이지 형태로 시각화합니다."""
    if score >= 85:
        color = "#00B050"  # 초록
        icon = "⚔️"
        title = "완벽한 공격!"
    elif score >= 60:
        color = "#FFC000"  # 주황
        icon = "👍"
        title = "강력한 공격!"
    elif score >= 40:
        color = "#FFC000"  # 주황
        icon = "💪"
        title = "조금 더 힘을!"
    else:
        color = "#C00000"  # 빨강
        icon = "😥"
        title = "훈련이 필요해요!"

    st.markdown(f"""
    <div style="
        border: 2px solid {color};
        border-radius: 10px;
        padding: 15px;
        background-color: #f0f2f6;
    ">
        <div style="font-size: 1.2em; font-weight: bold; color: {color};">
            {icon} {title} 공격력: {score}점 / 100점
        </div>
        <div style="
            width: 100%;
            background-color: #e0e0e0;
            border-radius: 5px;
            margin-top: 10px;
        ">
            <div style="
                width: {score}%;
                height: 20px;
                background: linear-gradient(90deg, {color} 0%, #FFFFFF 200%);
                border-radius: 5px;
                text-align: right;
                color: white;
                line-height: 20px;
                font-weight: bold;
            ">
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

# --- Streamlit 앱 UI ---
st.set_page_config(
    page_title="글쓰기 데몬 헌터스", 
    page_icon="⚔️", 
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("⚔️ 글쓰기 데몬 헌터스 🛡️")
st.markdown("글쓰기 몬스터를 물리치고 최고의 데몬 헌터가 되어보세요! 🌟")

# 사이드바 설정
with st.sidebar:
    st.header("📝 훈련 설정")
    
    grade = st.selectbox(
        "학년을 선택하세요:",
        ('1-2학년군', '3-4학년군', '5-6학년군'), 
        index=1
    )
    
    subject = st.selectbox(
        "관련 과목을 선택하세요:", 
        ('국어', '사회', '과학'), 
        index=0
    )
    
    writing_type = st.radio(
        "글의 종류를 선택하세요:", 
        ('편지글', '주장하는 글', '일기', '독후감', '설명하는 글', '기행문'), 
        index=2
    )
    
    st.divider()
    
    st.info(f"**현재 훈련 설정**\n- 학년: {grade}\n- 과목: {subject}\n- 글 종류: {writing_type}")
    
    if st.button("🔄 훈련 초기화", use_container_width=True):
        st.session_state.messages = []
        st.session_state.mode = 'evaluate'
        st.success("✅ 훈련 기록이 초기화되었습니다!")
        time.sleep(0.5)
        st.rerun()

# 세션 상태 초기화
if "messages" not in st.session_state:
    st.session_state.messages = []
if 'mode' not in st.session_state:
    st.session_state.mode = 'evaluate'

# 모드 변경 콜백
def set_mode(mode_name):
    st.session_state.mode = mode_name

# 모드 선택 버튼
col1, col2 = st.columns(2)
with col1:
    st.button("📝 공격 (평가 받기)", on_click=set_mode, args=('evaluate',), use_container_width=True,
              type="primary" if st.session_state.mode == 'evaluate' else "secondary")
with col2:
    st.button("💬 훈련 (자유 대화)", on_click=set_mode, args=('chat',), use_container_width=True,
              type="primary" if st.session_state.mode == 'chat' else "secondary")

# 현재 모드 안내
if st.session_state.mode == 'evaluate':
    st.info("📝 **공격 모드**: 글을 입력하면 데몬 헌터가 공격력을 측정하고 비법을 전수합니다.")
else:
    st.info("💬 **훈련 모드**: 데몬 헌터와 자유롭게 글쓰기에 대해 대화하며 훈련할 수 있습니다.")

# 이전 대화 내용 표시
for message in st.session_state.messages:
    with st.chat_message(message["role"], avatar="⚔️" if message["role"] == "assistant" else "🧑‍🎓"):
        if message["role"] == "assistant" and "score" in message:
            display_score_gauge(message["score"])
        st.write(message["content"])

# 사용자 입력 처리
placeholder = "여기에 글을 입력하여 공격하거나, 데몬 헌터에게 질문하세요..."
if prompt := st.chat_input(placeholder, key="chat_input"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="🧑‍🎓"):
        st.write(prompt)

    with st.chat_message("assistant", avatar="⚔️"):
        if st.session_state.mode == 'evaluate':
            with st.spinner("🗡️ 용사님의 글을 날카롭게 분석하는 중..."):
                # 1. 글 종류 확인
                writing_options = ['편지글', '주장하는 글', '일기', '독후감', '설명하는 글', '기행문']
                classified_type = classify_writing_type(prompt, writing_options)

                if classified_type and classified_type != writing_type:
                    feedback = f"용사님, 이 글은 '{writing_type}'보다는 '{classified_type}'에 더 가까워 보여요! �️\n\n글의 종류를 '{classified_type}'(으)로 바꾸고 다시 공격해 보시겠어요? 아니면 현재 설정대로 공격을 진행할까요?"
                    st.warning(feedback)
                    st.session_state.messages.append({"role": "assistant", "content": feedback})
                else:
                    # 2. 글 평가 진행
                    score, feedback = evaluate_writing(prompt, grade, subject, writing_type)
                    display_score_gauge(score)
                    st.write(feedback)
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": feedback, 
                        "score": score
                    })
        else: # 대화 모드
            with st.spinner("💭 데몬 헌터가 답변을 준비하는 중..."):
                response_text = have_conversation(prompt, grade, subject, writing_type, st.session_state.messages)
                st.write(response_text)
                st.session_state.messages.append({
                    "role": "assistant", 
                    "content": response_text
                })

# 하단 안내
st.divider()
st.caption("⚔️ **글쓰기 데몬 헌터스**: 글쓰기 몬스터를 물리치고 세상을 구원하세요! | 훈련 설정은 왼쪽 사이드바에서 변경할 수 있습니다.")

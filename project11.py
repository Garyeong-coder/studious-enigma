import google.generativeai as genai
from dotenv import load_dotenv
import os
import streamlit as st
import json
import requests
from PIL import Image

# --- 초기 설정 ---
try:
    load_dotenv()
except Exception:
    pass

google_api_key = os.getenv("GOOGLE_API_KEY") or st.secrets.get("GOOGLE_API_KEY")
upstage_api_key = os.getenv("UPSTAGE_API_KEY") or st.secrets.get("UPSTAGE_API_KEY")

if not google_api_key or not upstage_api_key:
    st.error("🔑 Google API Key와 Upstage API Key를 설정해야 합니다!")
    st.info("GitHub Repository의 Settings > Secrets and variables > Codespaces에서 API 키를 설정해주세요.")
    st.stop()

try:
    genai.configure(api_key=google_api_key)
except Exception as e:
    st.error(f"❌ Google API 키 설정 중 오류가 발생했습니다: {e}")
    st.stop()

@st.cache_resource
def get_model():
    """Gemini 모델을 로드하고 캐시에 저장합니다."""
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

def perform_ocr(image_file):
    """Upstage OCR API를 사용하여 이미지에서 텍스트를 추출합니다."""
    try:
        url = "https://api.upstage.ai/v1/document-ai/ocr"  # URL 확인 필요
        headers = {
            "Authorization": f"Bearer {upstage_api_key}"
        }
        
        # 파일을 적절한 형식으로 준비
        image_file.seek(0)  # 파일 포인터를 처음으로 이동
        image_bytes = image_file.getvalue()
        
        # 파일명과 MIME 타입을 포함하여 전송
        files = {
            "document": (
                image_file.name if hasattr(image_file, 'name') else "image.jpg",
                image_bytes,
                image_file.type if hasattr(image_file, 'type') else "image/jpeg"
            )
        }
        
        # API 호출
        response = requests.post(url, headers=headers, files=files)
        
        # 응답 상태 확인
        if response.status_code == 400:
            error_detail = response.json() if response.headers.get('content-type') == 'application/json' else response.text
            st.error(f"API 요청 형식 오류: {error_detail}")
            return "오류: API 요청 형식이 잘못되었습니다."
        
        response.raise_for_status()
        
        # 응답 데이터 파싱
        result = response.json()
        
        # Upstage API 응답 형식에 맞게 텍스트 추출
        # API 문서에 따라 이 부분을 조정해야 할 수 있습니다
        if "text" in result:
            return result["text"]
        elif "content" in result:
            return result["content"]
        elif "pages" in result and len(result["pages"]) > 0:
            # 여러 페이지가 있는 경우 첫 번째 페이지의 텍스트
            return result["pages"][0].get("text", "")
        else:
            st.warning("텍스트를 찾을 수 없습니다. API 응답을 확인해주세요.")
            return ""
            
    except requests.exceptions.HTTPError as http_err:
        st.error(f"OCR API 호출 중 HTTP 오류가 발생했습니다: {http_err}")
        if hasattr(http_err.response, 'text'):
            st.error(f"상세 오류: {http_err.response.text}")
        return "오류: Upstage API 키가 유효한지 확인해주세요."
    except Exception as e:
        st.error(f"이미지 처리 중 오류가 발생했습니다: {e}")
        return ""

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

def get_rubric_and_criteria(grade, writing_type):
    """학년과 글 종류에 맞는 루브릭과 평가 기준 항목을 반환합니다."""
    criteria_labels = []
    rubric = ""
    structure_term = "글의 구조 (시작-중간-끝)"

    if grade == '3-4학년군':
        criteria_labels = ["주제 표현력", "내용 연결성", "내용의 구체성"]
        rubric = f"""
<평가 기준>
1. {criteria_labels[0]} (30점): 글에서 무엇을 말하려는지 분명한가요?
2. {criteria_labels[1]} (40점): 글의 시작, 중간, 끝이 자연스럽고 이야기가 끊기지 않고 잘 이어졌나요?
3. {criteria_labels[2]} (30점): 자신의 생각이나 상황을 자세히 쓰려고 했는지, 느낌이나 행동이 표현되었나요?
"""
    elif grade == '5-6학년군':
        if writing_type in ['주장하는 글', '설명하는 글']:
            structure_term = "글의 구조 (서론-본론-결론)"
        criteria_labels = ["주제의 명확성", "내용의 풍부함", structure_term]
        rubric = f"""
<평가 기준>
1. {criteria_labels[0]} (30점): 글의 중심 생각이나 이야기가 명확하게 드러나는가?
2. {criteria_labels[1]} (40점): 구체적인 예시, 묘사, 느낌이 잘 표현되어 글이 생생한가?
3. {criteria_labels[2]} (30점): 흐름이 자연스러운가?
"""
    return rubric, criteria_labels

def evaluate_writing(user_input, grade, subject, writing_type):
    """[평가] 모드: 루브릭을 기준으로 글을 채점하고 피드백을 반환합니다."""
    if not user_input or len(user_input.strip()) < 10:
        return {"total": 0, "criteria_1": 0, "criteria_2": 0, "criteria_3": 0}, "글이 너무 짧아요. 10자 이상 작성 후 다시 공격해 주세요."

    rubric, _ = get_rubric_and_criteria(grade, writing_type)

    prompt = f"""
당신은 '{grade}' 학생의 글쓰기 실력을 향상시키는 '글쓰기 데몬 헌터스'의 일원입니다. 🗡️
친절하고 쉬운 말투를 사용하되, 학생이 글쓰기 몬스터를 사냥하는 용사가 된 것처럼 동기를 부여해주세요.
학생이 제출한 '{writing_type}' 글을 아래의 <평가 기준>에 따라 날카롭게 분석하고, 학생의 학년과 선택한 '{subject}' 과목에 맞는 맞춤형 피드백을 제공해주세요.

{rubric}

<처리 지침>
1. <평가 기준> 3가지 항목에 대해 각각 점수를 매겨주세요. 점수는 배점에 맞춰 세분화하여 매겨주세요.
2. 각 항목의 점수를 합산하여 총점을 계산합니다.
3. 총점이 85점 이상이면, "완벽한 공격이었어! 이 글은 더 이상 손댈 필요가 없는 강력한 무기가 되었군. ⚔️" 과 같이 최종 칭찬과 격려의 메시지를 담아주세요.
4. 총점이 85점 미만이면, 칭찬할 부분과 함께 개선할 점 한 가지를 구체적인 예시를 들어 친절하게 설명해주세요.
5. 답변은 '{grade}' 학생의 눈높이에 맞춰 아주 쉽고 이해하기 쉬운 단어를 사용해야 합니다.
6. 반드시 아래와 같은 JSON 형식으로만 응답해야 합니다. 다른 설명은 절대 추가하지 마세요.

{{
  "scores": {{
    "criteria_1": <첫 번째 기준 항목의 점수>,
    "criteria_2": <두 번째 기준 항목의 점수>,
    "criteria_3": <세 번째 기준 항목의 점수>,
    "total": <계산된 총점>
  }},
  "feedback": "<점수에 따른 맞춤형 피드백 내용>"
}}

<학생의 글>
{user_input}
"""
    try:
        response = model.generate_content(
            prompt,
            generation_config=genai.GenerationConfig(temperature=0.4, response_mime_type="application/json")
        )
        result = json.loads(response.text)
        scores = result.get('scores', {"total": 0, "criteria_1": 0, "criteria_2": 0, "criteria_3": 0})
        feedback = str(result.get('feedback', "피드백 생성 실패"))
        
        scores['total'] = max(0, min(100, int(scores.get('total', 0))))
        scores['criteria_1'] = max(0, min(30, int(scores.get('criteria_1', 0))))
        scores['criteria_2'] = max(0, min(40, int(scores.get('criteria_2', 0))))
        scores['criteria_3'] = max(0, min(30, int(scores.get('criteria_3', 0))))
        return scores, feedback
    except Exception as e:
        print(f"평가 오류: {e}")
        return {"total": 20, "criteria_1": 5, "criteria_2": 10, "criteria_3": 5}, "죄송해요, 용사님. 평가 중 알 수 없는 몬스터의 방해가 있었어요. 잠시 후 다시 시도해주세요."

def have_conversation(user_input, grade, subject, writing_type, chat_history):
    """[대화] 모드: 이전 대화 내용을 바탕으로 자유로운 대화를 진행합니다."""
    history_str = ""
    for msg in chat_history[-8:]:
        role = "용사님" if msg["role"] == "user" else "데몬 헌터"
        content = msg["content"]
        if "scores" in msg:
            history_str += f"{role}: (공격력: {msg['scores']['total']}) {content}\n"
        else:
            history_str += f"{role}: {content}\n"

    prompt = f"""
당신은 '{grade}' 학생을 훈련시키는 친절하고 열정적인 '글쓰기 데몬 헌터스'의 일원입니다. 🛡️
학생(용사님)과 글쓰기에 대한 자유로운 대화를 나눠주세요. '{subject}' 과목과 '{writing_type}' 글쓰기에 대한 맥락을 유지해주세요.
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
            generation_config=genai.GenerationConfig(temperature=0.7, max_output_tokens=500)
        )
        return response.text.strip()
    except Exception as e:
        print(f"대화 생성 오류: {e}")
        return "죄송해요, 용사님. 통신 중에 몬스터의 방해가 있었나 봐요. 다시 질문해 주세요! 😊"

def display_detailed_score_gauges(scores, criteria_labels):
    """Streamlit 네이티브 컴포넌트를 사용해 점수를 시각화합니다."""
    total_score = scores.get('total', 0)
    
    # 총점에 따른 상태 결정
    if total_score >= 85:
        status_color = "normal"
        status_icon = "⚔️"
        status_title = "완벽한 공격!"
        status_message = f"🎉 **{status_title}** 공격력: **{total_score}점** / 100점"
    elif total_score >= 60:
        status_color = "normal" 
        status_icon = "👍"
        status_title = "강력한 공격!"
        status_message = f"💪 **{status_title}** 공격력: **{total_score}점** / 100점"
    elif total_score >= 40:
        status_color = "normal"
        status_icon = "💪"
        status_title = "조금 더 힘을!"
        status_message = f"🔥 **{status_title}** 공격력: **{total_score}점** / 100점"
    else:
        status_color = "normal"
        status_icon = "😤"
        status_title = "훈련이 필요해요!"
        status_message = f"📚 **{status_title}** 공격력: **{total_score}점** / 100점"
    
    # 상태 메시지 표시
    st.info(status_message)
    
    # 세부 점수를 3개 컬럼으로 표시
    col1, col2, col3 = st.columns(3)
    
    criteria_scores = [
        (criteria_labels[0], scores.get('criteria_1', 0), 30),
        (criteria_labels[1], scores.get('criteria_2', 0), 40), 
        (criteria_labels[2], scores.get('criteria_3', 0), 30)
    ]
    
    columns = [col1, col2, col3]
    
    for i, (label, score, max_score) in enumerate(criteria_scores):
        with columns[i]:
            # 점수 표시
            st.metric(
                label=label,
                value=f"{score}점",
                delta=f"/ {max_score}점"
            )
            
            # 진행률 표시
            progress_value = score / max_score if max_score > 0 else 0
            st.progress(progress_value)
            
            # 퍼센트 표시
            percentage = int(progress_value * 100)
            st.caption(f"{percentage}% 달성")
    
    st.divider()
    
    # 총점 진행률
    st.subheader(f"{status_icon} 총 공격력")
    total_progress = total_score / 100
    st.progress(total_progress)
    
    # 총점을 큰 숫자로 표시
    col_score, col_message = st.columns([1, 2])
    with col_score:
        st.metric(
            label="최종 점수",
            value=f"{total_score}점",
            delta="/ 100점"
        )
    with col_message:
        if total_score >= 85:
            st.success("🏆 완벽한 공격! 데몬 헌터 레벨업!")
        elif total_score >= 60:
            st.success("⭐ 훌륭한 공격! 조금만 더 노력하면 완벽해요!")
        elif total_score >= 40:
            st.warning("💪 괜찮은 공격! 더 강해질 수 있어요!")
        else:
            st.error("📚 더 많은 훈련이 필요해요! 포기하지 말고 계속 도전!")

def process_uploaded_image():
    """st.file_uploader의 on_change 콜백 함수입니다."""
    if st.session_state.image_uploader:
        uploaded_file = st.session_state.image_uploader
        with st.spinner("이미지를 분석하여 공격할 글을 준비하고 있어요..."):
            ocr_text = perform_ocr(uploaded_file)
            st.session_state.ocr_text_to_show = ocr_text

# --- Streamlit 앱 UI ---
st.set_page_config(page_title="글쓰기 데몬 헌터스", page_icon="⚔️", layout="wide", initial_sidebar_state="expanded")

st.title("⚔️ 글쓰기 데몬 헌터스 🛡️")
st.markdown("글쓰기 몬스터를 물리치고 최고의 데몬 헌터가 되어보세요! 🌟")

# 세션 상태 초기화
if "messages" not in st.session_state:
    st.session_state.messages = []
if 'mode' not in st.session_state:
    st.session_state.mode = 'evaluate'

# 사이드바 설정
with st.sidebar:
    st.header("📝 훈련 설정")
    grade = st.selectbox("학년을 선택하세요:", ('3-4학년군', '5-6학년군'), index=0)
    subject = st.selectbox("관련 과목을 선택하세요:", ('국어', '사회', '과학'), index=0)
    writing_options = ('편지글', '주장하는 글', '일기', '독후감', '설명하는 글', '기행문')
    writing_type = st.radio("글의 종류를 선택하세요:", writing_options, index=2)
    st.divider()
    st.info(f"**현재 훈련 설정**\n- 학년: {grade}\n- 과목: {subject}\n- 글 종류: {writing_type}")
    if st.button("🔄 훈련 초기화", use_container_width=True):
        st.session_state.clear()
        st.session_state.mode = 'evaluate'
        st.rerun()

# --- 메인 화면 UI ---

with st.expander("📷 이미지로 글 불러오기 (손글씨도 가능!)"):
    st.file_uploader(
        "이미지 파일을 선택하면 바로 글자로 변환됩니다.",
        type=['png', 'jpg', 'jpeg'],
        label_visibility="collapsed",
        key="image_uploader",
        on_change=process_uploaded_image
    )

if "ocr_text_to_show" in st.session_state and st.session_state.ocr_text_to_show:
    st.info("✅ 아래 텍스트를 복사해서 채팅창에 붙여넣고 공격하세요!")
    st.code(st.session_state.ocr_text_to_show, language=None)
    del st.session_state.ocr_text_to_show

st.markdown("#### **📜 대화 기록**")
for message in st.session_state.messages:
    with st.chat_message(message["role"], avatar="⚔️" if message["role"] == "assistant" else "🧑‍🎓"):
        if "scores" in message:
            _, criteria_labels = get_rubric_and_criteria(grade, writing_type)
            display_detailed_score_gauges(message["scores"], criteria_labels)
        st.write(message["content"])

col1, col2 = st.columns(2)
with col1:
    attack_button_type = "primary" if st.session_state.mode == 'evaluate' else "secondary"
    if st.button("📝 공격 (평가 받기)", use_container_width=True, type=attack_button_type):
        st.session_state.mode = 'evaluate'
        st.rerun()
with col2:
    chat_button_type = "primary" if st.session_state.mode == 'chat' else "secondary"
    if st.button("💬 훈련 (자유 대화)", use_container_width=True, type=chat_button_type):
        st.session_state.mode = 'chat'
        st.rerun()

prompt_text = "현재 '훈련' 모드입니다. 데몬 헌터에게 질문해보세요! 💬"
if st.session_state.mode == 'evaluate':
    prompt_text = "현재 '공격' 모드입니다. 평가받을 글을 입력하고 Enter를 누르세요! 📝"

if user_input := st.chat_input(prompt_text, key="chat_input_box"):
    st.session_state.messages.append({"role": "user", "content": user_input})

    if st.session_state.mode == 'evaluate':
        with st.spinner("🗡️ 용사님의 글을 날카롭게 분석하는 중..."):
            classified_type = classify_writing_type(user_input, writing_options)
            if classified_type and classified_type != writing_type:
                feedback = f"용사님, 이 글은 '{writing_type}'보다는 '{classified_type}'에 더 가까워 보여요! 🗺️\n\n사이드바에서 글의 종류를 '{classified_type}'(으)로 바꾸고 다시 공격해 보시겠어요?"
                st.session_state.messages.append({"role": "assistant", "content": feedback})
            else:
                scores, feedback = evaluate_writing(user_input, grade, subject, writing_type)
                st.session_state.messages.append({"role": "assistant", "content": feedback, "scores": scores})
    else:
        with st.spinner("💭 데몬 헌터가 답변을 준비하는 중..."):
            response_text = have_conversation(user_input, grade, subject, writing_type, st.session_state.messages)
            st.session_state.messages.append({"role": "assistant", "content": response_text})
    st.rerun()
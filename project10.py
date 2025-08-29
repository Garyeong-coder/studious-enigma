import google.generativeai as genai
from dotenv import load_dotenv
import os
import streamlit as st
import json
import requests  # Upstage OCR을 위해 requests 라이브러리 사용
from PIL import Image
import time

# --- 초기 설정 ---
try:
    load_dotenv()
except Exception:
    pass

google_api_key = os.getenv("GOOGLE_API_KEY") or st.secrets.get("GOOGLE_API_KEY")
upstage_api_key = os.getenv("UPSTAGE_API_KEY") or st.secrets.get("UPSTAGE_API_KEY")

if not google_api_key or not upstage_api_key:
    st.error("🔑 Google API Key와 Upstage API Key가 모두 필요합니다!")
    st.stop()

try:
    genai.configure(api_key=google_api_key)
except Exception as e:
    st.error(f"❌ Google API 키 설정 중 오류가 발생했습니다: {e}")
    st.stop()

@st.cache_resource
def get_model():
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
        url = "https://api.upstage.ai/v1/document-digitization"
        headers = {"Authorization": f"Bearer {upstage_api_key}"}
        image_bytes = image_file.getvalue()
        files = {"document": image_bytes}
        data = {"model": "ocr"}
        response = requests.post(url, headers=headers, files=files, data=data)
        response.raise_for_status()
        return response.json().get("text", "")
    except requests.exceptions.HTTPError as http_err:
        st.error(f"OCR API 호출 중 HTTP 오류가 발생했습니다: {http_err}")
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

def evaluate_writing(user_input, grade, subject, writing_type):
    """[평가] 모드: 루브릭을 기준으로 글을 채점하고 피드백을 반환합니다."""
    if not user_input or len(user_input.strip()) < 10:
        return {"total": 0, "scores": {}, "feedback": "글이 너무 짧아요. 10자 이상 작성 후 다시 공격해 주세요."}

    rubric = ""
    criteria = {}
    structure_term = "글의 구조 (시작-중간-끝)"
    
    if grade == '3-4학년군':
        criteria = {
            "주제가 잘 드러났나요": 30,
            "생각이나 이야기가 잘 이어졌나요": 40, 
            "자세히 쓰려고 노력했나요": 30
        }
        rubric = """
<평가 기준>
1. 주제가 잘 드러났나요? (30점): 글에서 무엇을 말하려는지 분명한가요?
2. 생각이나 이야기가 잘 이어졌나요? (40점): 글의 시작, 중간, 끝이 자연스럽고 이야기가 끊기지 않고 잘 이어졌나요?
3. 자세히 쓰려고 노력했나요? (30점): 자신의 생각이나 상황을 자세히 쓰려고 했는지, 느낌이나 행동이 표현되었나요?
"""
    elif grade == '5-6학년군':
        if writing_type in ['주장하는 글', '설명하는 글']:
            structure_term = "글의 구조 (서론-본론-결론)"
        criteria = {
            "주제의 명확성": 30,
            "내용의 풍부함": 40,
            structure_term: 30
        }
        rubric = f"""
<평가 기준>
1. 주제의 명확성 (30점): 글의 중심 생각이나 이야기가 명확하게 드러나는가?
2. 내용의 풍부함 (40점): 구체적인 예시, 묘사, 느낌이 잘 표현되어 글이 생생한가?
3. {structure_term} (30점): 흐름이 자연스러운가?
"""
    else: # 1-2학년군
        criteria = {
            "하고 싶은 말이 잘 나타났나요": 30,
            "이야기가 잘 이어지나요": 40,
            "재미있게 표현했나요": 30
        }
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
1. <평가 기준>에 따라 각 항목별로 세부 점수를 매기고 총점을 계산합니다. 점수는 정수로 매기되, 각 기준의 만점 범위 내에서 세분화하여 매겨주세요.
2. 총점이 85점 이상이면, "완벽한 공격이었어! 이 글은 더 이상 손댈 필요가 없는 강력한 무기가 되었군. ⚔️" 과 같이 최종 칭찬과 격려의 메시지를 담아주세요.
3. 총점이 85점 미만이면, 칭찬할 부분과 함께 개선할 점 한 가지를 구체적인 예시를 들어 친절하게 설명해주세요. 특히 '{subject}' 과목의 특성을 고려한 조언을 포함하면 더욱 좋습니다.
4. 답변은 '{grade}' 학생의 눈높이에 맞춰 아주 쉽고 이해하기 쉬운 단어를 사용해야 합니다. 특히 '3-4학년군'에게는 더 쉽게 설명해주세요.
5. 반드시 아래와 같은 JSON 형식으로만 응답해야 합니다. 다른 설명은 절대 추가하지 마세요.

{{
  "score1": <첫 번째 기준 점수>,
  "score2": <두 번째 기준 점수>,
  "score3": <세 번째 기준 점수>,
  "total": <계산된 총점>,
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
        
        score1 = max(0, min(list(criteria.values())[0], int(result.get('score1', 0))))
        score2 = max(0, min(list(criteria.values())[1], int(result.get('score2', 0))))  
        score3 = max(0, min(list(criteria.values())[2], int(result.get('score3', 0))))
        total = score1 + score2 + score3
        feedback = str(result.get('feedback', "피드백 생성 실패"))
        
        scores = {
            list(criteria.keys())[0]: score1,
            list(criteria.keys())[1]: score2, 
            list(criteria.keys())[2]: score3
        }
        
        return {"total": total, "scores": scores, "feedback": feedback}
        
    except Exception as e:
        print(f"평가 오류: {e}")
        return {"total": 30, "scores": {}, "feedback": "죄송해요, 용사님. 평가 중 알 수 없는 몬스터의 방해가 있었어요. 잠시 후 다시 시도해주세요."}

def have_conversation(user_input, grade, subject, writing_type, chat_history):
    """[대화] 모드: 이전 대화 내용을 바탕으로 자유로운 대화를 진행합니다."""
    recent_messages = chat_history[-6:] if len(chat_history) > 6 else chat_history
    history_str = ""
    
    for msg in recent_messages:
        role = "용사님" if msg["role"] == "user" else "데몬 헌터"
        content = msg["content"]
        if len(content) > 80: 
            content = content[:77] + "..."
        if "result" in msg:
            history_str += f"{role}: (공격력: {msg['result']['total']}) {content}\n"
        else:
            history_str += f"{role}: {content}\n"

    prompt = f"""당신은 '{grade}' 학생을 훈련하는 '글쓰기 데몬 헌터'입니다. 🛡️
'{subject}' 과목의 '{writing_type}' 글쓰기를 도와주세요.

<최근 대화>
{history_str}

질문: {user_input}

2-3문장으로 친근하게 답변하세요:"""

    max_retries = 2
    for attempt in range(max_retries + 1):
        try:
            response = model.generate_content(
                prompt,
                generation_config=genai.GenerationConfig(
                    temperature=0.7, 
                    max_output_tokens=300, 
                    candidate_count=1
                )
            )
            
            if response and response.text:
                return response.text.strip()
            else:
                raise Exception("빈 응답 받음")
                
        except genai.types.BlockedPromptException:
            return "죄송해요, 용사님. 이 질문은 답변하기 어려워요. 다른 질문을 해주세요! 😊"
        except genai.types.StopCandidateException:
            return "답변을 완성하지 못했어요. 조금 더 간단한 질문으로 다시 시도해주세요! 💪"
        except Exception as e:
            print(f"대화 생성 오류 (시도 {attempt + 1}/{max_retries + 1}): {e}")
            
            if attempt < max_retries:
                time.sleep(1)
                continue
            else:
                if "quota" in str(e).lower():
                    return "잠시 휴식이 필요해요, 용사님. 조금 후에 다시 시도해주세요! ⏰"
                elif "network" in str(e).lower() or "connection" in str(e).lower():
                    return "네트워크 문제가 있는 것 같아요. 잠시 후 다시 질문해주세요! 🌐"
                else:
                    return "죄송해요, 용사님. 통신 중에 몬스터의 방해가 있었나 봐요. 다시 질문해 주세요! 😊"

def display_score_gauge(result):
    """점수를 에너지 게이지 형태로 시각화합니다."""
    total_score = result["total"]
    scores = result.get("scores", {})
    
    if total_score >= 85:
        color, icon, title = "#00B050", "⚔️", "완벽한 공격!"
    elif total_score >= 60:
        color, icon, title = "#FFC000", "👍", "강력한 공격!"
    elif total_score >= 40:
        color, icon, title = "#FFC000", "💪", "조금 더 힘을!"
    else:
        color, icon, title = "#C00000", "😥", "훈련이 필요해요!"

    detail_scores = ""
    if scores:
        score_items = []
        for criterion, score in scores.items():
            score_items.append(f"{criterion}: {score}점")
        detail_scores = f"<div style='font-size: 0.9em; color: #555; margin-top: 8px;'>📊 {' | '.join(score_items)}</div>"

    st.markdown(f"""
    <div style="border: 2px solid {color}; border-radius: 10px; padding: 15px; background-color: #f0f2f6;">
        <div style="font-size: 1.2em; font-weight: bold; color: {color};">{icon} {title} 총 공격력: {total_score}점 / 100점</div>
        {detail_scores}
        <div style="width: 100%; background-color: #e0e0e0; border-radius: 5px; margin-top: 10px;">
            <div style="width: {total_score}%; height: 20px; background: linear-gradient(90deg, {color} 0%, #FFFFFF 200%); border-radius: 5px;"></div>
        </div>
    </div>
    """, unsafe_allow_html=True)

# --- Streamlit 앱 UI ---
st.set_page_config(page_title="글쓰기 데몬 헌터스", page_icon="⚔️", layout="wide", initial_sidebar_state="expanded")

st.title("⚔️ 글쓰기 데몬 헌터스 🛡️")
st.markdown("글쓰기 몬스터를 물리치고 최고의 데몬 헌터가 되어보세요! 🌟")

# 세션 상태 초기화
if "messages" not in st.session_state:
    st.session_state.messages = []
if 'mode' not in st.session_state:
    st.session_state.mode = 'evaluate'
if 'ocr_text' not in st.session_state:
    st.session_state.ocr_text = ""
if 'processed_files' not in st.session_state:
    st.session_state.processed_files = set()

# 사이드바 설정
with st.sidebar:
    st.header("📝 훈련 설정")
    grade = st.selectbox("학년을 선택하세요:", ('1-2학년군', '3-4학년군', '5-6학년군'), index=1)
    subject = st.selectbox("관련 과목을 선택하세요:", ('국어', '사회', '과학'), index=0)
    writing_options = ('편지글', '주장하는 글', '일기', '독후감', '설명하는 글', '기행문')
    writing_type = st.radio("글의 종류를 선택하세요:", writing_options, index=2)
    st.divider()
    st.info(f"**현재 훈련 설정**\n- 학년: {grade}\n- 과목: {subject}\n- 글 종류: {writing_type}")
    if st.button("🔄 훈련 초기화", use_container_width=True):
        # ✅ 수정된 부분: clear() 대신 직접 초기화하여 오류 방지
        st.session_state.messages = []
        st.session_state.ocr_text = ""
        st.session_state.processed_files = set()
        st.session_state.mode = 'evaluate'
        st.rerun()

# --- 메인 화면 UI ---

with st.expander("📷 이미지로 글 불러오기 (손글씨도 가능!)"):
    uploaded_file = st.file_uploader("이미지 파일을 선택해주세요.", type=['png', 'jpg', 'jpeg'], label_visibility="collapsed")
    if uploaded_file and uploaded_file.name not in st.session_state.processed_files:
        with st.spinner("이미지를 분석하여 공격할 글을 준비하고 있어요..."):
            ocr_result = perform_ocr(uploaded_file)
            if ocr_result:
                st.session_state.ocr_text = ocr_result
                st.session_state.processed_files.add(uploaded_file.name)
                st.rerun() # 결과를 표시하기 위해 다시 실행

# ✅ 수정된 부분: elif -> if 로 변경하여 SyntaxError 해결
if st.session_state.get('ocr_text', ''):
    st.info("✅ 텍스트 인식 완료! 아래 텍스트를 복사해서 채팅창에 붙여넣고 공격하세요!")
    st.code(st.session_state.ocr_text, language=None)
    st.session_state.ocr_text = "" # 보여준 후에는 초기화

st.markdown("---")

st.markdown("#### **📜 대화 기록**")
for message in st.session_state.messages:
    with st.chat_message(message["role"], avatar="⚔️" if message["role"] == "assistant" else "🧑‍🎓"):
        if "result" in message:
            display_score_gauge(message["result"])
        st.write(message["content"])

st.markdown("---")

b_col1, b_col2 = st.columns(2)
with b_col1:
    attack_button_type = "primary" if st.session_state.mode == 'evaluate' else "secondary"
    if st.button("📝 공격 (평가 받기)", use_container_width=True, type=attack_button_type):
        st.session_state.mode = 'evaluate'
        st.rerun()
with b_col2:
    chat_button_type = "primary" if st.session_state.mode == 'chat' else "secondary"
    if st.button("💬 훈련 (자유 대화)", use_container_width=True, type=chat_button_type):
        st.session_state.mode = 'chat'
        st.rerun()

prompt_text = "현재 '훈련' 모드입니다. 데몬 헌터에게 질문해보세요! 💬"
if st.session_state.mode == 'evaluate':
    prompt_text = "현재 '공격' 모드입니다. 평가받을 글을 입력하고 Enter를 누르세요! 📝"

if user_input := st.chat_input(prompt_text, key="chat_input_box"):
    st.session_state.messages.append({"role": "user", "content": user_input})

    with st.chat_message("user", avatar="🧑‍🎓"):
        st.write(user_input)

    with st.chat_message("assistant", avatar="⚔️"):
        if st.session_state.mode == 'evaluate':
            with st.spinner("🗡️ 용사님의 글을 날카롭게 분석하는 중..."):
                classified_type = classify_writing_type(user_input, writing_options)
                if classified_type and classified_type != writing_type:
                    feedback = f"용사님, 이 글은 '{writing_type}'보다는 '{classified_type}'에 더 가까워 보여요! 🗺️\n\n사이드바에서 글의 종류를 '{classified_type}'(으)로 바꾸고 다시 공격해 보시겠어요?"
                    st.warning(feedback)
                    st.session_state.messages.append({"role": "assistant", "content": feedback})
                else:
                    result = evaluate_writing(user_input, grade, subject, writing_type)
                    display_score_gauge(result)
                    st.write(result["feedback"])
                    st.session_state.messages.append({"role": "assistant", "content": result["feedback"], "result": result})
        else:
            with st.spinner("💭 데몬 헌터가 답변을 준비하는 중..."):
                response_text = have_conversation(user_input, grade, subject, writing_type, st.session_state.messages)
                st.write(response_text)
                st.session_state.messages.append({"role": "assistant", "content": response_text})

    st.rerun()
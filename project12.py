import google.generativeai as genai
from dotenv import load_dotenv
import os
import streamlit as st
import json
import requests
from PIL import Image
import time
import logging

# --- 로깅 설정 ---
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- 초기 설정 ---
try:
    load_dotenv()
except Exception as e:
    logger.warning(f"dotenv 로드 실패: {e}")

# API 키 검증 함수
def validate_api_keys():
    """API 키의 유효성을 검증합니다."""
    google_api_key = os.getenv("GOOGLE_API_KEY") or st.secrets.get("GOOGLE_API_KEY")
    upstage_api_key = os.getenv("UPSTAGE_API_KEY") or st.secrets.get("UPSTAGE_API_KEY")

    missing_keys = []
    if not google_api_key:
        missing_keys.append("GOOGLE_API_KEY")
    if not upstage_api_key:
        missing_keys.append("UPSTAGE_API_KEY")

    if missing_keys:
        st.error(f"🔑 다음 API 키를 설정해야 합니다: {', '.join(missing_keys)}")
        st.info("GitHub Repository의 Settings > Secrets and variables > Codespaces에서 API 키를 설정해주세요.")
        st.stop()

    return google_api_key, upstage_api_key

google_api_key, upstage_api_key = validate_api_keys()

# Google AI 초기화
try:
    genai.configure(api_key=google_api_key)
    logger.info("Google AI 설정 완료")
except Exception as e:
    st.error(f"❌ Google API 키 설정 중 오류가 발생했습니다: {e}")
    logger.error(f"Google AI 설정 실패: {e}")
    st.stop()

@st.cache_resource
def get_model():
    """Gemini 모델을 로드하고 캐시에 저장합니다."""
    try:
        model = genai.GenerativeModel('gemini-1.5-flash-latest')
        logger.info("Gemini 모델 로드 완료")
        return model
    except Exception as e:
        logger.error(f"모델 로드 실패: {e}")
        st.error(f"❌ 모델을 불러오는 중 오류가 발생했습니다: {e}")
        return None

model = get_model()
if not model:
    st.error("모델을 로드할 수 없습니다. 페이지를 새로고침해주세요.")
    st.stop()

# --- 핵심 기능 함수 ---

def preprocess_image_for_ocr(image_file):
    """OCR 인식률 향상을 위한 이미지 전처리"""
    try:
        image = Image.open(image_file)
        if image.mode in ('RGBA', 'LA', 'P'):
            background = Image.new('RGB', image.size, (255, 255, 255))
            if image.mode == 'P':
                image = image.convert('RGBA')
            background.paste(image, mask=image.split()[-1] if image.mode in ('RGBA', 'LA') else None)
            image = background
        elif image.mode != 'RGB':
            image = image.convert('RGB')
        width, height = image.size
        min_dimension = 800
        if width < min_dimension or height < min_dimension:
            scale_factor = max(min_dimension / width, min_dimension / height)
            new_width = int(width * scale_factor)
            new_height = int(height * scale_factor)
            image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
        max_dimension = 2048
        if width > max_dimension or height > max_dimension:
            scale_factor = min(max_dimension / width, max_dimension / height)
            new_width = int(width * scale_factor)
            new_height = int(height * scale_factor)
            image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
        import io
        img_byte_arr = io.BytesIO()
        image.save(img_byte_arr, format='JPEG', quality=95, optimize=True)
        img_byte_arr.seek(0)
        return img_byte_arr, image.size
    except Exception as e:
        logger.error(f"이미지 전처리 실패: {e}")
        image_file.seek(0)
        return image_file, None

def perform_ocr_upstage(image_data, max_retries=3):
    """Upstage OCR API를 사용한 텍스트 추출"""
    
    for attempt in range(max_retries):
        try:
            url = "https://api.upstage.ai/v1/document-ai/ocr"
            headers = {"Authorization": f"Bearer {upstage_api_key}"}
            files = {"document": ("image.jpg", image_data.getvalue(), "image/jpeg")}
            response = requests.post(url, headers=headers, files=files, timeout=30)
            logger.info(f"Upstage API 응답 상태: {response.status_code}")
            
            if response.status_code == 200:
                try:
                    result = response.json()
                    text = ""
                    if isinstance(result, dict):
                        if "text" in result:
                            text = result["text"]
                        elif "content" in result:
                            text = result["content"]
                        elif "data" in result:
                            data = result["data"]
                            if isinstance(data, dict) and "text" in data:
                                text = data["text"]
                            elif isinstance(data, str):
                                text = data
                        elif "pages" in result and result["pages"]:
                            pages = result["pages"]
                            if isinstance(pages, list) and len(pages) > 0:
                                page = pages[0]
                                if isinstance(page, dict) and "text" in page:
                                    text = page["text"]
                        elif "elements" in result:
                            elements = result["elements"]
                            if isinstance(elements, list):
                                text_parts = [element.get("text", "") for element in elements if isinstance(element, dict)]
                                text = " ".join(text_parts)
                    
                    if text and len(text.strip()) > 0:
                        logger.info(f"Upstage OCR 성공: {len(text)}자 추출")
                        return text.strip()
                    else:
                        logger.warning("Upstage OCR: 텍스트를 찾을 수 없음")
                
                except json.JSONDecodeError as e:
                    logger.error(f"Upstage API JSON 파싱 오류: {e}")
                    logger.error(f"응답 내용: {response.text[:500]}")
            
            elif response.status_code == 401:
                return "오류: Upstage API 키가 유효하지 않습니다."
            elif response.status_code == 429:
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
                    continue
                return "오류: Upstage API 요청 한도 초과"
            else:
                logger.error(f"Upstage API 오류: {response.status_code}, {response.text[:200]}")
        
        except Exception as e:
            logger.error(f"Upstage OCR 시도 {attempt + 1} 실패: {e}")
            if attempt < max_retries - 1:
                time.sleep(1)
                continue
    
    return None

def perform_ocr_gemini(image_data):
    """Google Gemini Vision을 사용한 텍스트 추출 (백업 방법)"""
    try:
        image_data.seek(0)
        image = Image.open(image_data)
        prompt = """
이 이미지에 있는 모든 텍스트를 정확히 추출해주세요. 
한글, 영어, 숫자, 기호를 모두 포함해서 원본과 동일하게 추출해주세요.
줄바꿈과 문단 구조도 최대한 유지해주세요.
만약 텍스트가 없다면 "텍스트 없음"이라고 답해주세요.
"""
        response = model.generate_content([prompt, image])
        if response and response.text:
            extracted_text = response.text.strip()
            if extracted_text and extracted_text != "텍스트 없음" and len(extracted_text) > 3:
                logger.info(f"Gemini OCR 성공: {len(extracted_text)}자 추출")
                return extracted_text
        logger.warning("Gemini OCR: 텍스트 추출 실패")
        return None
    except Exception as e:
        logger.error(f"Gemini OCR 오류: {e}")
        return None

def perform_ocr(image_file, max_retries=3):
    """다중 OCR 엔진을 사용한 강화된 텍스트 추출"""
    
    if not image_file:
        return "오류: 이미지 파일이 없습니다."
    
    try:
        logger.info("이미지 전처리 시작")
        processed_image, _ = preprocess_image_for_ocr(image_file)
        logger.info("Upstage OCR 시도")
        upstage_result = perform_ocr_upstage(processed_image)
        if upstage_result and not upstage_result.startswith("오류:"):
            logger.info("Upstage OCR로 성공적으로 텍스트 추출")
            return upstage_result
        
        logger.info("Upstage OCR 실패, Gemini Vision 시도")
        processed_image.seek(0)
        gemini_result = perform_ocr_gemini(processed_image)
        if gemini_result:
            logger.info("Gemini Vision으로 성공적으로 텍스트 추출")
            return gemini_result
        
        if upstage_result and upstage_result.startswith("오류:"):
            return upstage_result
        else:
            return "이미지에서 텍스트를 인식할 수 없습니다. 다음을 확인해주세요:\n• 글자가 선명하게 보이는지\n• 조명이 충분한지\n• 글자 크기가 적절한지\n• 손글씨의 경우 읽기 쉽게 쓰여있는지"
        
    except Exception as e:
        logger.error(f"OCR 전체 프로세스 오류: {e}")
        return f"이미지 처리 중 오류가 발생했습니다: {str(e)[:100]}"

def classify_writing_type(user_input, writing_options, max_retries=3):
    """학생이 쓴 글의 종류를 판단합니다."""
    if not user_input or len(user_input.strip()) < 5:
        return None
    
    for attempt in range(max_retries):
        try:
            prompt = f"""
다음은 학생이 쓴 글입니다. 이 글의 종류가 아래 <보기> 중 무엇에 가장 가깝다고 생각하는지 하나만 골라 정확히 그 명칭으로만 답해주세요.
다른 설명은 절대 추가하지 말고, <보기>에 있는 단어 중 하나로만 답해야 합니다.

<보기>
{', '.join(writing_options)}

<학생의 글>
{user_input[:500]}
"""
            response = model.generate_content(
                prompt,
                generation_config=genai.GenerationConfig(
                    temperature=0.1,
                    max_output_tokens=50
                )
            )
            if not response or not response.text:
                logger.warning(f"글 종류 분류 응답 없음 (시도 {attempt + 1})")
                continue
                
            classified_type = response.text.strip()
            if classified_type in writing_options:
                logger.info(f"글 종류 분류 성공: {classified_type}")
                return classified_type
            else:
                for option in writing_options:
                    if option in classified_type:
                        logger.info(f"부분 매칭으로 분류 성공: {option}")
                        return option
                continue
                
        except Exception as e:
            logger.error(f"글 종류 분류 중 오류 (시도 {attempt + 1}): {e}")
            if attempt < max_retries - 1:
                time.sleep(1)
                continue
    logger.error("글 종류 분류 최종 실패")
    return None

def get_rubric_and_criteria(grade, writing_type):
    """학년과 글 종류에 맞는 루브릭과 평가 기준 항목을 반환합니다."""
    try:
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
        else:
            criteria_labels = ["주제 표현력", "내용 연결성", "내용의 구체성"]
            rubric = f"""
<평가 기준>
1. {criteria_labels[0]} (30점): 글에서 무엇을 말하려는지 분명한가요?
2. {criteria_labels[1]} (40점): 글의 시작, 중간, 끝이 자연스럽고 이야기가 끊기지 않고 잘 이어졌나요?
3. {criteria_labels[2]} (30점): 자신의 생각이나 상황을 자세히 쓰려고 했는지, 느낌이나 행동이 표현되었나요?
"""
            
        return rubric, criteria_labels
        
    except Exception as e:
        logger.error(f"루브릭 생성 오류: {e}")
        default_criteria = ["주제 표현력", "내용 연결성", "내용의 구체성"]
        default_rubric = """
<평가 기준>
1. 주제 표현력 (30점): 글에서 무엇을 말하려는지 분명한가요?
2. 내용 연결성 (40점): 글의 시작, 중간, 끝이 자연스럽고 이야기가 끊기지 않고 잘 이어졌나요?
3. 내용의 구체성 (30점): 자신의 생각이나 상황을 자세히 쓰려고 했는지, 느낌이나 행동이 표현되었나요?
"""
        return default_rubric, default_criteria

def safe_json_parse(text):
    """JSON 파싱을 안전하게 수행합니다."""
    try:
        text = text.strip()
        if text.startswith('```json'):
            text = text.replace('`json', '').replace('```', '').strip()
        elif text.startswith('```'):
            text = text.replace('```', '').strip()
        start_idx = text.find('{')
        end_idx = text.rfind('}')
        if start_idx != -1 and end_idx != -1 and start_idx < end_idx:
            json_text = text[start_idx:end_idx + 1]
            return json.loads(json_text)
        else:
            return None
    except json.JSONDecodeError as e:
        logger.error(f"JSON 파싱 오류: {e}")
        return None
    except Exception as e:
        logger.error(f"JSON 처리 중 예상치 못한 오류: {e}")
        return None

def validate_scores(scores_dict):
    """점수의 유효성을 검증하고 보정합니다."""
    try:
        validated_scores = {}
        criteria_1 = max(0, min(30, int(scores_dict.get('criteria_1', 0))))
        criteria_2 = max(0, min(40, int(scores_dict.get('criteria_2', 0))))
        criteria_3 = max(0, min(30, int(scores_dict.get('criteria_3', 0))))
        validated_scores['criteria_1'] = criteria_1
        validated_scores['criteria_2'] = criteria_2
        validated_scores['criteria_3'] = criteria_3
        calculated_total = criteria_1 + criteria_2 + criteria_3
        provided_total = scores_dict.get('total', calculated_total)
        if abs(calculated_total - int(provided_total)) > 5:
            validated_scores['total'] = calculated_total
        else:
            validated_scores['total'] = max(0, min(100, int(provided_total)))
        return validated_scores
    except (ValueError, TypeError) as e:
        logger.error(f"점수 검증 오류: {e}")
        return {'criteria_1': 5, 'criteria_2': 10, 'criteria_3': 5, 'total': 20}

def evaluate_writing(user_input, grade, subject, writing_type, max_retries=3):
    """[평가] 모드: 루브릭을 기준으로 글을 채점하고 피드백을 반환합니다."""
    
    if not user_input or len(user_input.strip()) < 10:
        default_scores = {"total": 0, "criteria_1": 0, "criteria_2": 0, "criteria_3": 0}
        return default_scores, "글이 너무 짧아요. 10자 이상 작성 후 다시 도전해 주세요."
    
    if len(user_input) > 2000:
        user_input = user_input[:2000] + "..."
    
    rubric, _ = get_rubric_and_criteria(grade, writing_type)
    
    for attempt in range(max_retries):
        try:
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
            response = model.generate_content(
                prompt,
                generation_config=genai.GenerationConfig(
                    temperature=0.4, 
                    response_mime_type="application/json",
                    max_output_tokens=1000
                )
            )
            if not response or not response.text:
                logger.warning(f"평가 응답 없음 (시도 {attempt + 1})")
                continue
            
            result = safe_json_parse(response.text)
            if not result:
                logger.warning(f"JSON 파싱 실패 (시도 {attempt + 1})")
                continue
            
            scores_raw = result.get('scores', {})
            feedback_raw = result.get('feedback', '')
            
            if not scores_raw or not feedback_raw:
                logger.warning(f"불완전한 응답 (시도 {attempt + 1})")
                continue
            
            scores = validate_scores(scores_raw)
            feedback = str(feedback_raw).strip()
            
            if len(feedback) < 10:
                feedback = "훌륭한 도전이었어요! 계속해서 글쓰기 연습을 해보세요. 💪"
            
            logger.info(f"평가 성공: 총점 {scores['total']}")
            return scores, feedback
            
        except Exception as e:
            logger.error(f"평가 중 오류 (시도 {attempt + 1}): {e}")
            if attempt < max_retries - 1:
                time.sleep(1)
                continue
    
    logger.error("평가 최종 실패 - 기본값 반환")
    default_scores = {"total": 20, "criteria_1": 5, "criteria_2": 10, "criteria_3": 5}
    default_feedback = "죄송해요, 용사님. 평가 중 알 수 없는 몬스터의 방해가 있었어요. 잠시 후 다시 시도해주세요."
    return default_scores, default_feedback

def have_conversation(user_input, grade, subject, writing_type, chat_history, max_retries=3):
    """[대화] 모드: 이전 대화 내용을 바탕으로 자유로운 대화를 진행합니다."""
    
    if not user_input or len(user_input.strip()) < 1:
        return "안녕하세요, 용사님! 무엇이든 질문해주세요! 😊"
    
    if len(user_input) > 1000:
        user_input = user_input[:1000] + "..."
    
    try:
        history_str = ""
        safe_history = chat_history[-8:] if chat_history else []
        for msg in safe_history:
            try:
                role = "용사님" if msg.get("role") == "user" else "데몬 헌터"
                content = str(msg.get("content", "")).strip()
                if not content:
                    continue
                if "scores" in msg and msg["scores"]:
                    total_score = msg["scores"].get("total", 0)
                    history_str += f"{role}: (공격력: {total_score}) {content[:200]}\n"
                else:
                    history_str += f"{role}: {content[:200]}\n"
            except Exception as e:
                logger.warning(f"대화 이력 처리 중 오류: {e}")
                continue
        
        if len(history_str) > 1500:
            history_str = history_str[-1500:]
        
        for attempt in range(max_retries):
            try:
                prompt = f"""
당신은 '{grade}' 학생을 훈련시키는 친절하고 열정적인 '글쓰기 데몬 헌터스'의 일원입니다. 🛡️
학생(용사님)과 글쓰기에 대한 자유로운 대화를 나눠주세요. '{subject}' 과목과 '{writing_type}' 글쓰기에 대한 맥락을 유지해주세요.
용사님의 질문에 답하고, 글쓰기 실력을 향상시키는 데 도움이 되는 격려와 조언을 해주세요.
답변은 2-3문장의 짧고 친근한 대화체로, '{grade}' 학생이 이해하기 쉬운 언어로 말해주세요.

<최근 대화 내용>
{history_str}

<용사님의 새로운 질문>
{user_input}

<데몬 헌터의 답변 지침>
- '{grade}' 학생 수준에 맞는 쉬운 말 사용
- 2-3문장으로 간결하게
- 글쓰기와 관련된 도움되는 조언
- 격려와 응원 메시지 포함
"""
                response = model.generate_content(
                    prompt,
                    generation_config=genai.GenerationConfig(
                        temperature=0.7, 
                        max_output_tokens=300
                    )
                )
                
                if not response or not response.text:
                    logger.warning(f"대화 응답 없음 (시도 {attempt + 1})")
                    continue
                
                response_text = response.text.strip()
                
                if len(response_text) < 5:
                    logger.warning(f"응답이 너무 짧음 (시도 {attempt + 1})")
                    continue
                
                if len(response_text) > 500:
                    sentences = response_text.split('.')
                    response_text = '.'.join(sentences[:3]) + '.'
                
                logger.info(f"대화 생성 성공: {len(response_text)}자")
                return response_text
                
            except Exception as e:
                logger.error(f"대화 생성 중 오류 (시도 {attempt + 1}): {e}")
                if attempt < max_retries - 1:
                    time.sleep(1)
                    continue
        
        logger.error("대화 생성 최종 실패 - 기본 응답 반환")
        return "죄송해요, 용사님. 통신 중에 몬스터의 방해가 있었나 봐요. 다시 질문해 주세요! 😊"
        
    except Exception as e:
        logger.error(f"대화 함수 전체 오류: {e}")
        return "죄송해요, 용사님. 예상치 못한 문제가 발생했어요. 다시 시도해주세요! 💪"

def display_detailed_score_gauges(scores, criteria_labels):
    """Streamlit 네이티브 컴포넌트를 사용해 점수를 시각화합니다."""
    try:
        if not scores or not criteria_labels:
            st.error("점수 정보를 표시할 수 없습니다.")
            return
            
        total_score = max(0, min(100, int(scores.get('total', 0))))
        
        if total_score >= 85:
            status_title = "완벽한 공격!"
            status_message = f"🎉 **{status_title}** 공격력: **{total_score}점** / 100점"
        elif total_score >= 60:
            status_title = "강력한 공격!"
            status_message = f"💪 **{status_title}** 공격력: **{total_score}점** / 100점"
        elif total_score >= 40:
            status_title = "조금 더 힘을!"
            status_message = f"🔥 **{status_title}** 공격력: **{total_score}점** / 100점"
        else:
            status_title = "훈련이 필요해요!"
            status_message = f"📚 **{status_title}** 공격력: **{total_score}점** / 100점"
        
        st.info(status_message)
        col1, col2, col3 = st.columns(3)
        safe_scores = [
            max(0, min(30, int(scores.get('criteria_1', 0)))),
            max(0, min(40, int(scores.get('criteria_2', 0)))),
            max(0, min(30, int(scores.get('criteria_3', 0))))
        ]
        criteria_scores = [
            (criteria_labels[0] if len(criteria_labels) > 0 else "평가 항목 1", safe_scores[0], 30),
            (criteria_labels[1] if len(criteria_labels) > 1 else "평가 항목 2", safe_scores[1], 40), 
            (criteria_labels[2] if len(criteria_labels) > 2 else "평가 항목 3", safe_scores[2], 30)
        ]
        
        with col1:
            st.metric(label=criteria_scores[0][0], value=f"{criteria_scores[0][1]}점", delta=f"({criteria_scores[0][2]}점 만점)")
        with col2:
            st.metric(label=criteria_scores[1][0], value=f"{criteria_scores[1][1]}점", delta=f"({criteria_scores[1][2]}점 만점)")
        with col3:
            st.metric(label=criteria_scores[2][0], value=f"{criteria_scores[2][1]}점", delta=f"({criteria_scores[2][2]}점 만점)")
        st.markdown("---")
    
    except Exception as e:
        logger.error(f"점수 시각화 오류: {e}")
        st.error("점수 시각화 중 오류가 발생했습니다.")


# --- Session State 초기화 함수 ---
def initialize_session_state():
    """Streamlit 세션 상태를 초기화합니다."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "mode" not in st.session_state:
        st.session_state.mode = 'evaluate'
    if "writing_options" not in st.session_state:
        st.session_state.writing_options = [
            '일기', '독후감', '편지', '주장하는 글', '설명하는 글', '기행문'
        ]

# --- UI 및 처리 함수 ---
def safe_process_uploaded_image():
    """업로드된 이미지를 안전하게 처리합니다."""
    if st.session_state.uploaded_file:
        with st.spinner("이미지에서 텍스트를 추출하는 중..."):
            extracted_text = perform_ocr(st.session_state.uploaded_file)
            if extracted_text and not extracted_text.startswith("오류:"):
                st.session_state.ocr_text_to_show = extracted_text
            else:
                st.error(extracted_text)
        st.session_state.uploaded_file = None
        st.rerun()

def handle_user_input_safely(user_input, grade, subject, writing_type):
    """사용자 입력을 안전하게 처리하고 세션 상태에 추가합니다."""
    
    if st.session_state.mode == 'evaluate':
        classified_type = classify_writing_type(user_input, st.session_state.writing_options)
        if classified_type:
            st.info(f"✨ **AI가 글의 종류를 '{classified_type}'으로 판단했어요!**")
            writing_type = classified_type
    
    st.session_state.messages.append({"role": "user", "content": user_input})

    with st.spinner("⚔️ 데몬 헌터가 글쓰기 몬스터를 사냥하는 중..."):
        if st.session_state.mode == 'evaluate':
            scores, feedback = evaluate_writing(user_input, grade, subject, writing_type)
            st.session_state.messages.append({"role": "assistant", "content": feedback, "scores": scores})
        else:
            response = have_conversation(user_input, grade, subject, writing_type, st.session_state.messages)
            st.session_state.messages.append({"role": "assistant", "content": response, "scores": None})

# --- 메인 앱 UI ---
def main():
    initialize_session_state()

    st.set_page_config(
        page_title="글쓰기 데몬 헌터스",
        page_icon="⚔️",
        layout="wide"
    )

    st.title("⚔️ 글쓰기 데몬 헌터스")
    st.markdown("##### 피드백을 받으며 글쓰기 속 몬스터를 물리쳐요! 📝")

    with st.sidebar:
        st.header("🎯 내 캐릭터 정보")
        
        grade = st.radio(
            "학년",
            ('3-4학년군', '5-6학년군'),
            key="grade_select",
            help="초등학교 3~4학년 또는 5~6학년을 선택하세요"
        )

        subject = st.radio(
            "과목",
            ('국어', '사회', '과학'),
            key="subject_select",
            help="주제와 관련된 과목을 선택하세요"
        )
        
        writing_type = st.selectbox(
            "글의 종류",
            st.session_state.writing_options,
            key="writing_type_select",
            help="평가받을 글의 종류를 선택하세요"
        )
        
        if st.button("🧹 대화 초기화", use_container_width=True):
            st.session_state.messages = []
            if "ocr_text_to_show" in st.session_state:
                del st.session_state.ocr_text_to_show
            st.rerun()

    try:
        st.subheader("📷 이미지로 글 불러오기")
        uploaded_file = st.file_uploader(
            "이미지를 드래그하거나 클릭해서 업로드하세요",
            type=['png', 'jpg', 'jpeg'],
            help="지원 형식: PNG, JPG, JPEG | 최대 크기: 10MB",
            key="image_uploader_main"
        )
        st.session_state.uploaded_file = uploaded_file
        
        if uploaded_file:
            col1, col2, col3 = st.columns([1, 2, 1])
            with col2:
                if st.button("📸 텍스트 추출하기", use_container_width=True, type="primary"):
                    safe_process_uploaded_image()

        if "ocr_text_to_show" in st.session_state and st.session_state.ocr_text_to_show:
            st.success("🎉 텍스트 추출 성공!")
            with st.container():
                st.markdown("**📋 추출된 텍스트:**")
                extracted_text = st.text_area(
                    "추출된 텍스트 (수정 가능)",
                    value=st.session_state.ocr_text_to_show,
                    height=150,
                    help="텍스트를 수정한 후 아래 버튼을 클릭하거나 직접 채팅창에 입력하세요"
                )
                col1, col2, col3 = st.columns(3)
                with col1:
                    if st.button("📝 이 텍스트로 평가받기", use_container_width=True, type="primary"):
                        if extracted_text.strip():
                            st.session_state.mode = 'evaluate'
                            handle_user_input_safely(extracted_text, grade, subject, writing_type)
                            del st.session_state.ocr_text_to_show
                            st.rerun()
                        else:
                            st.warning("텍스트가 비어있습니다.")
                with col2:
                    if st.button("📋 클립보드에 복사", use_container_width=True):
                        st.info("텍스트 박스의 내용을 선택(Ctrl+A)하고 복사(Ctrl+C)해주세요!")
                with col3:
                    if st.button("🗑️ 텍스트 지우기", use_container_width=True):
                        del st.session_state.ocr_text_to_show
                        st.rerun()
                if extracted_text:
                    char_count = len(extracted_text)
                    word_count = len(extracted_text.split())
                    line_count = len(extracted_text.split('\n'))
                    st.caption(f"📊 통계: {char_count}자 | {word_count}단어 | {line_count}줄")
                st.divider()

        st.markdown("#### **📜 대화 기록**")
        
        if not st.session_state.messages:
            st.info("💡 **시작해보세요!**\n- 위에서 이미지를 업로드하여 텍스트를 추출하거나\n- 아래 채팅창에 직접 글을 입력해주세요")
        
        for i, message in enumerate(st.session_state.messages):
            try:
                with st.chat_message(
                    message["role"], 
                    avatar="⚔️" if message["role"] == "assistant" else "🧑‍🎓"
                ):
                    if "scores" in message and message["scores"]:
                        try:
                            _, criteria_labels = get_rubric_and_criteria(grade, writing_type)
                            display_detailed_score_gauges(message["scores"], criteria_labels)
                        except Exception as e:
                            logger.error(f"점수 표시 오류 (메시지 {i}): {e}")
                            st.error("점수 표시 중 오류가 발생했습니다.")
                    content = message.get("content", "")
                    if content:
                        st.write(content)
                    else:
                        st.warning("메시지 내용이 없습니다.")
            except Exception as e:
                logger.error(f"메시지 표시 오류 (인덱스 {i}): {e}")
                st.error(f"메시지 표시 중 오류가 발생했습니다. (메시지 {i+1})")

        st.markdown("#### **⚔️ 모드 선택**")
        col1, col2 = st.columns(2)
        
        with col1:
            attack_button_type = "primary" if st.session_state.mode == 'evaluate' else "secondary"
            if st.button("📝 공격 모드 (평가 받기)", use_container_width=True, type=attack_button_type):
                st.session_state.mode = 'evaluate'
                st.rerun()
                
        with col2:
            chat_button_type = "primary" if st.session_state.mode == 'chat' else "secondary"
            if st.button("💬 훈련 모드 (자유 대화)", use_container_width=True, type=chat_button_type):
                st.session_state.mode = 'chat'
                st.rerun()

        if st.session_state.mode == 'evaluate':
            prompt_text = "📝 평가받을 글을 입력하고 Enter를 누르세요!"
        else:
            prompt_text = "💬 데몬 헌터에게 질문해보세요!"

        if user_input := st.chat_input(prompt_text, key="chat_input_main"):
            handle_user_input_safely(user_input, grade, subject, writing_type)
            st.rerun()
            
        with st.expander("💡 입력 도움말", expanded=False):
            if st.session_state.mode == 'evaluate':
                st.markdown("""
**📝 공격 모드 사용법:**
- 평가받고 싶은 글을 채팅창에 입력하세요
- 최소 10자 이상 작성해주세요
- 글의 종류는 사이드바에서 선택할 수 있습니다
- 자동으로 글의 종류를 판단하여 안내해드립니다

**✨ 좋은 점수를 받는 팁:**
- 주제를 명확하게 표현하세요
- 시작-중간-끝 구조를 갖추세요  
- 구체적인 예시나 느낌을 포함하세요
""")
            else:
                st.markdown("""
**💬 훈련 모드 사용법:**
- 글쓰기에 대해 자유롭게 질문하세요
- 어떤 글을 써야 할지 고민될 때 물어보세요
- 글쓰기 실력 향상 방법을 알아보세요

**🤔 질문 예시:**
- "일기를 재미있게 쓰려면 어떻게 해야 하나요?"
- "독후감에는 무엇을 써야 하나요?"
- "글의 시작 부분을 어떻게 써야 하나요?"
""")

    except Exception as e:
        logger.error(f"메인 UI 오류: {e}")
        st.error("화면 표시 중 문제가 발생했습니다. 페이지를 새로고침해주세요.")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.critical(f"앱 전체 오류: {e}")
        st.error("앱 실행 중 심각한 오류가 발생했습니다. 페이지를 새로고침하거나 관리자에게 문의하세요.")
        st.stop()
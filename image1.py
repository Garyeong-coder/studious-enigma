import google.generativeai as genai
from dotenv import load_dotenv
import os
from PIL import Image

load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")  # 환경 변수에서 API 키를 가져오기
genai.configure(api_key=api_key)

# 로컬 이미지 파일 경로
image_path = "../data/images/bread.jpg"
image_path = "bread.jpg"

# PIL을 사용하여 이미지 로드
try:
    image = Image.open(image_path)
    print(f"이미지 로드 성공: {image_path}")
    print(f"이미지 크기: {image.size}")
    print(f"이미지 모드: {image.mode}")
except FileNotFoundError:
    print(f"이미지 파일을 찾을 수 없습니다: {image_path}")
    print("파일 경로를 확인해주세요.")
    exit()
except Exception as e:
    print(f"이미지 로드 중 오류 발생: {e}")
    exit()

# Gemini Vision 모델 초기화
try:
    model = genai.GenerativeModel('gemini-2.5-pro')  # gemini-2.5-pro 대신 안정적인 버전 사용
    print("Gemini 모델 초기화 성공")
except Exception as e:
    print(f"모델 초기화 중 오류 발생: {e}")
    exit()

# 텍스트와 이미지를 함께 전달
prompt = "이 이미지에 대해 상세하게 설명해주세요. 이미지에 있는 텍스트나 간판이 있다면 읽어주세요."

try:
    response = model.generate_content([prompt, image])
    print("\n=== AI 응답 ===")
    print(response.text)
except Exception as e:
    print(f"응답 생성 중 오류 발생: {e}")

    # 일반적인 오류 해결 방법 제안
    if "quota" in str(e).lower():
        print("해결방법: API 할당량을 확인하거나 결제 정보를 확인해주세요.")
    elif "api" in str(e).lower():
        print("해결방법: API 키가 올바른지 확인해주세요.")
    else:
        print("해결방법: 이미지 크기를 줄이거나 형식을 변경해보세요.")